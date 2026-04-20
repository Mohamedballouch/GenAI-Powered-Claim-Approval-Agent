"""LLM-powered claim data enrichment service.

Analyzes raw claim data and generates new derived features (columns)
that feed into the ML prediction model.

Flow: Claim → LLM Enrich → ML Predict → LLM Explain
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from langfuse import get_client, observe

from src.config.settings import settings
from src.llm.client import create_llm_client
from src.llm.prompts import build_enrichment_prompt
from src.llm.tracing import get_prompt_link

logger = logging.getLogger(__name__)

# Feature names produced by enrichment — must stay in sync with the prompt schema
ENRICHMENT_COLUMNS = [
    "narrative_sentiment",
    "narrative_detail_score",
    "fraud_risk_score",
    "claim_consistency_score",
    "urgency_score",
    "evidence_completeness",
]

# Neutral defaults when LLM is unavailable or fails
ENRICHMENT_DEFAULTS: dict[str, float] = {col: 0.5 for col in ENRICHMENT_COLUMNS}


class EnrichmentService:
    """Uses an LLM to derive new numeric features from claim data."""

    def __init__(self):
        self.client = create_llm_client(
            provider=settings.llm_provider,
            api_key=settings.llm_api_key,
            bedrock_region=settings.bedrock_region,
            groq_api_keys=settings.groq_key_list or None,
            azure_endpoint=settings.azure_openai_endpoint,
            azure_api_version=settings.azure_openai_api_version,
            ollama_host=settings.ollama_host,
        )
        self.model = settings.llm_model

    @observe(as_type="generation", name="enrich_claim")
    def enrich_claim(self, claim_data: dict[str, Any]) -> dict[str, Any]:
        """Enrich a single claim with LLM-derived features.

        Returns a dict with the enrichment columns + metadata.
        On failure, returns neutral defaults (0.5) so the ML model
        still works without LLM.
        """
        messages = build_enrichment_prompt(claim_data)

        try:
            response = self.client.chat_completion(
                messages=messages,
                model=self.model,
                temperature=0.1,  # low temp for consistent scoring
                max_tokens=400,
                json_mode=True,
            )

            get_client().update_current_generation(
                input=messages,
                output=response.content,
                model=self.model,
                usage_details={"input": response.prompt_tokens, "output": response.completion_tokens},
                metadata={"provider": settings.llm_provider},
                prompt=get_prompt_link("enrichment_prompt"),
            )

            parsed = json.loads(response.content)
            features = self._extract_features(parsed)

            return {
                "features": features,
                "reasoning": parsed.get("reasoning", ""),
                "model_used": self.model,
                "provider": settings.llm_provider,
                "tokens_used": {
                    "prompt": response.prompt_tokens,
                    "completion": response.completion_tokens,
                },
            }

        except json.JSONDecodeError:
            logger.error("LLM returned non-JSON for enrichment: %s", response.content)
            return self._fallback_result("LLM returned invalid JSON")
        except Exception as e:
            logger.error("Enrichment LLM call failed: %s", e)
            return self._fallback_result(str(e))

    def enrich_batch(
        self,
        claims: list[dict[str, Any]],
        cache_path: str | Path | None = None,
    ) -> list[dict[str, float]]:
        """Enrich multiple claims, returning a list of feature dicts.

        If *cache_path* is given and exists, loads cached results instead
        of calling the LLM. New results are saved to *cache_path*.
        """
        # Try loading cache
        if cache_path:
            cache_file = Path(cache_path)
            if cache_file.exists():
                logger.info("Loading enrichment cache from %s", cache_file)
                cached = pd.read_json(cache_file, orient="records")
                return cached.to_dict(orient="records")

        results: list[dict[str, float]] = []
        for i, claim in enumerate(claims):
            result = self.enrich_claim(claim)
            results.append(result["features"])
            if (i + 1) % 50 == 0:
                logger.info("Enriched %d / %d claims", i + 1, len(claims))

        # Save cache
        if cache_path:
            cache_file = Path(cache_path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_json(cache_file, orient="records", indent=2)
            logger.info("Saved enrichment cache to %s", cache_file)

        return results

    def enrich_dataframe(
        self,
        df: pd.DataFrame,
        cache_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Add enrichment columns to an existing DataFrame.

        Returns the DataFrame with new columns appended.
        """
        claims = df.to_dict(orient="records")
        features_list = self.enrich_batch(claims, cache_path=cache_path)
        enrichment_df = pd.DataFrame(features_list, index=df.index)
        return pd.concat([df, enrichment_df], axis=1)

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_features(parsed: dict[str, Any]) -> dict[str, float]:
        """Extract and clamp enrichment features from LLM output."""
        features = {}
        for col in ENRICHMENT_COLUMNS:
            raw = parsed.get(col, 0.5)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.5
            # Clamp sentiment to [-1, 1], others to [0, 1]
            if col == "narrative_sentiment":
                val = max(-1.0, min(1.0, val))
            else:
                val = max(0.0, min(1.0, val))
            features[col] = round(val, 4)
        return features

    @staticmethod
    def _fallback_result(error_msg: str) -> dict[str, Any]:
        """Return neutral defaults when enrichment fails."""
        return {
            "features": dict(ENRICHMENT_DEFAULTS),
            "reasoning": f"Fallback — {error_msg}",
            "model_used": "",
            "provider": settings.llm_provider,
            "tokens_used": {"prompt": 0, "completion": 0},
            "error": error_msg,
        }


def add_enrichment_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Add enrichment columns with neutral defaults (no LLM needed).

    Useful for training without enrichment or when LLM is unavailable.
    """
    for col, default in ENRICHMENT_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
    return df
