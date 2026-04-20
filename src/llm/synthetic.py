"""Optional: LLM-powered synthetic claim scenario generation."""

import json
import logging
from typing import Any

from src.config.settings import settings
from src.llm.client import create_llm_client

logger = logging.getLogger(__name__)


SYNTHETIC_SYSTEM_PROMPT = """\
You are a data generation assistant for insurance claim testing.
Generate realistic synthetic insurance claim records that match the provided schema.
Each generated claim must be valid, internally consistent, and clearly labeled \
as synthetic."""


SYNTHETIC_USER_TEMPLATE = """\
Generate {count} synthetic insurance claim scenarios that target: {scenario_type}.

Use this field schema:
{schema}

Requirements:
- Each claim must be a JSON object with all required fields.
- Values must be realistic and within expected ranges.
- Focus on generating cases that are: {scenario_type}.
- Include an "issueDesc" narrative (2-4 sentences, English) for each claim.
- Return a JSON object with a "claims" array containing the generated records."""


def _dataset_schema() -> dict[str, str]:
    """Return the expected field schema for synthetic generation."""
    return {
        "excessFee": "float, 0-4000",
        "rrp": "float, 0-50000",
        "balanceRRP": "float, -5000 to 50000",
        "coverage": "string, one of: ADLD, ADLD/THEFT",
        "policyStatus": "string, one of: Active, Grace Period, InActive",
        "deviceType": "string or null",
        "channel": "string, one of: Online Portal, Email, Phone Call, Whatsapp",
        "claimType": "string, one of: Accidental Damage, Theft, Liquid Damage",
        "country": "string, one of: NL, SE, FI",
        "issueDesc": "string, 2-4 sentence claim narrative in English",
        "turnOnOff": "float 0 or 1, or null",
        "touchScreen": "float 0 or 1, or null",
        "frontCamera": "float 0 or 1, or null",
        "backCamera": "float 0 or 1, or null",
        "audio": "float 0 or 1, or null",
        "mic": "float 0 or 1, or null",
        "buttons": "float 0 or 1, or null",
        "connection": "float 0 or 1, or null",
        "charging": "float 0 or 1, or null",
    }


class SyntheticGenerator:
    """Generates targeted synthetic claim scenarios using an LLM."""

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

    def generate(
        self,
        count: int = 5,
        scenario_type: str = "borderline decline cases",
    ) -> dict[str, Any]:
        """Generate *count* synthetic claims targeting *scenario_type*."""
        user_prompt = SYNTHETIC_USER_TEMPLATE.format(
            count=count,
            scenario_type=scenario_type,
            schema=json.dumps(_dataset_schema(), indent=2),
        )

        try:
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": SYNTHETIC_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.model,
                temperature=0.7,
                max_tokens=3000,
                json_mode=True,
            )

            result = json.loads(response.content)

            # Tag every claim as synthetic
            for claim in result.get("claims", []):
                claim["_synthetic"] = True

            return {
                "scenario_type": scenario_type,
                "requested_count": count,
                "generated_count": len(result.get("claims", [])),
                "claims": result.get("claims", []),
                "model_used": self.model,
                "provider": settings.llm_provider,
            }

        except Exception as e:
            logger.error("Synthetic generation failed: %s", e)
            return {
                "scenario_type": scenario_type,
                "error": str(e),
                "claims": [],
            }
