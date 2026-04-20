"""LLM-powered explanation generation service."""

import json
import logging
from typing import Any

from langfuse import get_client, observe

from src.config.settings import settings
from src.llm.client import create_llm_client
from src.llm.prompts import build_explanation_prompt
from src.llm.tracing import get_prompt_link

logger = logging.getLogger(__name__)


class ExplanationService:
    """Generates grounded, persona-specific explanations for claim decisions."""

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

    @observe(as_type="generation", name="explain_claim")
    def explain(
        self,
        claim_data: dict[str, Any],
        prediction: dict[str, Any],
        persona: str = "customer",
    ) -> dict[str, Any]:
        """Call the LLM to produce an explanation for *persona*."""
        messages = build_explanation_prompt(persona, claim_data, prediction)

        try:
            response = self.client.chat_completion(
                messages=messages,
                model=self.model,
                temperature=0.3,
                max_tokens=800,
                json_mode=True,
            )

            get_client().update_current_generation(
                input=messages,
                output=response.content,
                model=self.model,
                usage_details={"input": response.prompt_tokens, "output": response.completion_tokens},
                metadata={"provider": settings.llm_provider, "persona": persona},
                prompt=get_prompt_link("explanation_prompt"),
            )

            explanation = json.loads(response.content)

            return {
                "persona": persona,
                "explanation": explanation,
                "model_used": self.model,
                "provider": settings.llm_provider,
                "tokens_used": {
                    "prompt": response.prompt_tokens,
                    "completion": response.completion_tokens,
                },
            }

        except json.JSONDecodeError:
            logger.error("LLM returned non-JSON response: %s", response.content)
            return {
                "persona": persona,
                "explanation": {
                    "error": "LLM returned invalid JSON",
                    "raw_response": response.content,
                },
                "model_used": self.model,
                "provider": settings.llm_provider,
            }
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return {
                "persona": persona,
                "explanation": {"error": str(e)},
                "model_used": self.model,
                "provider": settings.llm_provider,
            }
