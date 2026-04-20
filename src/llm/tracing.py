"""Optional Langfuse observability helpers.

All public functions are no-ops when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
are not configured — the rest of the codebase is unaffected.

Usage in service methods:
    from langfuse import observe, get_client
    from src.llm.tracing import get_prompt_link

    @observe(as_type="generation", name="enrich_claim")
    def enrich_claim(self, claim_data):
        ...
        get_client().update_current_generation(
            input=messages,
            output=response.content,
            model=self.model,
            usage_details={"input": prompt_tokens, "output": completion_tokens},
            prompt=get_prompt_link("enrichment_prompt"),
        )
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def get_prompt_link(prompt_name: str) -> Any | None:
    """Fetch a versioned Langfuse prompt object for trace linking, or None.

    Linking a trace to a prompt version lets you track which prompt version
    produced which outputs in the Langfuse dashboard.

    To register prompts: upload artifacts/prompts/*_v1.json to Langfuse under
    the matching prompt name (e.g. "enrichment_prompt", "explanation_prompt").
    """
    try:
        from langfuse import get_client
        return get_client().get_prompt(prompt_name)
    except Exception as exc:
        logger.debug("Langfuse prompt '%s' not found (%s) — trace will proceed without link", prompt_name, exc)
        return None
