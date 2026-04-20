"""Prompt templates for claim explanation generation."""

import json
from typing import Any


# ── System prompt (shared across all personas) ──────────────────────────────

SYSTEM_PROMPT = """\
You are an AI assistant that explains insurance claim decisions.

RULES:
- Base your explanation ONLY on the evidence provided in the input.
- Do NOT speculate or invent reasons not supported by the data.
- Do NOT reference internal model scores or technical ML details.
- Be factual, clear, and concise.
- If information is missing or ambiguous, say so explicitly.
- Always respond with valid JSON matching the requested schema."""


# ── Persona-specific instructions ───────────────────────────────────────────

CUSTOMER_PERSONA_PROMPT = """\
Generate an explanation for the CUSTOMER who filed this insurance claim.

TONE: Empathetic, clear, plain language. No jargon.
GOAL: Help the customer understand the outcome and what to do next.

Respond with a JSON object containing these fields:
- "decision_summary": A 1-2 sentence plain-language summary of the outcome.
- "key_factors": A list of 2-4 key reasons in simple language.
- "missing_information": Documents or information the customer should provide \
(list, or empty list if none).
- "next_steps": A 1-2 sentence recommendation for what the customer should do next."""

ADJUSTER_PERSONA_PROMPT = """\
Generate an explanation for a CLAIMS ADJUSTER reviewing this insurance claim.

TONE: Professional, evidence-focused, operationally actionable.
GOAL: Help the adjuster understand risk factors, evidence gaps, and recommended follow-up.

Respond with a JSON object containing these fields:
- "decision_summary": A concise summary of the predicted outcome and confidence.
- "key_factors": The most significant contributing factors with their direction \
(toward approval or decline).
- "risk_flags": Notable risk indicators or anomalies.
- "evidence_gaps": Missing or incomplete information to investigate.
- "recommended_action": A specific operational recommendation."""

PERSONA_PROMPTS: dict[str, str] = {
    "customer": CUSTOMER_PERSONA_PROMPT,
    "adjuster": ADJUSTER_PERSONA_PROMPT,
}


# ── Enrichment prompt ──────────────────────────────────────────────────────

ENRICHMENT_SYSTEM_PROMPT = """\
You are a senior insurance claims analyst AI. Your task is to analyze raw \
claim data and extract structured features that will feed into a machine \
learning model for claim approval prediction.

RULES:
- Analyze ONLY the data provided. Do NOT invent facts.
- Return scores as floats between 0.0 and 1.0 unless otherwise specified.
- If information is insufficient to score a dimension, return 0.5 (neutral).
- Always respond with valid JSON matching the requested schema."""

ENRICHMENT_USER_PROMPT = """\
Analyze the following insurance claim and extract enrichment features.

Return a JSON object with EXACTLY these fields:
- "narrative_sentiment": float -1.0 to 1.0 (negative=distressed/angry, 0=neutral, positive=calm/cooperative).
- "narrative_detail_score": float 0.0 to 1.0 — how detailed and specific the claim narrative is.
- "fraud_risk_score": float 0.0 to 1.0 — estimated fraud risk based on inconsistencies, \
  vague details, unusual patterns (0=low risk, 1=high risk).
- "claim_consistency_score": float 0.0 to 1.0 — how consistent the claim fields are with \
  each other (e.g. damage type vs. diagnostic flags, policy status vs. claim timing).
- "urgency_score": float 0.0 to 1.0 — how urgent the claim appears based on damage severity \
  and customer language.
- "evidence_completeness": float 0.0 to 1.0 — how complete the submitted evidence is \
  (device diagnostics, narrative, policy details).
- "reasoning": a short 1-2 sentence summary of your analysis (this field is for logging, \
  it will NOT be used as a feature)."""


def build_enrichment_prompt(claim_data: dict[str, Any]) -> list[dict[str, str]]:
    """Assemble the message list for an LLM enrichment call."""
    claim_payload = {
        "claim_details": {
            k: v for k, v in claim_data.items()
            if k != "issueDesc" and v is not None
        },
        "claim_narrative": claim_data.get("issueDesc", ""),
    }

    user_content = (
        f"{ENRICHMENT_USER_PROMPT}\n\n"
        f"```json\n{json.dumps(claim_payload, indent=2, default=str)}\n```"
    )

    return [
        {"role": "system", "content": ENRICHMENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ── Prompt builder ──────────────────────────────────────────────────────────

def build_explanation_prompt(
    persona: str,
    claim_data: dict[str, Any],
    prediction: dict[str, Any],
) -> list[dict[str, str]]:
    """Assemble the full message list for an LLM explanation call.

    The evidence payload is constructed from the claim data and prediction
    output so the LLM never needs to speculate beyond supplied facts.
    """
    persona_prompt = PERSONA_PROMPTS.get(persona)
    if not persona_prompt:
        raise ValueError(
            f"Unknown persona '{persona}'. Choose from: {list(PERSONA_PROMPTS)}"
        )

    evidence_payload = {
        "claim_details": {
            k: v
            for k, v in claim_data.items()
            if k != "issueDesc" and v is not None
        },
        "claim_narrative": claim_data.get("issueDesc", ""),
        "prediction": {
            "predicted_status": prediction.get("predicted_status"),
            "confidence": prediction.get("confidence"),
            "decline_probability": prediction.get("decline_probability"),
        },
        "top_contributing_factors": prediction.get("top_factors", []),
    }

    user_content = (
        f"Here is the claim evidence:\n\n"
        f"```json\n{json.dumps(evidence_payload, indent=2, default=str)}\n```\n\n"
        f"Generate the explanation for this claim."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": persona_prompt + "\n\n" + user_content},
    ]
