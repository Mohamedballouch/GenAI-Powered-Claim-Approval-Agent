"""Pydantic request / response schemas for the API."""

from typing import Any

from pydantic import BaseModel, Field


# ── Claim input (mirrors feature columns the model consumes) ────────────────

class ClaimInput(BaseModel):
    """A single insurance claim for prediction."""

    # Numeric
    excessFee: float | None = None
    rrp: float | None = None
    balanceRRP: float | None = None
    oldBalanceRRP: float | None = None
    turnOnOff: float | None = None
    touchScreen: float | None = None
    frontCamera: float | None = None
    backCamera: float | None = None
    audio: float | None = None
    mic: float | None = None
    buttons: float | None = None
    connection: float | None = None
    charging: float | None = None
    policy_duration_days: float | None = None
    days_purchase_to_policy: float | None = None

    # Categorical
    coverage: str | None = None
    productCode: str | None = None
    policyStatus: str | None = None
    deviceType: str | None = None
    channel: str | None = None
    claimType: str | None = None
    country: str | None = None

    # Text
    issueDesc: str | None = ""


# ── Prediction result ───────────────────────────────────────────────────────

class FactorDetail(BaseModel):
    feature: str
    contribution: float
    direction: str


class PredictionResult(BaseModel):
    predicted_status: str
    confidence: float
    decline_probability: float
    complete_probability: float
    top_factors: list[FactorDetail] = []


# ── Explanation result ──────────────────────────────────────────────────────

class ExplanationResult(BaseModel):
    persona: str
    explanation: dict[str, Any]
    model_used: str
    provider: str | None = None
    tokens_used: dict[str, int] | None = None


# ── Combined predict + explain ──────────────────────────────────────────────

class PredictAndExplainRequest(BaseModel):
    claim: ClaimInput
    persona: str = Field(default="customer", pattern="^(customer|adjuster)$")


class PredictAndExplainResponse(BaseModel):
    prediction: PredictionResult
    explanation: ExplanationResult


# ── Synthetic generation ────────────────────────────────────────────────────

class SyntheticRequest(BaseModel):
    count: int = Field(default=5, ge=1, le=20)
    scenario_type: str = "borderline decline cases"


class SyntheticResponse(BaseModel):
    scenario_type: str
    requested_count: int
    generated_count: int
    claims: list[dict[str, Any]]
    model_used: str | None = None
    error: str | None = None


# ── Enrichment ──────────────────────────────────────────────────────────────

class EnrichmentFeatures(BaseModel):
    narrative_sentiment: float = Field(description="Sentiment score -1.0 to 1.0")
    narrative_detail_score: float = Field(description="Detail score 0.0 to 1.0")
    fraud_risk_score: float = Field(description="Fraud risk 0.0 to 1.0")
    claim_consistency_score: float = Field(description="Consistency 0.0 to 1.0")
    urgency_score: float = Field(description="Urgency 0.0 to 1.0")
    evidence_completeness: float = Field(description="Completeness 0.0 to 1.0")


class EnrichRequest(BaseModel):
    claim: ClaimInput


class EnrichResponse(BaseModel):
    features: EnrichmentFeatures
    reasoning: str = ""
    model_used: str | None = None
    provider: str | None = None
    tokens_used: dict[str, int] | None = None
    error: str | None = None


# ── Combined enrich + predict + explain ─────────────────────────────────────

class FullPipelineRequest(BaseModel):
    claim: ClaimInput
    persona: str = Field(default="customer", pattern="^(customer|adjuster)$")


class FullPipelineResponse(BaseModel):
    enrichment: EnrichResponse
    prediction: PredictionResult
    explanation: ExplanationResult


# ── Health check ────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    llm_configured: bool
