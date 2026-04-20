"""FastAPI application for the claim decision service.

Run locally:
    uvicorn src.api.app:app --reload
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.config.settings import settings
from src.llm.enrich import ENRICHMENT_DEFAULTS
from src.models.predict import ClaimPredictor
from src.schemas.api_models import (
    EnrichRequest,
    EnrichResponse,
    ExplanationResult,
    FullPipelineRequest,
    FullPipelineResponse,
    HealthResponse,
    PredictAndExplainRequest,
    PredictAndExplainResponse,
    PredictionResult,
    SyntheticRequest,
    SyntheticResponse,
)

logger = logging.getLogger(__name__)

# ── Global service instances (initialised at startup) ───────────────────────

_predictor: ClaimPredictor | None = None
_explanation_service = None  # ExplanationService — lazy import to avoid hard dep
_synthetic_generator = None  # SyntheticGenerator — same
_enrichment_service = None   # EnrichmentService — same


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model and optional LLM services on startup."""
    global _predictor, _explanation_service, _synthetic_generator, _enrichment_service

    # Load ML model
    model_path = settings.project_root / settings.model_artifact_path
    feature_path = settings.project_root / settings.feature_names_path

    if model_path.exists():
        _predictor = ClaimPredictor(model_path, feature_path)
        logger.info("ML model loaded from %s", model_path)
    else:
        logger.warning("No trained model at %s — /predict will fail", model_path)

    # Load LLM services (optional — degrade gracefully without credentials)
    _llm_available = (
        settings.llm_api_key
        or settings.llm_provider in ("bedrock", "ollama")
    )
    if _llm_available:
        try:
            from src.llm.enrich import EnrichmentService
            from src.llm.explain import ExplanationService
            from src.llm.synthetic import SyntheticGenerator

            _enrichment_service = EnrichmentService()
            _explanation_service = ExplanationService()
            _synthetic_generator = SyntheticGenerator()
            logger.info(
                "LLM services initialised (provider=%s, model=%s)",
                settings.llm_provider,
                settings.llm_model,
            )
        except Exception as e:
            logger.warning("LLM services not available: %s", e)
    else:
        logger.info("No LLM credentials configured — LLM endpoints disabled")

    yield  # app is running

    # Cleanup (nothing to tear down)


# ── FastAPI app ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Claim Decision Service",
    description="ML-powered claim approval prediction with GenAI explanations",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Health ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=_predictor is not None,
        llm_configured=_explanation_service is not None,
    )


# ── Helpers ─────────────────────────────────────────────────────────────────

def _with_enrichment_defaults(claim_dict: dict) -> dict:
    """Ensure enrichment columns have neutral defaults for prediction."""
    for col, default in ENRICHMENT_DEFAULTS.items():
        claim_dict.setdefault(col, default)
    return claim_dict


# ── Predict + Explain ───────────────────────────────────────────────────────

@app.post("/predict-and-explain", response_model=PredictAndExplainResponse)
async def predict_and_explain(req: PredictAndExplainRequest):
    if _predictor is None:
        raise HTTPException(503, "Model not loaded")
    if _explanation_service is None:
        raise HTTPException(503, "LLM not configured")

    prediction = _predictor.predict(_with_enrichment_defaults(req.claim.model_dump()))
    explanation = _explanation_service.explain(
        claim_data=req.claim.model_dump(),
        prediction=prediction,
        persona=req.persona,
    )

    return PredictAndExplainResponse(
        prediction=PredictionResult(**prediction),
        explanation=ExplanationResult(**explanation),
    )


# ── Synthetic claim generation ──────────────────────────────────────────────

@app.post("/generate-synthetic", response_model=SyntheticResponse)
async def generate_synthetic(req: SyntheticRequest):
    if _synthetic_generator is None:
        raise HTTPException(503, "LLM not configured")

    result = _synthetic_generator.generate(
        count=req.count,
        scenario_type=req.scenario_type,
    )
    return SyntheticResponse(**result)


# ── Enrich ──────────────────────────────────────────────────────────────────

@app.post("/enrich", response_model=EnrichResponse)
async def enrich(req: EnrichRequest):
    """Use LLM to derive enrichment features from claim data."""
    if _enrichment_service is None:
        raise HTTPException(503, "LLM not configured")

    result = _enrichment_service.enrich_claim(req.claim.model_dump())
    return EnrichResponse(**result)


# ── Full pipeline: Enrich → Predict → Explain ──────────────────────────────

@app.post("/enrich-predict-explain", response_model=FullPipelineResponse)
async def enrich_predict_explain(req: FullPipelineRequest):
    """Complete pipeline: LLM enrichment → ML prediction → LLM explanation."""
    if _predictor is None:
        raise HTTPException(503, "Model not loaded")
    if _enrichment_service is None or _explanation_service is None:
        raise HTTPException(503, "LLM not configured")

    # Step 1: LLM enrichment
    claim_dict = req.claim.model_dump()
    enrichment_result = _enrichment_service.enrich_claim(claim_dict)

    # Step 2: ML prediction with enriched features
    enriched_claim = {**claim_dict, **enrichment_result["features"]}
    prediction = _predictor.predict(enriched_claim)

    # Step 3: LLM explanation (include enrichment features as context)
    explanation = _explanation_service.explain(
        claim_data=enriched_claim,
        prediction=prediction,
        persona=req.persona,
    )

    return FullPipelineResponse(
        enrichment=EnrichResponse(**enrichment_result),
        prediction=PredictionResult(**prediction),
        explanation=ExplanationResult(**explanation),
    )
