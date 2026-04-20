# Design Document — GenAI-Powered Claim Approval Agent

**Author:** Mohamed Ballouch  
**Date:** April 2026  
**Version:** 1.0

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Architecture Overview](#2-architecture-overview)
3. [ML Modelling — Claim Approval Prediction](#3-ml-modelling--claim-approval-prediction)
4. [Generative AI Layer](#4-generative-ai-layer)
5. [API & Service Design](#5-api--service-design)
6. [Deployment Strategy (AWS)](#6-deployment-strategy-aws)
7. [MLOps / LLMOps](#7-mlops--llmops)
8. [Evaluation & Monitoring](#8-evaluation--monitoring)
9. [Responsible AI](#9-responsible-ai)
10. [Assumptions & Trade-offs](#10-assumptions--trade-offs)
11. [Future Improvements](#11-future-improvements)

---

## 1. Executive Summary

This document describes the architecture, implementation, deployment, and evaluation plan for the **GenAI-Powered Claim Approval Agent** — a decision-support system that:

- **Predicts** insurance claim approval status using a supervised ML model trained on structured claim data and multilingual claim narratives.
- **Enriches** claims with 6 LLM-derived analytical features (sentiment, detail, fraud risk, consistency, urgency, evidence completeness).
- **Explains** predictions with persona-specific, grounded natural language using a GenAI layer.
- **Generates** targeted synthetic claim scenarios for model robustness testing.

**Core design principle:**  
> The LLM enriches, the ML model predicts, the LLM explains. The LLM is never the decision-maker.

This separation ensures reproducibility, auditability, and calibrated probability outputs — properties that LLMs alone cannot guarantee.

---

## 2. Architecture Overview

### System Pipeline

```
Raw Claim (JSON via API)
    │
    ▼
[1. LLM Enrichment]  → 6 derived features (temp 0.1, json_mode)
    │                   On failure: neutral defaults (0.5)
    ▼
[2. ML Prediction]   → LogisticRegression(class_weight="balanced")
    │                   → predict_proba → top_factors via coef × value
    ▼
[3. LLM Explanation] → persona-shaped JSON (temp 0.3, json_mode)
    │                   grounded to supplied evidence payload
    ▼
REST API Response: { enrichment, prediction, explanation, tokens_used }
```

### Component Diagram

| Layer | Module | Purpose |
|-------|--------|---------|
| Data | `src/data/preprocess.py` | Load, clean, parse dates, derive features |
| Features | `src/features/build_features.py` | ColumnTransformer: numeric + enrichment + categorical + TF-IDF |
| ML | `src/models/train.py`, `predict.py`, `evaluate.py` | Training, inference, metrics |
| LLM Enrichment | `src/llm/enrich.py` | Derive 6 analytical scores from claim narrative |
| LLM Explanation | `src/llm/explain.py` | Persona-specific grounded explanations |
| LLM Synthetic | `src/llm/synthetic.py` | Generate targeted edge-case claims |
| Prompts | `src/llm/prompts.py` | All prompt templates (enrichment + explanation) |
| LLM Client | `src/llm/client.py` | Unified multi-provider factory (8 providers) |
| API | `src/api/app.py` | FastAPI service with 7 endpoints |
| Schemas | `src/schemas/api_models.py` | Pydantic request/response models |
| Config | `src/config/settings.py` | Environment-driven settings (Pydantic BaseSettings) |

---

## 3. ML Modelling — Claim Approval Prediction

### 3.1 Dataset

| Property | Value |
|----------|-------|
| Rows | 2,880 |
| Columns | 35 |
| Target | `status`: `Completed` (84.3%) / `Declined` (15.7%) |
| Key text field | `issueDesc` — multilingual claim narrative |
| Data challenges | Mixed date formats, multilingual text, encoding artifacts, high missingness |

### 3.2 Preprocessing

- **Date parsing:** `pd.to_datetime(errors="coerce", dayfirst=True)` for mixed DD/MM and MM/DD formats
- **Derived features:** `policy_duration_days`, `days_purchase_to_policy`
- **Dropped columns:** 6 near-constant or excessively missing columns (`deviceCost`, `make`, `relationship`, `smashed`, `frontOrBackCamera`, `other`)
- **Text cleaning:** strip whitespace, fill NaN with empty string

### 3.3 Feature Pipeline

The sklearn `Pipeline` wraps all preprocessing and modelling into a single serializable artifact:

| Feature Group | Count | Processing |
|---------------|-------|-----------|
| Numeric (device diagnostics, financials, dates) | 15 | Median imputation → StandardScaler(with_mean=False) |
| LLM enrichment scores | 6 | Same as numeric |
| Categorical (coverage, channel, country, …) | 7 | Most-frequent imputation → OneHotEncoder |
| Text (issueDesc) | 1 | TF-IDF (3,000 features, bigrams, sublinear_tf) |

**Total features:** ~3,050+ after encoding.

### 3.4 Model Choice and Hyperparameters

**LogisticRegression** was chosen over gradient-boosted trees for this prototype because:

| Factor | Logistic Regression | Gradient Boosting |
|--------|-------------------|-------------------|
| Interpretability | Native (coef × value) | Requires SHAP |
| Data size (2,880) | Sufficient | Overfitting risk |
| Sparse TF-IDF | Excellent support | Slower, prefers dense |
| Calibrated probabilities | Native | Needs calibration |
| Scoring speed | Microseconds | Milliseconds |

**Hyperparameters:**

```python
LogisticRegression(
    class_weight="balanced",  # re-weight loss by 1/class_frequency
    C=1.0,                    # inverse L2 regularisation strength
    max_iter=2000,            # convergence on sparse TF-IDF
    solver="lbfgs",           # efficient for medium-sized problems
)
```

**`class_weight="balanced"`** automatically upweights the minority `Declined` class (~5.3×), addressing the 84/16 class imbalance without SMOTE (which is problematic with sparse TF-IDF features).

### 3.5 Ablation Study

A controlled ablation validates each feature layer (same split, same CV):

| Variant | ROC-AUC (holdout) | PR-AUC | Declined F1 |
|---------|-------------------|--------|-------------|
| Structured-only | 0.6272 | 0.2409 | 0.3392 |
| Text-only (TF-IDF) | 0.6773 | 0.3363 | 0.4035 |
| **Hybrid (structured + text)** | **0.7017** | **0.3344** | **0.3725** |

**Key finding:** The claim narrative is the strongest single signal (+5pp ROC-AUC over structured features alone). Combining both yields another +2.4pp lift and the lowest cross-validation variance.

### 3.6 Evaluation Metrics

Primary metrics chosen for the imbalanced classification:

- **PR-AUC** — precision-recall trade-off for the minority class
- **ROC-AUC** — discrimination ability across thresholds
- **Declined F1** — harmonic mean of precision and recall for the business-critical class
- **Confusion matrix** — to verify false-positive / false-negative trade-off

Accuracy alone is avoided because a trivial "predict always Completed" achieves 84%.

---

## 4. Generative AI Layer

### 4.1 LLM Data Enrichment

Before prediction, the LLM analyses each claim to produce 6 derived features:

| Feature | Range | Purpose |
|---------|-------|---------|
| `narrative_sentiment` | -1 to 1 | Emotional tone of the narrative |
| `narrative_detail_score` | 0 to 1 | Specificity of the claim description |
| `fraud_risk_score` | 0 to 1 | Inconsistency and fraud indicators |
| `claim_consistency_score` | 0 to 1 | Agreement between structured fields and narrative |
| `urgency_score` | 0 to 1 | Urgency from damage severity and language |
| `evidence_completeness` | 0 to 1 | Completeness of submitted evidence |

**Prompt engineering strategy:**
- **Low temperature (0.1)** — near-deterministic scoring for consistency
- **Structured JSON output** with explicit field definitions and range constraints
- **Neutral default (0.5)** fallback when LLM is unavailable or fails
- **Output clamping** — all values clamped to valid ranges programmatically
- **Graceful degradation** — the ML model works without enrichment; enrichment adds inference-time signal

### 4.2 Multi-Persona Explanation

For a given claim and prediction, the LLM generates explanations for two personas:

**Customer persona:**
- Tone: empathetic, plain language, no jargon
- Output: `decision_summary`, `key_factors`, `missing_information`, `next_steps`

**Claims Adjuster persona:**
- Tone: professional, evidence-focused, operationally actionable
- Output: `decision_summary`, `key_factors`, `risk_flags`, `evidence_gaps`, `recommended_action`

**Prompt engineering strategy for persona differentiation:**
1. **Shared system prompt** enforces grounded reasoning (no speculation, no model internals)
2. **Persona-specific instructions** define tone, goal, and JSON output schema
3. **Evidence payload** is assembled from claim data + ML output (top factors, confidence) — the LLM never sees model weights or raw features
4. **`json_mode=True`** enforces structured output at the API level (not just prompt-level)
5. **Temperature 0.3** — slightly higher than enrichment for natural phrasing while maintaining consistency

### 4.3 Synthetic Claim Generation (Optional)

LLM generates targeted synthetic scenarios for model testing:

- **Scenario types:** borderline decline cases, fraudulent patterns, under-represented claim types
- **Schema-guided:** the LLM receives the exact field schema with valid ranges
- **Temperature 0.7** — higher for creative diversity
- **Synthetic tag:** every generated claim is tagged `_synthetic: true` for traceability

**Prompt strategy:** the prompt specifies the exact JSON schema, value ranges, and the target scenario type. This constrains the LLM to produce structurally valid claims while focusing on the requested edge cases.

### 4.4 Multi-Provider LLM Support

The system supports 8 LLM providers through a unified interface:

| Provider | SDK | Notes |
|----------|-----|-------|
| OpenAI | `openai` | Default, json_mode support |
| Groq | `openai` (compatible) | Multi-key rotation on 429 |
| OpenRouter | `openai` (compatible) | Access to any model |
| Ollama | `openai` (compatible) | Local inference, no API key |
| Anthropic | `anthropic` | Native SDK |
| Google Gemini | `google-genai` | Native SDK |
| Azure OpenAI | `openai` | Enterprise-grade |
| AWS Bedrock | `boto3` | IAM-authenticated |

All providers return a normalized `LLMResponse(content, prompt_tokens, completion_tokens)`.

---

## 5. API & Service Design

### 5.1 Endpoints

| Method | Path | LLM? | ML? | Purpose |
|--------|------|------|-----|---------|
| `GET` | `/health` | No | No | Health check (model + LLM status) |
| `POST` | `/predict-and-explain` | Yes | Yes | ML prediction + LLM explanation |
| `POST` | `/enrich` | Yes | No | LLM data enrichment (6 features) |
| `POST` | `/enrich-predict-explain` | Yes | Yes | Full pipeline in one call |
| `POST` | `/generate-synthetic` | Yes | No | Synthetic claim generation |

### 5.2 Design Decisions

- **Pydantic validation:** All requests validated before handlers run. Invalid persona values return 422.
- **Graceful degradation:** `/predict` works without LLM credentials. LLM endpoints return 503 when unconfigured.
- **Lifespan startup:** ML model loaded once at startup. LLM services initialized only if credentials exist.
- **All-optional fields:** The sklearn pipeline's imputers handle missing claim fields.

### 5.3 Containerization

A multi-stage Dockerfile is provided:
1. **Builder stage** — installs dependencies into a clean prefix
2. **Runtime stage** — copies only installed packages and application code
3. **Non-root user** — runs as `appuser` for security
4. **Health check** — built-in Docker HEALTHCHECK on `/health`

---

## 6. Deployment Strategy (AWS)

### 6.1 Target Architecture — Lambda + SageMaker split

The API orchestration layer and the ML inference layer are deployed independently, keeping each layer thin and independently scalable.

```
Internet
   │
   ▼
API Gateway  (HTTPS, throttling, auth)
   │
   ▼
AWS Lambda  (orchestration only — no heavy ML deps)
   ├──► SageMaker Real-time Endpoint  (sklearn model, <5 ms inference)
   └──► Amazon Bedrock / external LLM  (enrichment + explanation)
```

| AWS Service | Role | Justification |
|-------------|------|---------------|
| **API Gateway** | HTTPS entry point | Throttling, auth, request validation — no infra to manage |
| **AWS Lambda** | Orchestration layer | Thin function: routes requests, calls SageMaker + LLM, returns response |
| **SageMaker Real-time Endpoint** | ML inference | Serves the sklearn pipeline; independently scalable and versioned |
| **Amazon S3** | Artifact storage | Model artifacts, prompt versions, training data |
| **Amazon CloudWatch** | Monitoring | Metrics, logs, tracing, alarms |
| **Langfuse** | LLM observability | Trace every enrichment & explanation generation: prompt version, input/output, token usage, latency. Self-hostable or SaaS (`cloud.langfuse.com`). Disabled automatically when keys are absent. |
| **Amazon Bedrock** (or external LLM) | LLM inference | Managed LLM serving with IAM auth |
| **AWS Secrets Manager** | Credentials | API keys for external LLM providers |

### 6.2 Why Lambda + SageMaker over alternatives

| Option | Pros | Cons | Verdict |
|--------|------|------|---------|
| **Lambda + SageMaker** | True separation of concerns; Lambda has no heavy deps; model updates without API redeployment; pay-per-invocation | Extra network hop (~20–50 ms intra-VPC) | **Selected** |
| Lambda (model bundled) | Simple | Exceeds 250 MB limit with sklearn/pandas/numpy; cold-start 3–8 s | Rejected |
| ECS Fargate + ECR | Always-warm container | Docker build pipeline, ALB, ECR required; higher baseline cost | Rejected |
| EC2 | Full control | Operational burden, no auto-scaling out of the box | Rejected |

**Key advantages of the split:**
- Lambda package is ~10 MB (pydantic, httpx, boto3 only) — no sklearn, no pandas
- SageMaker endpoint can be updated (new model version) without touching the Lambda function
- Each layer scales independently
- API Gateway + Lambda = zero idle cost at low traffic

### 6.3 Cost Considerations

- **LLM inference** is the dominant cost driver. Mitigation: enrichment caching, batch processing, model selection (prefer `gpt-4o-mini` or Groq/free-tier for development).
- **Lambda** is billed per invocation + GB-seconds — significantly cheaper than a continuously-running container at low-to-medium traffic.
- **SageMaker endpoint** has an idle cost (~$0.10/hr for `ml.t3.medium`). At very low traffic, the model can be loaded from S3 inside the Lambda itself as a fallback.
- **S3 storage** costs are negligible for model artifacts (~MB range).

### 6.4 Infrastructure as Code

The prototype includes:
- `Dockerfile` — kept for local development and testing only
- `.github/workflows/ci.yml` — CI/CD pipeline
- `.env.example` — configuration templating

Production IaC would use **AWS SAM** or **AWS CDK** to provision Lambda, API Gateway, SageMaker endpoint, S3, CloudWatch, and Secrets Manager as a single deployable stack. The `Dockerfile` is not deployed to production under this strategy.

---

## 7. MLOps / LLMOps

### 7.1 CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/ci.yml`) implements:

1. **Test stage** — install dependencies, run `pytest`, optional training smoke test
2. **Docker stage** — build image, verify container starts and `/health` responds

**Production extension:**
- Add model evaluation gate: deploy only if metrics meet thresholds
- Add prompt regression tests: verify explanation quality on a fixed test set
- Add container scanning (Trivy/Snyk) for vulnerability detection
- Deploy Lambda function package and update SageMaker endpoint on main-branch merges

### 7.2 Model Versioning

- The trained model is a single `model.joblib` file (the entire sklearn Pipeline)
- Feature metadata is stored in `feature_names.json`
- Evaluation metrics are stored in `evaluation_metrics.json`
- In production: store all three in S3 with version prefixes (e.g., `s3://models/v1.2.0/model.joblib`)

### 7.3 Prompt Versioning

- All prompts live in `src/llm/prompts.py` — version-controlled with the codebase
- Each API response includes `model_used` and `provider` fields for traceability
- In production: prompts could be stored in S3 alongside model artifacts, loaded dynamically, and A/B tested
- **Langfuse prompt linking** — `src/llm/tracing.py` fetches a versioned prompt object from Langfuse via `get_prompt_link(name)` and attaches it to each generation trace. Register prompts by uploading `artifacts/prompts/*_v1.json` to the Langfuse dashboard under the matching name (`enrichment_prompt`, `explanation_prompt`). This creates an immutable link between every trace and the exact prompt version that produced it.

### 7.4 Data Pipeline

```
S3 (raw data) → Preprocessing → Feature Engineering → Training → S3 (artifacts)
                                                           ↓
                                                    SageMaker (serving)
```

Retraining triggers: scheduled (weekly), data volume threshold, or drift detection alert.

---

## 8. Evaluation & Monitoring

### 8.1 ML Model Evaluation

| Metric | Current Value | Purpose |
|--------|--------------|---------|
| ROC-AUC | 0.7017 | Discrimination ability |
| PR-AUC | 0.3344 | Precision-recall for minority class |
| Declined F1 | 0.3725 | Business-critical class performance |
| Accuracy | 0.7309 | Overall correctness (secondary) |

**Cross-validation** (5-fold stratified) confirms stability: ROC-AUC = 0.7034 ± 0.0307.

### 8.2 GenAI Output Evaluation

| Dimension | How to Evaluate |
|-----------|-----------------|
| **Groundedness** | Check if every claim in the explanation maps to the evidence payload |
| **Persona adherence** | Verify tone, terminology, and output schema match the persona spec |
| **Schema validity** | Parse returned JSON — reject malformed responses |
| **Consistency** | Same claim should produce similar explanations across repeated calls |
| **Actionability** | Customer explanations include next steps; adjuster explanations include recommendations |
| **Latency** | Track LLM response time (target < 3s for explanation) |
| **Cost** | Track token usage per request (prompt + completion) |
| **Langfuse tracing** | Each `enrich_claim` and `explain_claim` generation is captured with full input/output, token counts, model name, and prompt version link; enables offline scoring and regression comparison across prompt versions |

### 8.3 Production Monitoring Plan

| Signal | Tool | Alert Threshold |
|--------|------|-----------------|
| **Feature drift** | CloudWatch custom metrics | KL divergence > 0.1 on key features |
| **Prediction distribution shift** | CloudWatch | Decline rate changes > 5pp from baseline |
| **LLM latency** | CloudWatch | P95 > 5s |
| **LLM error rate** | CloudWatch | > 5% of requests return fallback defaults |
| **LLM traces / quality** | Langfuse | Groundedness score < 0.8; schema validation failure rate > 2% |
| **Explanation quality** | Periodic sampling + human review | Groundedness score < 0.8 |
| **API health** | API Gateway health checks | `/health` returns non-200 |
| **Cost** | AWS Cost Explorer | LLM spend > budget threshold |

### 8.4 Drift Detection Strategy

- **Feature drift:** compare incoming feature distributions against the training set baseline using Kolmogorov-Smirnov or Population Stability Index
- **Concept drift:** monitor actual outcomes (when available) against predictions — track Declined F1 on a rolling window
- **LLM output drift:** track average explanation length, JSON schema validation rate, and persona adherence score over time

---

## 9. Responsible AI

### 9.1 Design Safeguards

- **LLM is not the decision-maker.** The ML model produces the prediction; the LLM only enriches and explains.
- **Grounded explanations only.** The LLM receives a curated evidence payload and is instructed not to speculate.
- **Human-in-the-loop.** Low-confidence predictions (< 0.6) should be routed to manual adjuster review.
- **Transparency.** Every API response includes the model used, provider, and token usage.

### 9.2 Fairness Considerations

- **Subgroup analysis:** evaluate model performance sliced by `country`, `channel`, and `claimType` to detect disparate impact.
- **Text bias:** TF-IDF features on multilingual narratives may disadvantage non-English claimants — multilingual embeddings would mitigate this.
- **Enrichment bias:** LLM-derived scores (e.g., fraud risk) may encode societal biases — these scores should be audited for subgroup disparities.

### 9.3 Data Privacy

- No personally identifiable information (PII) is sent to external LLMs in the current implementation — only claim attributes and narratives.
- In production: implement PII scrubbing before LLM calls, or use a self-hosted model (Ollama/Bedrock) for sensitive data.

---

## 10. Assumptions & Trade-offs

| Assumption | Rationale |
|-----------|-----------|
| `status` is the prediction target | Most natural binary outcome in the dataset |
| `Declined` is the business-critical class | Incorrect denials have higher business impact |
| Neutral enrichment defaults (0.5) at training time | Trade-off for API cost; production would batch-enrich training data |
| Logistic Regression over gradient boosting | Prioritizes interpretability and native calibration for this prototype size |
| TF-IDF over embeddings | Sufficient for 2,880 rows; embeddings are the natural next step |
| External LLM API | Prototype uses OpenAI/Groq/etc.; production could use Bedrock or self-hosted |

---

## 11. Future Improvements

1. **Threshold tuning** — optimize the decision threshold for Declined class recall vs. precision
2. **Multilingual embeddings** — replace TF-IDF with `sentence-transformers` for better cross-language generalization
3. **Ensemble models** — LightGBM / CatBoost for structured features, combined with text model
4. **Full training-time enrichment** — batch-enrich all 2,880 training rows for richer signal
5. **Calibration analysis** — Platt scaling or isotonic regression for well-calibrated probabilities
6. **Automated fairness audit** — subgroup analysis by country, channel, claim type
7. **Human feedback loop** — collect adjuster feedback on explanations for prompt improvement
8. **Prompt A/B testing** — compare prompt variants on explanation quality metrics
9. **Model registry** — MLflow or SageMaker Model Registry for versioned artifact management
10. **Real-time monitoring dashboard** — Grafana/CloudWatch dashboard for all metrics in Section 8
