# GenAI-Powered Claim Approval Agent

A take-home prototype for the **bolttech Senior GenAI / ML Engineer** case study.

This repository implements an **AI-assisted claim decision support system** that predicts insurance claim outcomes from structured claim data and multilingual claim narratives, uses Generative AI to **enrich claims with derived features** and produce **grounded, persona-specific explanations** for different stakeholders.

> **Design principle:** the LLM enriches, the ML model predicts, and the LLM explains — using grounded evidence throughout. The LLM is **not** the final decision-maker.

> **Pipeline:** Claim → LLM Enrich → ML Predict → LLM Explain

## Why this project exists

Insurance claim workflows require more than a binary prediction. In practice, teams need:

- a consistent and auditable decision signal
- transparent explanations tailored to different audiences
- a deployable service interface
- a practical path to MLOps and LLMOps in production

This take-home focuses on building a prototype that balances all four.

## Problem statement

Using a provided mock dataset of insurance claim records, the goal is to build a system that:

1. predicts claim approval outcome from structured claim data and claim narratives
2. generates persona-specific explanations for the prediction
3. optionally proposes targeted synthetic claim scenarios for robustness testing
4. is designed with cloud deployment, monitoring, and model / prompt versioning in mind

## Current repository status

The implementation is **complete and functional**:

- **ML pipeline** — preprocessing, feature engineering, model training, evaluation, and inference
- **LLM data enrichment** — 6 derived features (sentiment, detail, fraud risk, consistency, urgency, evidence completeness)
- **LLM explanation layer** — persona-specific (customer / adjuster) grounded explanations
- **Multi-provider LLM support** — 8 providers: OpenAI, Groq, OpenRouter, Gemini, Anthropic, Azure OpenAI, AWS Bedrock, Ollama
- **REST API** — FastAPI service with 5 endpoints (predict+explain, enrich, full pipeline, synthetic, health)
- **Synthetic generation** — LLM-powered targeted scenario generation for testing
- **Langfuse observability** — optional LLM tracing (`src/llm/tracing.py`); all enrichment and explanation calls are traced with prompt version links when keys are configured
- **Tests** — unit tests for preprocessing and API endpoints (9/9 passing)
- **Trained model artifact** — saved at `artifacts/model/model.joblib`
- **Interactive notebook** — end-to-end demo in `notebooks/demo_pipeline.ipynb`

### Model performance (test set)

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.7017 |
| PR-AUC | 0.3344 |
| Accuracy | 0.7309 |
| Declined Precision | 0.2949 |
| Declined Recall | 0.5055 |
| Declined F1 | 0.3725 |

## Architecture

### System pipeline

![System Pipeline](docs/images/pipeline.png)

### API endpoints

![API Endpoints](docs/images/api-endpoints.png)

### Target AWS deployment architecture

![AWS Architecture](docs/images/aws-architecture.png)

### Graceful degradation

![Graceful Degradation](docs/images/degradation.png)

## Proposed solution overview

The solution is designed as five layers:

### 1. LLM data enrichment layer

Before prediction, the LLM analyses each claim's narrative and structured fields to derive 6 enrichment features:

| Feature | Range | Meaning |
|---------|-------|---------|
| `narrative_sentiment` | -1 to 1 | Emotional tone of the claim narrative |
| `narrative_detail_score` | 0 to 1 | Specificity and detail of the description |
| `fraud_risk_score` | 0 to 1 | Estimated fraud risk from inconsistencies |
| `claim_consistency_score` | 0 to 1 | How well claim fields agree with each other |
| `urgency_score` | 0 to 1 | Apparent urgency from damage severity |
| `evidence_completeness` | 0 to 1 | Completeness of submitted evidence |

At training time, neutral defaults (0.5) are used. At inference time, the LLM enriches each claim in real-time or from cache.

### 2. Prediction layer

A supervised model predicts whether a claim is likely to be `Completed` or `Declined`.

Implementation:

- LogisticRegression with balanced class weights (Pipeline-wrapped)
- robust preprocessing: tolerant date parsing, imputation, weak-column removal
- text-aware modeling via TF-IDF (3,000 features, bigrams, sublinear TF)
- hybrid feature set: 15 numeric + 6 LLM-enrichment + 7 categorical + TF-IDF text features
- calibrated probabilities for downstream explanation and routing

### 3. Evidence / grounding layer

Before calling the LLM for explanation, the system assembles a structured evidence payload containing:

- core claim attributes and enrichment scores
- model prediction and score
- top contributing factors
- missing or ambiguous information
- optional business-rule observations

This keeps explanation generation grounded and auditable.

### 4. Generative AI explanation layer

For a given claim, the LLM generates explanations for two personas:

- **Customer** — clear, empathetic, plain-language explanation and next steps
- **Claims Adjuster** — concise operational summary, key evidence, and recommended follow-up

Implemented guardrails:

- persona-specific prompts with structured JSON output schema
- system instruction enforcing grounded-only reasoning
- `json_object` response format
- explanation constrained to supplied evidence payload
- temperature 0.3 for consistency

### 5. API and operational layer

The prototype exposes all capabilities through a FastAPI service with 5 endpoints, supporting the full Enrich → Predict → Explain pipeline in a single call.

## Initial data findings

A first-pass audit of the provided dataset (`claim_use_case_dataset.xlsx`) surfaced the following:

- **Rows:** 2,880
- **Columns:** 35
- **Likely target:** `status` with `Completed` vs `Declined`
- **Class balance:** `Declined` is about **15.7%** of the dataset
- **Narrative field:** `issueDesc` is present for all rows and appears highly informative
- **Text quality:** multilingual, partially redacted, and affected by encoding noise in some rows
- **Data quality:** several columns have high missingness, and a few fields are near-constant / low-signal

Observed examples of data challenges:

- mixed date formats across policy and purchase dates
- multilingual narratives (including Nordic and Dutch text)
- redaction markers such as `***`
- potential encoding artifacts
- heavily imbalanced claim types and channels

## Ablation study

A controlled ablation study validates each layer of the feature pipeline. All variants use the same 80/20 holdout split and 5-fold cross-validation with identical preprocessing.

### Holdout results (20% test set, 576 rows)

| Variant | ROC-AUC | PR-AUC | Declined F1 |
|---------|---------|--------|-------------|
| Structured-only (numeric + categorical) | 0.6272 | 0.2409 | 0.3392 |
| Text-only (TF-IDF) | 0.6773 | 0.3363 | 0.4035 |
| **Hybrid (structured + text)** | **0.7017** | **0.3344** | **0.3725** |

### 5-fold cross-validation (mean ± std)

| Variant | ROC-AUC | PR-AUC | Declined F1 |
|---------|---------|--------|-------------|
| Structured-only | 0.6400 ± 0.0419 | 0.2636 ± 0.0545 | 0.3330 ± 0.0322 |
| Text-only | 0.6917 ± 0.0115 | 0.3404 ± 0.0188 | 0.3812 ± 0.0191 |
| **Hybrid** | **0.7034 ± 0.0307** | **0.3518 ± 0.0576** | **0.3850 ± 0.0340** |

### Key findings

1. **Text > Structured**: TF-IDF text features alone (+5pp ROC-AUC) outperform structured fields, confirming the claim narrative is the strongest signal
2. **Hybrid > Either alone**: Combining both yields another +2.4pp ROC-AUC lift and the lowest CV variance
3. **LLM enrichment (inference-time)**: A fourth variant adds 6 LLM-derived features at inference time only. With only 33% of test rows successfully enriched (provider quota limits), the observed lift was negligible (ROC-AUC Δ = −0.0003). A full enrichment run is needed for a conclusive comparison — the architecture supports re-running via `python -m src.models.ablation --enrich`

The ablation script lives at `src/models/ablation.py` and saves detailed results to `artifacts/reports/ablation_results.json`.

## Planned technical approach

## Data processing

Planned preprocessing steps:

- normalize date fields with tolerant parsing
- handle missing values explicitly
- remove or downweight near-constant columns
- standardize categorical fields
- preserve claim narratives for text modeling
- produce reproducible train / validation splits

## Modeling

Planned candidate approaches:

- **Structured baseline:** logistic regression and/or gradient-boosted trees
- **Text baseline:** TF-IDF + logistic regression
- **Hybrid option:** structured features + text features or embeddings

Primary evaluation metrics:

- PR-AUC
- ROC-AUC
- precision, recall, and F1 for `Declined`
- confusion matrix
- threshold tradeoff analysis

Why these metrics:

- the business-critical class is the minority decline class
- accuracy alone would hide poor decline detection

## Generative AI design

The LLM layer is intended to be **grounded**, **persona-aware**, and **traceable**.

Planned prompting strategy:

- a system instruction focused on factual, grounded reasoning
- persona-specific output shaping
- a structured JSON payload containing only approved evidence
- structured response fields such as:
  - `decision_summary`
  - `key_factors`
  - `missing_information`
  - `recommended_next_action`

Implemented GenAI use cases:

1. **LLM data enrichment** — 6 derived features per claim (sentiment, detail, fraud, consistency, urgency, evidence)
2. **Multi-persona explanation** — customer and adjuster personas with grounded reasoning
3. **Targeted synthetic claim generation** — LLM-generated edge cases for robustness testing

## Responsible AI and risk management

This prototype is intentionally framed as a **decision-support** system rather than a fully autonomous claims engine.

Planned safeguards include:

- separating prediction from explanation
- routing low-confidence or risky cases to manual review
- tracking model version and prompt version in outputs / logs
- monitoring subgroup performance for fairness concerns
- checking LLM outputs for groundedness and persona adherence

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check — reports model and LLM status |
| `POST` | `/predict-and-explain` | ML prediction + LLM explanation in one call |
| `POST` | `/enrich` | LLM data enrichment — derives 6 features from claim data |
| `POST` | `/enrich-predict-explain` | Full pipeline: LLM enrich → ML predict → LLM explain |
| `POST` | `/generate-synthetic` | LLM-powered synthetic claim generation |

Interactive API docs available at `http://localhost:8000/docs` when running locally.

## AWS-oriented deployment approach

Although the prototype can be built and run locally, the target architecture is designed for AWS.

Planned production-aligned components:

- **Amazon API Gateway** — HTTPS entry point with throttling and auth
- **AWS Lambda** — thin orchestration layer (no heavy ML deps)
- **Amazon SageMaker Real-time Endpoint** — serves the sklearn pipeline for ML inference
- **Amazon S3** — raw data, processed data, artifacts, and prompt versions
- **Amazon Bedrock** or external LLM API — enrichment and explanation generation
- **Amazon CloudWatch** — metrics, logs, tracing, and alerts
- **AWS Secrets Manager** — LLM API keys
- **GitHub Actions** — CI/CD for code, model, and prompt updates
- **AWS SAM / CDK** — infrastructure as code

This deployment plan prioritizes:

- operational simplicity
- auditability
- scalability
- cost awareness for LLM usage
- versioning across data, models, and prompts

## Evaluation and monitoring plan

### ML evaluation

The prediction component will be evaluated using:

- PR-AUC
- ROC-AUC
- recall / precision / F1 for the `Declined` class
- confusion matrix
- subgroup performance slices by country, claim type, and channel
- threshold and calibration analysis where applicable

### LLM evaluation

The explanation component will be evaluated using:

- groundedness
- persona adherence
- consistency with model output
- completeness and actionability
- schema validity
- latency and cost
- **Langfuse traces** — every enrichment and explanation call is captured as a named generation (`enrich_claim`, `explain_claim`) with input/output, token usage, model, and prompt version link; enables offline review, scoring, and prompt regression testing

### Production monitoring

A production version of the system should monitor:

- feature drift
- label or class-distribution drift
- explanation quality drift
- hallucination / unsupported reasoning rate
- latency, throughput, and cost per request
- low-confidence decision volume
- **LLM traces via Langfuse** — token usage, latency, and quality scores per generation; prompt version performance comparison

## Repository structure

The intended repository structure is:

```text
project-bolttech/
├─ .github/
│  └─ workflows/
│     └─ ci.yml         # GitHub Actions CI/CD (test + Docker build)
├─ artifacts/
│  ├─ model/           # model.joblib, feature_names.json
│  └─ reports/         # evaluation_metrics.json, ablation_results.json
├─ data/
│  ├─ raw/
│  └─ processed/
├─ docs/
│  ├─ DESIGN_DOCUMENT.md  # Formal design document (architecture, deployment, evaluation)
│  └─ images/             # Architecture diagrams (Mermaid + PNG)
├─ notebooks/
│  └─ demo_pipeline.ipynb # End-to-end interactive demo
├─ src/
│  ├─ api/
│  │  └─ app.py        # FastAPI application (7 endpoints)
│  ├─ config/
│  │  └─ settings.py   # Pydantic settings from .env (8 LLM providers)
│  ├─ data/
│  │  └─ preprocess.py # Data loading & cleaning
│  ├─ features/
│  │  └─ build_features.py  # Feature pipeline (numeric + enrichment + cat + text)
│  ├─ llm/
│  │  ├─ client.py     # Unified LLM client factory (8 providers)
│  │  ├─ prompts.py    # Prompt templates (enrichment + explanation)
│  │  ├─ enrich.py     # LLM data enrichment service
│  │  ├─ explain.py    # Explanation service
│  │  ├─ synthetic.py  # Synthetic claim generator
│  │  └─ tracing.py    # Optional Langfuse observability helpers
│  ├─ models/
│  │  ├─ train.py      # Training pipeline (supports --enrich flag)
│  │  ├─ predict.py    # Inference / ClaimPredictor
│  │  ├─ evaluate.py   # Evaluation metrics
│  │  └─ ablation.py   # Ablation study (4 variants, holdout + CV)
│  └─ schemas/
│     └─ api_models.py # Pydantic request/response schemas
├─ tests/
│  ├─ test_preprocess.py
│  └─ test_api.py
├─ Dockerfile          # Multi-stage container build
├─ requirements.txt
├─ .env.example
├─ .gitignore
└─ README.md
```

## Local setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and set OPENAI_API_KEY (required for LLM endpoints)

# 4. Train the model
python -m src.models.train

# 5. Run tests
python -m pytest tests/ -v

# 6. Start the API server
uvicorn src.api.app:app --reload
```

### Quick API test

```bash
# Health check
curl http://localhost:8000/health

# Predict and explain (requires LLM API key + trained model)
curl -X POST http://localhost:8000/predict-and-explain \
  -H "Content-Type: application/json" \
  -d '{
    "claim": {
      "excessFee": 50, "rrp": 500, "balanceRRP": 450,
      "coverage": "ADLD", "policyStatus": "Active",
      "channel": "Online Portal", "claimType": "Accidental Damage",
      "country": "NL", "issueDesc": "screen cracked after dropping phone",
      "turnOnOff": 1, "touchScreen": 1, "frontCamera": 1,
      "backCamera": 1, "audio": 1, "mic": 1, "buttons": 1,
      "connection": 1, "charging": 1, "policy_duration_days": 365,
      "days_purchase_to_policy": 60
    },
    "persona": "customer"
  }'

# Full pipeline: enrich + predict + explain
curl -X POST http://localhost:8000/enrich-predict-explain \
  -H "Content-Type: application/json" \
  -d '{
    "claim": {
      "excessFee": 50, "rrp": 500, "balanceRRP": 450,
      "coverage": "ADLD", "policyStatus": "Active",
      "channel": "Online Portal", "claimType": "Theft",
      "country": "NL", "issueDesc": "phone was stolen from my bag"
    },
    "persona": "customer"
  }'
```

## Environment variables

Copy `.env.example` to `.env` and configure:

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_ENV` | `local` | Environment (local / staging / production) |
| `LLM_PROVIDER` | `openai` | LLM backend (`openai`, `groq`, `openrouter`, `gemini`, `anthropic`, `azure_openai`, `bedrock`, `ollama`) |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |
| `GROQ_API_KEYS` | — | Comma-separated Groq keys (supports multi-key rotation) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.3-70b-instruct` | OpenRouter model |
| `GEMINI_API_KEY` | — | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-20250514` | Anthropic model |
| `MODEL_ARTIFACT_PATH` | `artifacts/model/model.joblib` | Path to trained model |
| `LANGFUSE_PUBLIC_KEY` | — | Langfuse public key (optional — tracing disabled when absent) |
| `LANGFUSE_SECRET_KEY` | — | Langfuse secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host (use `http://localhost:3000` for self-hosted) |

All endpoints require an LLM API key except `/health`. LLM endpoints (`/enrich`, `/predict-and-explain`, `/enrich-predict-explain`, `/generate-synthetic`) gracefully degrade to 503 when unconfigured.

## Assumptions

Working assumptions for this prototype:

- `status` is the prediction target (`Completed` vs `Declined`)
- `Declined` is the business-critical minority class
- the LLM is used for explanation, not final decision authority
- text narratives are preserved because they carry the strongest predictive signal
- local implementation is the prototype target, with AWS deployment described in the design document

## Known limitations

- model performance on the minority `Declined` class has room for improvement (F1 0.37) — next steps would include threshold tuning, ensemble methods, or richer text representations
- LLM enrichment lift is inconclusive due to API quota exhaustion during testing (only 33% of test rows enriched) — re-run with `python -m src.models.ablation --enrich` when quota resets
- LLM explanation quality depends on the API key and model configured in `.env`
- synthetic data generation is functional but not evaluated for distribution fidelity
- fairness and calibration analysis are described in the design doc but not yet automated
- the dataset is small (2,880 rows) — production would benefit from more training data

## Supporting documents

- `docs/DESIGN_DOCUMENT.md` — formal design document covering architecture, implementation, deployment, evaluation, and responsible AI
- `.github/workflows/ci.yml` — GitHub Actions CI/CD pipeline (test + Docker build)
- `Dockerfile` — multi-stage container build for cloud deployment

## Next steps

Potential improvements beyond the current prototype:

1. **Stronger text representations** — multilingual embeddings (e.g. `sentence-transformers`) instead of TF-IDF
2. **Threshold tuning** — optimize the decision threshold for the `Declined` class to improve recall
3. **Ensemble models** — gradient-boosted trees (LightGBM / CatBoost) for structured features
4. **LLM enrichment at training time** — enrich all 2,880 training rows via batch LLM calls for richer signal
5. **Calibration analysis** — Platt scaling or isotonic regression for well-calibrated probabilities
6. **Fairness audit** — automated subgroup analysis by country, channel, and claim type
7. **Human feedback loop** — collect adjuster feedback on explanations for prompt improvement
8. **Production deployment** — deploy Lambda orchestration + SageMaker endpoint via AWS SAM/CDK, add CloudWatch monitoring
9. **Prompt versioning** — track prompt templates alongside model versions in artifact storage

## Reviewer summary

This project is a practical GenAI + ML prototype for insurance claims decision support. The full pipeline is: **Claim → LLM Enrich → ML Predict → LLM Explain**. The solution separates enrichment, prediction, and explanation into distinct layers, supports 8 LLM providers with automatic key rotation, prioritizes robustness over model complexity, and is designed to evolve into a monitored, auditable, cloud-deployable system.
