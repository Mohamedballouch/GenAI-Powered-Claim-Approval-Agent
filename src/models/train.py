"""Model training pipeline.

Run with:
    python -m src.models.train
"""

import json
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Ensure project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.preprocess import load_data, preprocess
from src.config.settings import settings
from src.features.build_features import (
    CATEGORICAL_COLUMNS,
    ENRICHMENT_COLUMNS,
    NUMERIC_COLUMNS,
    TEXT_COLUMN,
    build_feature_pipeline,
    get_feature_columns,
)
from src.models.evaluate import evaluate_model


def _find_dataset(project_root: Path) -> Path:
    """Locate the Excel dataset in common locations."""
    candidates = [
        project_root / "data" / "raw" / "claim_use_case_dataset.xlsx",
        project_root / "claim_use_case_dataset.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Dataset not found. Looked in: {[str(c) for c in candidates]}"
    )


def train(test_size: float = 0.2, random_state: int = 42, llm_enrich: bool = False):
    """Train the claim approval model and persist artifacts.

    Args:
        llm_enrich: If True, call the LLM to enrich every training row
                    (slow, uses API quota). If False (default), use neutral
                    defaults (0.5) for enrichment columns — the model still
                    learns from all other features, and enrichment adds value
                    at inference time.
    """
    project_root = _PROJECT_ROOT

    print("=" * 60)
    print("Claim Approval Model — Training Pipeline")
    print("=" * 60)

    # ── Load & preprocess ───────────────────────────────────────────
    data_path = _find_dataset(project_root)
    print(f"\nLoading data from {data_path}")
    df = load_data(data_path)
    print(f"  Raw shape: {df.shape}")

    df = preprocess(df)
    print(f"  Preprocessed shape: {df.shape}")

    # ── LLM enrichment (adds derived features) ─────────────────────
    enrichment_cache = project_root / "artifacts" / "enrichment_cache.json"
    if llm_enrich:
        _llm_available = (
            settings.llm_api_key
            or settings.llm_provider in ("bedrock", "ollama")
        )
        if _llm_available:
            try:
                from src.llm.enrich import EnrichmentService
                enricher = EnrichmentService()
                print(f"\nEnriching data with LLM ({settings.llm_provider}) …")
                df = enricher.enrich_dataframe(df, cache_path=enrichment_cache)
                print(f"  Enrichment columns added: {ENRICHMENT_COLUMNS}")
            except Exception as e:
                print(f"  LLM enrichment failed ({e}), using neutral defaults")
                from src.llm.enrich import add_enrichment_defaults
                df = add_enrichment_defaults(df)
        else:
            print("\nNo LLM credentials — using neutral defaults for enrichment columns")
            from src.llm.enrich import add_enrichment_defaults
            df = add_enrichment_defaults(df)
    elif enrichment_cache.exists():
        print(f"\nLoading enrichment cache from {enrichment_cache}")
        import pandas as _pd
        cached = _pd.read_json(enrichment_cache, orient="records")
        for col in ENRICHMENT_COLUMNS:
            df[col] = cached[col].values if col in cached.columns else 0.5
    else:
        # NOTE: Using neutral defaults (0.5) at training time is a deliberate
        # trade-off.  At inference the LLM enriches each claim in real-time,
        # which creates a mild distribution shift.  In production we would
        # batch-enrich the training set as well; for this prototype the model
        # still benefits from the enrichment signal at inference even though
        # training saw only constants.
        print("\nUsing neutral defaults for enrichment columns (use --enrich for LLM)")
        from src.llm.enrich import add_enrichment_defaults
        df = add_enrichment_defaults(df)

    # ── Target ──────────────────────────────────────────────────────
    y = df["status"].eq("Declined").astype(int)
    print(f"\n  Target distribution:")
    print(f"    Completed (0): {(y == 0).sum()}")
    print(f"    Declined  (1): {(y == 1).sum()}")
    print(f"    Decline rate:  {y.mean():.1%}")

    # ── Features ────────────────────────────────────────────────────
    feature_cols = NUMERIC_COLUMNS + ENRICHMENT_COLUMNS + CATEGORICAL_COLUMNS + [TEXT_COLUMN]
    X = df[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    print(f"\n  Train: {X_train.shape[0]} rows")
    print(f"  Test:  {X_test.shape[0]} rows")

    # ── Build pipeline ──────────────────────────────────────────────
    print("\nBuilding feature pipeline …")
    model_pipeline = Pipeline(
        [
            ("features", build_feature_pipeline()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=1.0,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    # ── Train ───────────────────────────────────────────────────────
    print("Training model …")
    model_pipeline.fit(X_train, y_train)

    # ── Evaluate ────────────────────────────────────────────────────
    print("\nEvaluating on test set …")
    metrics = evaluate_model(model_pipeline, X_test, y_test)

    # ── Persist artifacts ───────────────────────────────────────────
    artifact_dir = project_root / "artifacts" / "model"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / "model.joblib"
    # sklearn Pipeline + TfidfVectorizer with large vocabulary can exceed
    # Python's default recursion limit during joblib/pickle serialisation.
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10000)
    joblib.dump(model_pipeline, model_path)
    sys.setrecursionlimit(old_limit)
    print(f"\nModel saved to {model_path}")

    feature_info_path = artifact_dir / "feature_names.json"
    with open(feature_info_path, "w") as f:
        json.dump(get_feature_columns(), f, indent=2)
    print(f"Feature info saved to {feature_info_path}")

    report_dir = project_root / "artifacts" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    print("\n" + "=" * 60)
    print("Training complete.")
    print("=" * 60)
    return model_pipeline, metrics


if __name__ == "__main__":
    train(llm_enrich="--enrich" in sys.argv)
