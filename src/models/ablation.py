"""End-to-end ablation study: compare pipeline variants.

Variants evaluated:
  1. structured_only    — numeric + categorical features
  2. text_only          — TF-IDF on issueDesc
  3. hybrid             — structured + text (enrichment defaults = 0.5)
  4. hybrid_llm         — structured + text + real LLM enrichment

Run:
    python -m src.models.ablation               # variants 1-3 (no LLM needed)
    python -m src.models.ablation --enrich      # all 4 variants (needs LLM creds)
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.preprocess import load_data, preprocess
from src.features.build_features import (
    CATEGORICAL_COLUMNS,
    ENRICHMENT_COLUMNS,
    NUMERIC_COLUMNS,
    TEXT_COLUMN,
    _fill_empty,
)
from src.models.evaluate import evaluate_model

# ── Shared classifier config ────────────────────────────────────────────────

CLF_PARAMS = dict(max_iter=2000, class_weight="balanced", C=1.0, solver="lbfgs")


# ── Feature pipeline builders per variant ────────────────────────────────────

def _numeric_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])


def _cat_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])


def _text_pipe():
    return Pipeline([
        ("fillna", FunctionTransformer(_fill_empty, validate=False)),
        ("tfidf", TfidfVectorizer(
            max_features=3000, ngram_range=(1, 2),
            min_df=2, sublinear_tf=True,
        )),
    ])


def build_structured_only():
    """Numeric + categorical (no text, no enrichment)."""
    features = ColumnTransformer([
        ("num", _numeric_pipe(), NUMERIC_COLUMNS),
        ("cat", _cat_pipe(), CATEGORICAL_COLUMNS),
    ], remainder="drop")
    return Pipeline([("features", features), ("classifier", LogisticRegression(**CLF_PARAMS))])


def build_text_only():
    """TF-IDF on issueDesc only."""
    features = ColumnTransformer([
        ("text", _text_pipe(), TEXT_COLUMN),
    ], remainder="drop")
    return Pipeline([("features", features), ("classifier", LogisticRegression(**CLF_PARAMS))])


def build_hybrid(include_enrichment: bool = False):
    """Structured + text, optionally including enrichment columns."""
    num_cols = NUMERIC_COLUMNS + (ENRICHMENT_COLUMNS if include_enrichment else [])
    features = ColumnTransformer([
        ("num", _numeric_pipe(), num_cols),
        ("cat", _cat_pipe(), CATEGORICAL_COLUMNS),
        ("text", _text_pipe(), TEXT_COLUMN),
    ], remainder="drop")
    return Pipeline([("features", features), ("classifier", LogisticRegression(**CLF_PARAMS))])


# ── Main ablation runner ────────────────────────────────────────────────────

def _find_dataset() -> Path:
    candidates = [
        _PROJECT_ROOT / "data" / "raw" / "claim_use_case_dataset.xlsx",
        _PROJECT_ROOT / "claim_use_case_dataset.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Dataset not found: {[str(c) for c in candidates]}")


def _enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add real LLM enrichment columns (uses API quota)."""
    from src.llm.enrich import EnrichmentService

    cache_path = _PROJECT_ROOT / "artifacts" / "enrichment_cache.json"
    enricher = EnrichmentService()
    print(f"    Enriching {len(df)} rows via LLM (cached at {cache_path}) ...")
    return enricher.enrich_dataframe(df, cache_path=cache_path)


def run_ablation(
    llm_enrich: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
):
    """Train all variants and produce a comparison report."""
    print("=" * 65)
    print("  Ablation Study — Pipeline Variant Comparison")
    print("=" * 65)

    # ── Data ────────────────────────────────────────────────────────
    data_path = _find_dataset()
    print(f"\nLoading data from {data_path}")
    df_raw = load_data(data_path)
    df = preprocess(df_raw)

    y = df["status"].eq("Declined").astype(int)
    print(f"  Rows: {len(df)}  |  Decline rate: {y.mean():.1%}")

    # Feature columns needed by each variant
    structured_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    text_cols = [TEXT_COLUMN]
    hybrid_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [TEXT_COLUMN]
    hybrid_llm_cols = NUMERIC_COLUMNS + ENRICHMENT_COLUMNS + CATEGORICAL_COLUMNS + [TEXT_COLUMN]

    # ── Prepare enrichment variants of the dataframe ────────────────
    from src.llm.enrich import add_enrichment_defaults

    df_defaults = add_enrichment_defaults(df.copy())

    # ── Define variants ─────────────────────────────────────────────
    # Always pass DataFrames (not Series) so ColumnTransformer can index by name.
    all_cols = list(set(hybrid_llm_cols))  # superset of all needed columns
    X_defaults = df_defaults[[c for c in all_cols if c in df_defaults.columns]]

    variants = [
        {
            "name": "structured_only",
            "label": "Structured-only (num + cat)",
            "pipeline": build_structured_only(),
            "X": X_defaults,
        },
        {
            "name": "text_only",
            "label": "Text-only (TF-IDF)",
            "pipeline": build_text_only(),
            "X": X_defaults,
        },
        {
            "name": "hybrid",
            "label": "Hybrid (structured + text)",
            "pipeline": build_hybrid(include_enrichment=False),
            "X": X_defaults,
        },
    ]

    # ── Evaluate each variant ───────────────────────────────────────
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    results = []
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    for v in variants:
        name, label, pipe, X = v["name"], v["label"], v["pipeline"], v["X"]
        print(f"\n{'─'*65}")
        print(f"  Variant: {label}")
        print(f"{'─'*65}")

        # Holdout evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y,
        )

        t0 = time.perf_counter()
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(10000)
        pipe.fit(X_train, y_train)
        sys.setrecursionlimit(old_limit)
        train_time = time.perf_counter() - t0

        holdout = evaluate_model(pipe, X_test, y_test)

        # Cross-validation
        print(f"  Running {cv_folds}-fold CV ...")
        cv_pipe = _clone_pipeline(v)
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(10000)
        cv_scores = cross_validate(
            cv_pipe, X, y, cv=cv, scoring=scoring, n_jobs=1,
        )
        sys.setrecursionlimit(old_limit)

        entry = {
            "variant": name,
            "label": label,
            "holdout": holdout,
            "train_time_s": round(train_time, 2),
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(cv_scores["test_pr_auc"].mean()), 4),
            "cv_pr_auc_std": round(float(cv_scores["test_pr_auc"].std()), 4),
            "cv_f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_f1_std": round(float(cv_scores["test_f1"].std()), 4),
            "cv_precision_mean": round(float(cv_scores["test_precision"].mean()), 4),
            "cv_precision_std": round(float(cv_scores["test_precision"].std()), 4),
            "cv_recall_mean": round(float(cv_scores["test_recall"].mean()), 4),
            "cv_recall_std": round(float(cv_scores["test_recall"].std()), 4),
        }
        results.append(entry)

        print(f"  CV ROC-AUC:  {entry['cv_roc_auc_mean']:.4f} ± {entry['cv_roc_auc_std']:.4f}")
        print(f"  CV PR-AUC:   {entry['cv_pr_auc_mean']:.4f} ± {entry['cv_pr_auc_std']:.4f}")
        print(f"  CV F1:       {entry['cv_f1_mean']:.4f} ± {entry['cv_f1_std']:.4f}")
        print(f"  CV Precision:{entry['cv_precision_mean']:.4f} ± {entry['cv_precision_std']:.4f}")
        print(f"  CV Recall:   {entry['cv_recall_mean']:.4f} ± {entry['cv_recall_std']:.4f}")

    # ── Inference-time LLM enrichment comparison ────────────────────
    # This mirrors production: train with defaults, predict with enrichment.
    # Only the test set (~20%) needs LLM enrichment, keeping API cost low.
    if llm_enrich:
        print(f"\n{'─'*65}")
        print(f"  Variant: Hybrid + LLM enrichment (inference-time)")
        print(f"{'─'*65}")

        # Re-split using the same random state so train/test rows match
        X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
            X_defaults, y, test_size=test_size, random_state=random_state, stratify=y,
        )

        # Train the hybrid+enrichment pipeline on defaults (same as production)
        pipe_llm = build_hybrid(include_enrichment=True)
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(10000)
        pipe_llm.fit(X_train_h, y_train_h)
        sys.setrecursionlimit(old_limit)

        # Evaluate on test set with neutral defaults first (baseline)
        print("  Baseline (defaults on test set):")
        holdout_defaults = evaluate_model(pipe_llm, X_test_h, y_test_h)

        # Now LLM-enrich only the test set
        test_indices = X_test_h.index
        df_test_slice = df.loc[test_indices].copy()
        print(f"\n  Enriching {len(df_test_slice)} test rows via LLM ...")

        from src.llm.enrich import EnrichmentService
        cache_path = _PROJECT_ROOT / "artifacts" / "enrichment_cache_test.json"
        enricher = EnrichmentService()
        df_test_enriched = enricher.enrich_dataframe(df_test_slice, cache_path=cache_path)

        X_test_enriched = df_test_enriched[[c for c in all_cols if c in df_test_enriched.columns]]

        print("\n  With LLM enrichment on test set:")
        holdout_llm = evaluate_model(pipe_llm, X_test_enriched, y_test_h)

        results.append({
            "variant": "hybrid_llm_inference",
            "label": "Hybrid + LLM enrichment (inference)",
            "holdout": holdout_llm,
            "holdout_baseline": holdout_defaults,
            "train_time_s": 0,
            "cv_roc_auc_mean": None,
            "cv_roc_auc_std": None,
            "cv_pr_auc_mean": None,
            "cv_pr_auc_std": None,
            "cv_f1_mean": None,
            "cv_f1_std": None,
            "note": "Same model trained on defaults; LLM enrichment applied at inference only",
        })

    # ── Summary table ───────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  ABLATION RESULTS SUMMARY")
    print(f"{'='*65}")
    header = f"{'Variant':<40} {'ROC-AUC':>10} {'PR-AUC':>10} {'F1':>10}"
    print(f"\n  Holdout ({int((1-test_size)*100)}/{int(test_size*100)} split):")
    print(f"  {header}")
    print(f"  {'─'*70}")
    for r in results:
        h = r["holdout"]
        print(f"  {r['label']:<40} {h['roc_auc']:>10.4f} {h['pr_auc']:>10.4f} {h['declined_class']['f1']:>10.4f}")

    cv_results = [r for r in results if r.get("cv_roc_auc_mean") is not None]
    if cv_results:
        print(f"\n  {cv_folds}-Fold Cross-Validation (mean ± std):")
        header_cv = f"{'Variant':<40} {'ROC-AUC':>14} {'PR-AUC':>14} {'F1':>14}"
        print(f"  {header_cv}")
        print(f"  {'─'*82}")
        for r in cv_results:
            roc = f"{r['cv_roc_auc_mean']:.4f}±{r['cv_roc_auc_std']:.4f}"
            pr = f"{r['cv_pr_auc_mean']:.4f}±{r['cv_pr_auc_std']:.4f}"
            f1 = f"{r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.4f}"
            print(f"  {r['label']:<40} {roc:>14} {pr:>14} {f1:>14}")

    # Show enrichment lift if available
    llm_entry = next((r for r in results if r["variant"] == "hybrid_llm_inference"), None)
    if llm_entry and "holdout_baseline" in llm_entry:
        base = llm_entry["holdout_baseline"]
        enriched = llm_entry["holdout"]
        print(f"\n  LLM Enrichment Lift (inference-time):")
        print(f"  {'Metric':<20} {'Defaults':>10} {'+ LLM':>10} {'Δ':>10}")
        print(f"  {'─'*50}")
        for metric, path in [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]:
            b, e = base[path], enriched[path]
            print(f"  {metric:<20} {b:>10.4f} {e:>10.4f} {e-b:>+10.4f}")
        b_f1 = base["declined_class"]["f1"]
        e_f1 = enriched["declined_class"]["f1"]
        print(f"  {'Declined F1':<20} {b_f1:>10.4f} {e_f1:>10.4f} {e_f1-b_f1:>+10.4f}")

    # ── Persist ─────────────────────────────────────────────────────
    report_dir = _PROJECT_ROOT / "artifacts" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "ablation_results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {report_path}")

    print("\n" + "=" * 65)
    return results


def _clone_pipeline(variant: dict) -> Pipeline:
    """Build a fresh (unfitted) pipeline for cross-validation."""
    name = variant["name"]
    if name == "structured_only":
        return build_structured_only()
    elif name == "text_only":
        return build_text_only()
    elif name == "hybrid":
        return build_hybrid(include_enrichment=False)
    elif name == "hybrid_llm":
        return build_hybrid(include_enrichment=True)
    raise ValueError(f"Unknown variant: {name}")


if __name__ == "__main__":
    run_ablation(llm_enrich="--enrich" in sys.argv)
