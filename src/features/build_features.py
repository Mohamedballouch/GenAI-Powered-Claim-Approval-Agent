"""Feature pipeline construction for claim prediction."""

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _fill_empty(series):
    """Fill NaN with empty string (pickle-safe alternative to a lambda)."""
    return series.fillna("")


# ── Column definitions ──────────────────────────────────────────────────────

NUMERIC_COLUMNS = [
    "excessFee",
    "rrp",
    "balanceRRP",
    "oldBalanceRRP",
    "turnOnOff",
    "touchScreen",
    "frontCamera",
    "backCamera",
    "audio",
    "mic",
    "buttons",
    "connection",
    "charging",
    "policy_duration_days",
    "days_purchase_to_policy",
]

# LLM-derived enrichment features (numeric scores)
ENRICHMENT_COLUMNS = [
    "narrative_sentiment",
    "narrative_detail_score",
    "fraud_risk_score",
    "claim_consistency_score",
    "urgency_score",
    "evidence_completeness",
]

CATEGORICAL_COLUMNS = [
    "coverage",
    "productCode",
    "policyStatus",
    "deviceType",
    "channel",
    "claimType",
    "country",
]

TEXT_COLUMN = "issueDesc"


# ── Pipeline builders ───────────────────────────────────────────────────────

def build_feature_pipeline() -> ColumnTransformer:
    """Return a ColumnTransformer that handles numeric, categorical, and text features."""

    all_numeric = NUMERIC_COLUMNS + ENRICHMENT_COLUMNS

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    text_pipeline = Pipeline([
        ("fillna", FunctionTransformer(_fill_empty, validate=False)),
        ("tfidf", TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
    ])

    return ColumnTransformer(
        [
            ("num", numeric_pipeline, all_numeric),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
            ("text", text_pipeline, TEXT_COLUMN),
        ],
        remainder="drop",
    )


def get_feature_columns() -> dict:
    """Return the column lists consumed by the pipeline."""
    return {
        "numeric": NUMERIC_COLUMNS,
        "enrichment": ENRICHMENT_COLUMNS,
        "categorical": CATEGORICAL_COLUMNS,
        "text": TEXT_COLUMN,
    }
