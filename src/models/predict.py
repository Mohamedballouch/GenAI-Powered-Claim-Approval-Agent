"""Model inference for claim approval prediction."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class ClaimPredictor:
    """Loads a trained pipeline and predicts claim outcomes."""

    def __init__(
        self,
        model_path: str | Path,
        feature_info_path: str | Path | None = None,
    ):
        self.model = joblib.load(model_path)
        self.feature_info: dict | None = None
        if feature_info_path and Path(feature_info_path).exists():
            with open(feature_info_path) as f:
                self.feature_info = json.load(f)

    def predict(self, claim: dict[str, Any]) -> dict[str, Any]:
        """Return prediction + probability + top factors for one claim."""
        df = pd.DataFrame([claim])

        proba = self.model.predict_proba(df)[0]
        declined_prob = float(proba[1])
        completed_prob = float(proba[0])
        predicted_label = "Declined" if declined_prob >= 0.5 else "Completed"

        result: dict[str, Any] = {
            "predicted_status": predicted_label,
            "confidence": round(max(declined_prob, completed_prob), 4),
            "decline_probability": round(declined_prob, 4),
            "complete_probability": round(completed_prob, 4),
        }

        top_factors = self._extract_top_factors(df)
        if top_factors:
            result["top_factors"] = top_factors

        return result

    def predict_batch(self, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Predict outcomes for a list of claims."""
        return [self.predict(c) for c in claims]

    # ── Internal helpers ────────────────────────────────────────────────

    def _extract_top_factors(
        self, df: pd.DataFrame, top_n: int = 8
    ) -> list[dict[str, Any]]:
        """Compute feature-level contributions for explainability."""
        try:
            classifier = self.model.named_steps["classifier"]
            feature_pipeline = self.model.named_steps["features"]

            if not hasattr(classifier, "coef_"):
                return []

            transformed = feature_pipeline.transform(df)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()

            coefs = classifier.coef_[0]
            contributions = transformed[0] * coefs

            feature_names = feature_pipeline.get_feature_names_out()
            top_indices = np.argsort(np.abs(contributions))[-top_n:][::-1]

            factors = []
            for idx in top_indices:
                contribution = float(contributions[idx])
                if abs(contribution) < 1e-6:
                    continue
                name = str(feature_names[idx])
                # Strip sklearn prefixes for readability
                for prefix in ("num__", "cat__", "text__tfidf__"):
                    name = name.replace(prefix, "")
                factors.append(
                    {
                        "feature": name,
                        "contribution": round(contribution, 4),
                        "direction": (
                            "toward_decline" if contribution > 0 else "toward_approval"
                        ),
                    }
                )
            return factors
        except Exception:
            return []
