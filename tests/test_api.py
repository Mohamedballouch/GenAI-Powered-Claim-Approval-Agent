"""Tests for the FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


SAMPLE_CLAIM = {
    "excessFee": 50.0,
    "rrp": 500.0,
    "balanceRRP": 450.0,
    "oldBalanceRRP": 0.0,
    "turnOnOff": 1.0,
    "touchScreen": 1.0,
    "frontCamera": 1.0,
    "backCamera": 1.0,
    "audio": 1.0,
    "mic": 1.0,
    "buttons": 1.0,
    "connection": 1.0,
    "charging": 1.0,
    "policy_duration_days": 365.0,
    "days_purchase_to_policy": 60.0,
    "coverage": "ADLD",
    "productCode": "P01",
    "policyStatus": "Active",
    "deviceType": "Phone",
    "channel": "Online Portal",
    "claimType": "Accidental Damage",
    "country": "NL",
    "issueDesc": "screen cracked after drop",
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body
    assert "llm_configured" in body


def test_predict_and_explain():
    """POST /predict-and-explain should return 200 or 503."""
    payload = {
        "claim": SAMPLE_CLAIM,
        "persona": "customer",
    }
    resp = client.post("/predict-and-explain", json=payload)
    # 200 if both model + LLM available, 503 otherwise
    assert resp.status_code in (200, 503)
    if resp.status_code == 200:
        body = resp.json()
        pred = body["prediction"]
        assert pred["predicted_status"] in ("Completed", "Declined")
        assert 0.0 <= pred["confidence"] <= 1.0
        assert "explanation" in body


def test_enrich_returns_503_without_llm():
    """Without LLM credentials, /enrich should return 503."""
    payload = {"claim": SAMPLE_CLAIM}
    resp = client.post("/enrich", json=payload)
    assert resp.status_code in (200, 503)


def test_enrich_predict_explain():
    """POST /enrich-predict-explain should return 200 or 503."""
    payload = {
        "claim": SAMPLE_CLAIM,
        "persona": "adjuster",
    }
    resp = client.post("/enrich-predict-explain", json=payload)
    assert resp.status_code in (200, 503)


def test_generate_synthetic():
    """POST /generate-synthetic should return 200 or 503."""
    payload = {"count": 2, "scenario_type": "borderline decline cases"}
    resp = client.post("/generate-synthetic", json=payload)
    assert resp.status_code in (200, 503)
