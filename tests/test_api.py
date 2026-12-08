"""Run: pytest -q   (after python run_pipeline.py)"""
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

FRAUD_LIKE = {"step": 3, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1305486145",
              "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "nameDest": "C553264065",
              "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "recent_txn_24h": 2}
NORMAL = {"step": 14, "type": "PAYMENT", "amount": 1200.0, "nameOrig": "C100000123",
          "oldbalanceOrg": 54000.0, "newbalanceOrig": 52800.0, "nameDest": "M500000001",
          "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


def test_health():
    assert client.get("/health").json()["model_loaded"] is True


def test_fraud_like_is_risky():
    r = client.post("/predict", json=FRAUD_LIKE).json()
    assert r["fraud_probability"] > 0.5
    assert r["decision"] in ("BLOCKED", "REVIEW")
    assert len(r["reasons"]) >= 1


def test_normal_payment_is_low_risk():
    r = client.post("/predict", json=NORMAL).json()
    assert r["fraud_probability"] < 0.5
    assert r["decision"] == "APPROVED"


def test_validation_rejects_negative_amount():
    assert client.post("/predict", json={**NORMAL, "amount": -5}).status_code == 422


def test_assistant_and_report():
    a = client.post("/investigate", json={"transaction": FRAUD_LIKE, "question": "Why was this flagged?"}).json()
    assert a["answer"] and a["retrieved_rules"]
    rep = client.post("/report", json=FRAUD_LIKE).json()["markdown"]
    assert "Fraud Investigation Report" in rep


def test_metrics():
    m = client.get("/metrics").json()
    assert "XGBoost" in m["models"]
