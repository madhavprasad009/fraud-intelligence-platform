"""
Module 8: FastAPI backend.

Run:  uvicorn backend.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import json
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import service
from src.config import METRICS_PATH
from src.genai.assistant import ask, investigation_report

app = FastAPI(title="Financial Fraud Intelligence API", version="1.0.0",
              description="Fraud probability, SHAP explanations, graph risk and AI investigation summaries.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Transaction(BaseModel):
    txn_id: str | None = None
    step: int = Field(1, ge=0, description="Hour since start of data (hour of day = step % 24)")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(..., gt=0)
    nameOrig: str = "C000000001"
    oldbalanceOrg: float = 0
    newbalanceOrig: float = 0
    nameDest: str = "C000000002"
    oldbalanceDest: float = 0
    newbalanceDest: float = 0
    recent_txn_24h: int = Field(0, ge=0, description="Sender's transactions in the last 24 hours")

    model_config = {"json_schema_extra": {"example": {
        "step": 3, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1305486145",
        "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "nameDest": "C553264065",
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "recent_txn_24h": 2}}}


class Question(BaseModel):
    transaction: Transaction
    question: str = "Why was this transaction flagged?"


def _save(case):
    try:
        from src.db import save_prediction
        t = case["transaction"]
        save_prediction(t["txn_id"], t, case["probability"], case["decision"], case.get("reasons", []))
    except Exception as e:  # database is optional for the demo
        print("DB save skipped:", e)


@app.get("/health")
def health():
    try:
        service.bundle()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}


@app.post("/predict")
def predict(txn: Transaction):
    try:
        case = service.score(txn.model_dump(), explain=True)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    _save(case)
    return {
        "transaction_id": case["transaction"]["txn_id"],
        "fraud_probability": round(case["probability"], 4),
        "risk_level": service.risk_level(case["probability"]),
        "decision": case["decision"],
        "reasons": case["reasons"],
        "shap_top_features": case["explanation"],
        "receiver_network": case["graph"],
        "latency_ms": case["latency_ms"],
    }


@app.post("/investigate")
def investigate(q: Question):
    case = service.score(q.transaction.model_dump())
    return ask(q.question, case)


@app.post("/report")
def report(txn: Transaction):
    case = service.score(txn.model_dump())
    return {"markdown": investigation_report(case)}


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(404, "Run the training pipeline first")
    return json.loads(METRICS_PATH.read_text())


@app.get("/account/{account_id}")
def account(account_id: str):
    info = service.graph_info(account_id)
    if info is None:
        raise HTTPException(404, "Account not in transfer network")
    return {"account": account_id, **info}


@app.get("/recent")
def recent(limit: int = 20):
    from src.db import recent_predictions
    return recent_predictions(limit)
