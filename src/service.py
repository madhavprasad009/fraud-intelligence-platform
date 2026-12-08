"""Shared scoring service used by BOTH the FastAPI backend and the Streamlit dashboard."""
import time
import uuid
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import GRAPH_PATH, MODEL_PATH
from src.explainable_ai.explain import explain_one, reasons_in_words
from src.feature_engineering.features import features_for_one


@lru_cache
def bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python run_pipeline.py")
    return joblib.load(MODEL_PATH)


@lru_cache
def graph_table() -> pd.DataFrame:
    if GRAPH_PATH.exists():
        return pd.read_csv(GRAPH_PATH).set_index("account")
    return pd.DataFrame()


def decide(prob: float) -> str:
    b = bundle()
    if prob >= b["block_threshold"]:
        return "BLOCKED"
    if prob >= b["review_threshold"]:
        return "REVIEW"
    return "APPROVED"


def graph_info(account: str) -> dict | None:
    t = graph_table()
    if account in t.index:
        r = t.loc[account]
        return {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in
                ["in_degree", "out_degree", "amount_in", "amount_out", "fraud_neighbours", "graph_risk"]}
    return None


def score(txn: dict, explain: bool = True) -> dict:
    t0 = time.perf_counter()
    b = bundle()
    txn = {**txn, "type": txn["type"].upper()}
    if not txn.get("txn_id"):
        txn["txn_id"] = f"TXN-{uuid.uuid4().hex[:6].upper()}"
    X = features_for_one(txn, b["account_stats"])
    prob = float(b["model"].predict_proba(X)[:, 1][0])
    case = {"transaction": txn, "probability": prob, "decision": decide(prob),
            "graph": graph_info(txn.get("nameDest", ""))}
    if explain:
        case["explanation"] = explain_one(b["model"], X)
        case["reasons"] = reasons_in_words(case["explanation"])
    case["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return case


def risk_level(prob: float) -> str:
    return "High Risk" if prob >= 0.9 else "Medium Risk" if prob >= 0.5 else "Low Risk"
