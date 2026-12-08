"""
Module 7a: Explainable AI with SHAP.

explain_one()  -> top reasons for ONE prediction (used by API + dashboard)
global_summary() -> saves a SHAP summary plot for the report
"""
import numpy as np
import pandas as pd
import shap

from src.feature_engineering.features import FEATURE_DESCRIPTIONS

_explainers = {}


def _explainer(model):
    key = id(model)
    if key not in _explainers:
        _explainers[key] = shap.TreeExplainer(model)
    return _explainers[key]


def explain_one(model, X_row: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Return the features that pushed this transaction's risk up or down the most."""
    sv = _explainer(model).shap_values(X_row)
    sv = np.asarray(sv).reshape(-1)
    order = np.argsort(-np.abs(sv))[:top_k]
    out = []
    for i in order:
        f = X_row.columns[i]
        out.append({
            "feature": f,
            "description": FEATURE_DESCRIPTIONS.get(f, f),
            "value": float(X_row.iloc[0, i]),
            "shap_value": round(float(sv[i]), 4),
            "direction": "increases risk" if sv[i] > 0 else "decreases risk",
        })
    return out


def reasons_in_words(explanation: list[dict]) -> list[str]:
    """Turn SHAP output into short human-readable reasons."""
    words = []
    for e in explanation:
        if e["shap_value"] <= 0:
            continue
        f, v = e["feature"], e["value"]
        if f == "drains_account" and v == 1:
            words.append("The transaction empties the sender's entire balance.")
        elif f == "error_balance_orig" and abs(v) > 1:
            words.append("Sender balances before and after do not match the amount.")
        elif f == "error_balance_dest" and abs(v) > 1:
            words.append("Receiver balance did not change as expected after receiving money.")
        elif f in ("amount", "log_amount", "amount_to_balance"):
            words.append("Unusually large amount compared with the account's balance.")
        elif f == "type_TRANSFER" and v == 1:
            words.append("Transfer to another customer account (common first step of account-takeover fraud).")
        elif f == "type_CASH_OUT" and v == 1:
            words.append("Cash-out transaction (common last step of fraud).")
        elif f in ("dest_unique_senders", "dest_txn_count"):
            words.append("Receiver account gets money from many different accounts.")
        elif f == "orig_velocity_24h":
            words.append("Multiple transfers by the sender within a short period.")
        elif f == "hour":
            words.append("Transaction happened at an unusual hour.")
        else:
            words.append(f"{e['description']} looks unusual.")
    return list(dict.fromkeys(words)) or ["No strong risk indicators found."]


def global_summary(model, X: pd.DataFrame, out_path, sample: int = 3000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Xs = X.sample(min(sample, len(X)), random_state=0)
    sv = _explainer(model).shap_values(Xs)
    shap.summary_plot(sv, Xs, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    return out_path


if __name__ == "__main__":
    import joblib
    from src.config import MODEL_PATH, SCORED, REPORT_DIR
    bundle = joblib.load(MODEL_PATH)
    df = pd.read_parquet(SCORED)
    X = df[[f"f_{c}" for c in bundle["features"]]]
    X.columns = bundle["features"]
    print(global_summary(bundle["model"], X, REPORT_DIR / "shap_summary.png"))
    top = df.sort_values("fraud_probability", ascending=False).index[0]
    ex = explain_one(bundle["model"], X.loc[[top]])
    for r in reasons_in_words(ex):
        print("-", r)
