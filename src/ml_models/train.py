"""
Module 4: train and compare Logistic Regression, Random Forest and XGBoost.

- Time-based split (train on earlier hours, test on later hours) -> no future leakage.
- Imbalance handled with class weights / scale_pos_weight (no blind oversampling).
- Reports Precision, Recall, F1, PR-AUC, ROC-AUC, False Positive Rate and latency.
"""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (PAYSIM_REAL, BLOCK_THRESHOLD, METRICS_PATH, MODEL_PATH, PROCESSED, REVIEW_THRESHOLD, SCORED)
from src.feature_engineering.features import FEATURES, build_account_stats, build_features
from src.preprocessing.clean import clean, load_raw


def evaluate(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "pr_auc": round(average_precision_score(y, prob), 4),
        "roc_auc": round(roc_auc_score(y, prob), 4),
        "false_positive_rate": float(round(fp / max(fp + tn, 1), 6)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def time_split(df, test_frac=0.2):
    cut = df["step"].quantile(1 - test_frac)
    return df["step"] <= cut, df["step"] > cut, float(cut)


def main(nrows=None):
    raw = clean(load_raw(nrows=nrows))
    X = build_features(raw)
    y = raw["isFraud"]
    raw.join(X.add_prefix("f_")).to_parquet(PROCESSED, index=False)

    tr, te, cut = time_split(raw)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    print(f"Train: {tr.sum():,} rows (step <= {cut:.0f}), fraud {ytr.mean():.3%} | "
          f"Test: {te.sum():,} rows, fraud {yte.mean():.3%}")
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9,
                                 colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                                 n_jobs=-1, random_state=42),
    }

    results, probs = {}, {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        probs[name] = p
        results[name] = evaluate(yte, p)
        results[name]["train_seconds"] = round(time.time() - t0, 1)
        print(f"{name:20s} {results[name]}")

    best = models["XGBoost"]
    # single-transaction latency (what the API does)
    one = Xte.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(200):
        best.predict_proba(one)
    latency_ms = (time.perf_counter() - t0) / 200 * 1000

    stats = build_account_stats(raw[tr])
    joblib.dump({"model": best, "features": FEATURES, "account_stats": stats,
                 "block_threshold": BLOCK_THRESHOLD, "review_threshold": REVIEW_THRESHOLD}, MODEL_PATH)

    importance = sorted(zip(FEATURES, best.feature_importances_.round(4).tolist()), key=lambda x: -x[1])
    metrics = {
        "dataset": "PaySim (Kaggle)" if PAYSIM_REAL.exists() else "PaySim-format synthetic sample",
        "n_rows": int(len(raw)), "n_fraud": int(y.sum()), "split_step": cut,
        "test_rows": int(te.sum()), "selected_model": "XGBoost",
        "models": results, "latency_ms": round(latency_ms, 2),
        "thresholds": {"block": BLOCK_THRESHOLD, "review": REVIEW_THRESHOLD},
        "feature_importance": importance[:12],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    scored = raw[te].copy()
    scored["fraud_probability"] = probs["XGBoost"]
    scored["decision"] = np.select([scored.fraud_probability >= BLOCK_THRESHOLD,
                                    scored.fraud_probability >= REVIEW_THRESHOLD],
                                   ["BLOCKED", "REVIEW"], "APPROVED")
    scored.join(X[te].add_prefix("f_")).to_parquet(SCORED, index=False)
    print(f"Saved model -> {MODEL_PATH}\nSaved metrics -> {METRICS_PATH}\nLatency {latency_ms:.2f} ms")
    return metrics


if __name__ == "__main__":
    main()
