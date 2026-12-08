"""
Module 3: feature engineering.

Every history feature uses ONLY transactions that happened before the current one
(cumcount / shift), so there is no data leakage from the future.
"""
import numpy as np
import pandas as pd

TYPE_COLS = ["type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]

FEATURES = [
    "amount", "log_amount", "hour", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "error_balance_orig", "error_balance_dest", "amount_to_balance", "drains_account",
    "orig_zero_before", "dest_zero_before", "dest_is_merchant",
    "orig_txn_count", "dest_txn_count", "dest_unique_senders", "orig_velocity_24h",
    *TYPE_COLS,
]

FEATURE_DESCRIPTIONS = {
    "amount": "Transaction amount",
    "log_amount": "Transaction amount (log scale)",
    "hour": "Hour of day",
    "oldbalanceOrg": "Sender balance before",
    "newbalanceOrig": "Sender balance after",
    "oldbalanceDest": "Receiver balance before",
    "newbalanceDest": "Receiver balance after",
    "error_balance_orig": "Sender balance does not add up",
    "error_balance_dest": "Receiver balance does not add up",
    "amount_to_balance": "Amount compared with sender balance",
    "drains_account": "Transaction empties the sender account",
    "orig_zero_before": "Sender had zero balance",
    "dest_zero_before": "Receiver had zero balance",
    "dest_is_merchant": "Receiver is a merchant",
    "orig_txn_count": "Sender's past transaction count",
    "dest_txn_count": "Receiver's past incoming transactions",
    "dest_unique_senders": "Different accounts that paid this receiver",
    "orig_velocity_24h": "Sender's transactions in last 24 hours",
    **{c: f"Transaction type is {c.split('_', 1)[1]}" for c in TYPE_COLS},
}


def _row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need only the transaction itself."""
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"]
    out["log_amount"] = np.log1p(df["amount"])
    out["hour"] = df["step"] % 24
    for c in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        out[c] = df[c]
    out["error_balance_orig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    out["error_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    out["amount_to_balance"] = df["amount"] / (df["oldbalanceOrg"] + 1)
    out["drains_account"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
                             & (np.abs(df["amount"] - df["oldbalanceOrg"]) < 1)).astype(int)
    out["orig_zero_before"] = (df["oldbalanceOrg"] == 0).astype(int)
    out["dest_zero_before"] = (df["oldbalanceDest"] == 0).astype(int)
    out["dest_is_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype(int)
    for c in TYPE_COLS:
        out[c] = (df["type"] == c.split("_", 1)[1]).astype(int)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature table for a sorted, cleaned dataset (training / batch scoring)."""
    df = df.sort_values("step", kind="stable")
    out = _row_features(df)
    out["orig_txn_count"] = df.groupby("nameOrig").cumcount()
    out["dest_txn_count"] = df.groupby("nameDest").cumcount()
    # unique senders seen by each receiver BEFORE this transaction
    first_pair = ~df.duplicated(["nameDest", "nameOrig"])
    out["dest_unique_senders"] = first_pair.groupby(df["nameDest"]).cumsum() - first_pair.astype(int)
    # sender velocity: past transactions in the previous 24 steps (hours)
    out["orig_velocity_24h"] = _velocity(df)
    return out[FEATURES]


def _velocity(df: pd.DataFrame, window: int = 24) -> pd.Series:
    """Vectorised: encode (account, step) as one sortable key, then binary-search the window."""
    code = df["nameOrig"].astype("category").cat.codes.to_numpy().astype(np.int64)
    step = df["step"].to_numpy().astype(np.int64)
    big = int(step.max()) + window + 1
    key = code * big + step
    order = np.argsort(key, kind="stable")
    sk = key[order]
    pos = np.arange(len(sk))
    left = np.searchsorted(sk, sk - window, side="left")      # same account, within window
    counts = np.empty(len(sk), dtype=np.int64)
    counts[order] = pos - left
    return pd.Series(counts, index=df.index)


def build_account_stats(df: pd.DataFrame) -> dict:
    """Snapshot of account history, used to score ONE new transaction in the API."""
    return {
        "orig_count": df.groupby("nameOrig").size().to_dict(),
        "dest_count": df.groupby("nameDest").size().to_dict(),
        "dest_senders": df.groupby("nameDest")["nameOrig"].nunique().to_dict(),
        "last_step": int(df["step"].max()),
    }


def features_for_one(txn: dict, stats: dict | None = None) -> pd.DataFrame:
    """Feature row for a single incoming transaction (real-time scoring)."""
    stats = stats or {}
    df = pd.DataFrame([txn])
    df["type"] = df["type"].str.upper()
    out = _row_features(df)
    o, d = txn.get("nameOrig", ""), txn.get("nameDest", "")
    out["orig_txn_count"] = stats.get("orig_count", {}).get(o, 0)
    out["dest_txn_count"] = stats.get("dest_count", {}).get(d, 0)
    out["dest_unique_senders"] = stats.get("dest_senders", {}).get(d, 0)
    out["orig_velocity_24h"] = int(txn.get("recent_txn_24h", 0))
    return out[FEATURES]
