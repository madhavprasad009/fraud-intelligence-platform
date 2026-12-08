"""Module 1 + 2: load the PaySim data and clean it."""
import pandas as pd
from src.config import PAYSIM_REAL, PAYSIM_SAMPLE

REQUIRED = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud"]


def load_raw(path=None, nrows=None) -> pd.DataFrame:
    """Use the real Kaggle file if present, else the generated sample."""
    if path is None:
        if PAYSIM_REAL.exists():
            path = PAYSIM_REAL
        else:
            if not PAYSIM_SAMPLE.exists():
                from src.data.generate_synthetic import main as gen
                gen()
            path = PAYSIM_SAMPLE
    print(f"Loading {path}")
    return pd.read_csv(path, nrows=nrows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=["step", "type", "amount", "nameOrig", "nameDest"])
    num = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    df[num] = df[num].fillna(0).clip(lower=0)
    df = df[df["amount"] > 0]
    df["type"] = df["type"].str.upper().str.strip()
    df["isFraud"] = df["isFraud"].astype(int)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", [f"TXN-{i:07d}" for i in range(len(df))])
    print(f"Cleaned: {before:,} -> {len(df):,} rows")
    return df
