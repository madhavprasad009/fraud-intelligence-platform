"""
One command to build everything:
    python run_pipeline.py            # full pipeline
    python run_pipeline.py --fast     # skip the autoencoder

Steps: load + clean -> features -> train 3 models -> SHAP -> graph -> autoencoder
"""
import sys

from src.ml_models import train
from src.graph_analytics import graph
from src.explainable_ai import explain


def main():
    print("\n=== 1-4. Data, features and ML models ===")
    train.main()
    print("\n=== 6. Graph analytics ===")
    graph.main()
    import pandas as _pd
    from src.config import PROCESSED
    e = _pd.read_parquet(PROCESSED, columns=["nameOrig", "nameDest", "type", "amount", "isFraud"])
    e[e.type.isin(["TRANSFER", "CASH_OUT"])].to_parquet(PROCESSED.parent / "edges.parquet", index=False)
    print("\n=== 7. SHAP explanations ===")
    import joblib, pandas as pd
    from src.config import MODEL_PATH, SCORED, REPORT_DIR
    b = joblib.load(MODEL_PATH)
    df = pd.read_parquet(SCORED)
    X = df[[f"f_{c}" for c in b["features"]]]
    X.columns = b["features"]
    print("Saved", explain.global_summary(b["model"], X, REPORT_DIR / "shap_summary.png"))
    if "--fast" not in sys.argv:
        print("\n=== 5. Deep learning autoencoder ===")
        from src.deep_learning import autoencoder
        autoencoder.main()
    print("\nDone. Next:\n  uvicorn backend.main:app --reload\n  streamlit run frontend/dashboard.py")


if __name__ == "__main__":
    main()
