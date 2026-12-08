"""Central paths and settings for the whole project."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"

# Put the real Kaggle file here: datasets/PS_20174392719_1491204439457_log.csv
PAYSIM_REAL = DATA_DIR / "PS_20174392719_1491204439457_log.csv"
PAYSIM_SAMPLE = DATA_DIR / "paysim_sample.csv"       # generated if the real one is missing
PROCESSED = DATA_DIR / "processed.parquet"
SCORED = DATA_DIR / "scored_test.parquet"

MODEL_PATH = MODEL_DIR / "xgb_fraud.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
GRAPH_PATH = REPORT_DIR / "graph_risk.csv"

# Database: SQLite by default, PostgreSQL if DATABASE_URL is set
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'database' / 'fraud.db'}")

# Decision thresholds on fraud probability
BLOCK_THRESHOLD = float(os.getenv("BLOCK_THRESHOLD", 0.90))   # auto-block
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", 0.50))  # send to analyst

# Optional LLM for the investigation assistant (any OpenAI-compatible API)
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    d.mkdir(exist_ok=True)
