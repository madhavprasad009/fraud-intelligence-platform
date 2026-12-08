# AI-Powered Financial Fraud Detection & Risk Intelligence Platform

**Live dashboard:** https://fraud-intelligence-platform-gd8zhr6qpwmjfgclxsqjdi.streamlit.app/ (synthetic PaySim-format data)


A prototype platform that scores financial transactions for fraud, explains every decision,
finds suspicious account networks and helps an analyst investigate a case in plain English.

> Prototype evaluated on PaySim-format data (public synthetic mobile-money dataset).
> It is not a deployed banking product.

![Dashboard](docs/screenshots/overview.png)

---

## 1. What it does

For each transaction the system:

1. Receives the transaction (API or dashboard form).
2. Builds features from the account's history (velocity, balance errors, receiver popularity).
3. Predicts fraud probability with **XGBoost**.
4. Explains the score with **SHAP** (top reasons in simple English).
5. Checks the receiver in the **account network** (NetworkX) for mule/collector behaviour.
6. Flags unusual behaviour with a **PyTorch Autoencoder** (no labels needed).
7. Lets an analyst ask questions with the **AI Investigation Assistant** (RAG + optional LLM).
8. Shows everything on a **Streamlit dashboard** and stores decisions in **SQLite / PostgreSQL**.

Decision policy: probability ≥ 0.90 → **BLOCKED**, 0.50–0.90 → **REVIEW**, below 0.50 → **APPROVED**.

---

## 2. Quick start (Windows PowerShell)

```powershell
cd Financial-Fraud-Intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-deep-learning.txt   # autoencoder (optional)

python run_pipeline.py                 # data -> features -> models -> SHAP -> graph -> autoencoder (about 1 min)
uvicorn backend.main:app --reload      # API at http://127.0.0.1:8000/docs
streamlit run frontend/dashboard.py    # dashboard at http://localhost:8501   (in a second terminal)
pytest -q                              # 6 tests
```

### Using the real PaySim dataset
1. Download from Kaggle: <https://www.kaggle.com/datasets/ealaxi/paysim1>
2. Put `PS_20174392719_1491204439457_log.csv` inside `datasets/`.
3. Run `python run_pipeline.py` again. The code uses the real file automatically.

The real file has 6.3 million rows. On a normal laptop start with a part of it by editing
`train.main(nrows=1_000_000)` in `run_pipeline.py`.

Without the Kaggle file, `src/data/generate_synthetic.py` creates a 251,711-row sample with the
**same columns and the same fraud story** (TRANSFER to a mule account, then CASH_OUT), so
everything runs on day one.

---

## 3. Architecture

```
Data (PaySim CSV)
   │  src/preprocessing/clean.py         clean, dedupe, sort by time
   ▼
Feature engineering                      src/feature_engineering/features.py
   │  balance errors, drain flag, velocity (24h), receiver unique senders, type one-hot
   ▼
┌──────────────┬────────────────────┬─────────────────────┐
│ ML models    │ Deep learning      │ Graph analytics     │
│ LR, RF, XGB  │ Autoencoder (AE)   │ NetworkX            │
│ ml_models/   │ deep_learning/     │ graph_analytics/    │
└──────┬───────┴─────────┬──────────┴──────────┬──────────┘
       ▼                 ▼                     ▼
 Explainable AI (SHAP)  explainable_ai/explain.py
       ▼
 AI Investigation Assistant (TF-IDF RAG over docs/fraud_rules.md + optional LLM)  genai/assistant.py
       ▼
 src/service.py  (one scoring function shared by API and dashboard)
       ▼
 FastAPI backend/main.py  ── SQLite/PostgreSQL (src/db.py, database/schema.sql)
 Streamlit frontend/dashboard.py
```

---

## 4. Results (on the included PaySim-format sample)

Time-based split: train on hours 1–594, test on the last 20% of hours (no future data in training).
Test set: 50,085 transactions, 370 frauds (0.74%).

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | False Positive Rate |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.157 | 0.935 | 0.268 | 0.493 | 0.990 | 3.75% |
| Random Forest | 0.526 | 0.843 | 0.648 | 0.735 | 0.996 | 0.57% |
| **XGBoost (selected)** | **0.689** | **0.773** | **0.729** | **0.811** | **0.997** | **0.26%** |

- Single-transaction latency (model only): about **1.8 ms**. Full API call with SHAP: about 30 ms.
- Autoencoder (trained only on normal transactions, never saw labels): ROC-AUC **0.897**, PR-AUC 0.193,
  catches 42% of fraud while flagging 2% of traffic. Useful as a second opinion for new fraud patterns.
- Graph: 40,064 accounts, 108,831 links, **212 fraud rings** of 3+ accounts found.

Why not accuracy? Only 0.74% of transactions are fraud. A model that says "never fraud" gets 99.26%
accuracy and catches nothing. That is why we report precision, recall, F1 and PR-AUC.

Your numbers will change with the real PaySim data. Always report your own measured results.

---

## 5. API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Model loaded? |
| POST | `/predict` | Fraud probability, decision, reasons, SHAP, receiver network |
| POST | `/investigate` | Ask the AI assistant a question about a transaction |
| POST | `/report` | Markdown investigation report |
| GET | `/metrics` | Model evaluation results |
| GET | `/account/{id}` | Graph risk for one account |
| GET | `/recent` | Last saved predictions from the database |

Example:
```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"step\":3,\"type\":\"TRANSFER\",\"amount\":181000,\"oldbalanceOrg\":181000,\"newbalanceOrig\":0,\"nameDest\":\"C553264065\"}'
```
Response (shortened):
```json
{"fraud_probability": 1.0, "risk_level": "High Risk", "decision": "BLOCKED",
 "reasons": ["The transaction empties the sender's entire balance.",
             "Transfer to another customer account (common first step of account-takeover fraud).",
             "Unusually large amount compared with the account's balance."]}
```

---

## 6. Dashboard pages

| Page | What you see |
|---|---|
| Overview | Fraud prevented, blocked, detection rate, response time, under review, timeline, high-risk receivers, fraud by pattern, model health, recent blocks (24H / 72H / 7D) |
| Transactions | Search and filter every scored transaction, inspect one with reasons |
| Fraud Prediction | Enter a transaction, get live risk + SHAP bar chart |
| Network Analysis | Money-flow graph around a risky account |
| AI Investigation | Chat with the assistant about a flagged case |
| Reports | Model comparison, feature importance, SHAP summary, downloadable report |

---

## 7. AI assistant: with or without an LLM

The assistant always works offline (template answers built from SHAP + retrieved rules).
To use a real LLM, copy `.env.example` to `.env`, fill `LLM_API_KEY` (any OpenAI-compatible API,
for example OpenAI, Groq or a local Ollama server) and set the variables before starting.
The LLM only **explains** the model's score; it never changes the decision.

---

## 8. Docker

```bash
docker compose up --build      # API :8000, dashboard :8501, PostgreSQL :5432
```

---

## 9. Team split

| Member | Role | Owns |
|---|---|---|
| 1 | Data Science Engineer | `preprocessing/`, `feature_engineering/`, `ml_models/`, notebooks |
| 2 | AI Engineer | `deep_learning/`, `graph_analytics/`, `explainable_ai/`, `genai/`, `docs/fraud_rules.md` |
| 3 | Full-Stack / MLOps | `backend/`, `frontend/`, `src/db.py`, `database/`, Docker, tests |

---

## 10. Phase 2 ideas (not built yet)

- Kafka producer/consumer to stream transactions into `/predict`.
- MLflow tracking for model experiments.
- IEEE-CIS dataset as a separate generalisation experiment.
- Threshold tuning by cost (cost of a missed fraud vs cost of a false alarm).

## 11. Project structure

```
Financial-Fraud-Intelligence/
├── run_pipeline.py            one command to build everything
├── src/
│   ├── config.py  service.py  db.py
│   ├── data/generate_synthetic.py
│   ├── preprocessing/clean.py
│   ├── feature_engineering/features.py
│   ├── ml_models/train.py
│   ├── deep_learning/autoencoder.py
│   ├── graph_analytics/graph.py
│   ├── explainable_ai/explain.py
│   └── genai/assistant.py
├── backend/main.py            FastAPI
├── frontend/dashboard.py      Streamlit (+ style.css)
├── database/schema.sql
├── docs/fraud_rules.md        knowledge base for RAG
├── notebooks/                 EDA + model training walkthrough
├── tests/test_api.py
├── Dockerfile  docker-compose.yml  requirements.txt
```
