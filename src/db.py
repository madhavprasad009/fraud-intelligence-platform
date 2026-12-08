"""Tiny database layer. SQLite by default; PostgreSQL when DATABASE_URL=postgresql://..."""
import json
from sqlalchemy import create_engine, text

from src.config import DATABASE_URL, ROOT

_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL, future=True)
        schema = (ROOT / "database" / "schema.sql").read_text()
        if DATABASE_URL.startswith("postgres"):
            schema = schema.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY")
        with _engine.begin() as c:
            for stmt in [s.strip() for s in schema.split(";")]:
                lines = [l for l in stmt.splitlines() if not l.strip().startswith("--")]
                if "".join(lines).strip():
                    c.execute(text("\n".join(lines)))
    return _engine


def save_prediction(txn_id, txn, prob, decision, reasons):
    with engine().begin() as c:
        c.execute(text("""INSERT INTO predictions (txn_id, txn_type, amount, name_orig, name_dest,
                          fraud_probability, decision, top_reasons)
                          VALUES (:a,:b,:c,:d,:e,:f,:g,:h)"""),
                  dict(a=txn_id, b=txn["type"], c=txn["amount"], d=txn.get("nameOrig"), e=txn.get("nameDest"),
                       f=prob, g=decision, h=json.dumps(reasons)))


def recent_predictions(limit=20):
    with engine().begin() as c:
        rows = c.execute(text("SELECT * FROM predictions ORDER BY id DESC LIMIT :n"), {"n": limit}).mappings().all()
    return [dict(r) for r in rows]
