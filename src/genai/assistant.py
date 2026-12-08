"""
Module 7b: Fraud Investigation Assistant (RAG + optional LLM).

1. Retrieval: the rulebook (docs/fraud_rules.md) is split into sections and indexed with TF-IDF.
   The investigator's question + case facts pull back the most relevant rules.
2. Generation:
   - If LLM_API_KEY is set, an OpenAI-compatible LLM writes the answer using ONLY the case facts
     and the retrieved rules (grounded answer).
   - Without a key, a template engine builds the answer, so the project always works offline.

The LLM explains the model's output. It never decides fraud by itself.
"""
import re
from datetime import datetime

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DOCS_DIR, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


class RuleRetriever:
    def __init__(self, path=DOCS_DIR / "fraud_rules.md"):
        text = path.read_text(encoding="utf-8")
        parts = re.split(r"\n(?=## )", text)
        self.chunks = [p.strip() for p in parts if p.startswith("## ")]
        self.vec = TfidfVectorizer(stop_words="english")
        self.mat = self.vec.fit_transform(self.chunks)

    def search(self, query: str, k: int = 3) -> list[str]:
        sims = cosine_similarity(self.vec.transform([query]), self.mat).ravel()
        return [self.chunks[i] for i in sims.argsort()[::-1][:k] if sims[i] > 0]


_retriever = None


def retriever():
    global _retriever
    if _retriever is None:
        _retriever = RuleRetriever()
    return _retriever


def case_facts(case: dict) -> str:
    t = case["transaction"]
    lines = [
        f"Transaction {t.get('txn_id', 'NEW')}: {t['type']} of {t['amount']:,.2f} from {t.get('nameOrig')} to {t.get('nameDest')} at hour {int(t.get('step', 0)) % 24}.",
        f"Sender balance {t.get('oldbalanceOrg', 0):,.2f} -> {t.get('newbalanceOrig', 0):,.2f}. "
        f"Receiver balance {t.get('oldbalanceDest', 0):,.2f} -> {t.get('newbalanceDest', 0):,.2f}.",
        f"Model fraud probability: {case['probability']:.1%}. Decision: {case['decision']}.",
        "Top factors (SHAP): " + "; ".join(f"{e['description']} ({e['direction']})" for e in case.get("explanation", [])),
    ]
    if case.get("graph"):
        g = case["graph"]
        lines.append(f"Receiver network: {g.get('in_degree', 0)} senders, linked to {g.get('fraud_neighbours', 0)} fraud-involved accounts, graph risk {g.get('graph_risk', 0)}/100.")
    return "\n".join(lines)


def _llm(system: str, user: str) -> str | None:
    if not LLM_API_KEY:
        return None
    try:
        r = httpx.post(f"{LLM_BASE_URL}/chat/completions", timeout=30,
                       headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                       json={"model": LLM_MODEL, "temperature": 0.2,
                             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:  # fall back to template on any API problem
        print(f"LLM unavailable ({e.__class__.__name__}), using template answer")
        return None


def _template_answer(question: str, case: dict, rules: list[str]) -> str:
    from src.explainable_ai.explain import reasons_in_words
    q = question.lower()
    reasons = reasons_in_words(case.get("explanation", []))
    p, d = case["probability"], case["decision"]
    rule_titles = [r.splitlines()[0].replace("## ", "") for r in rules]
    if "report" in q:
        return investigation_report(case)
    if "summar" in q and case.get("graph"):
        g = case["graph"]
        return (f"The receiver account received money from {g.get('in_degree', 0)} different senders and is "
                f"connected to {g.get('fraud_neighbours', 0)} accounts seen in fraud. Graph risk is "
                f"{g.get('graph_risk', 0)}/100, which matches the mule-account pattern ({', '.join(rule_titles)}).")
    head = (f"This transaction has a {p:.0%} fraud probability and was marked {d}. "
            if "why" in q or "flag" in q else f"Risk score {p:.0%} ({d}). ")
    return head + "Main risk indicators:\n- " + "\n- ".join(reasons)


def ask(question: str, case: dict) -> dict:
    facts = case_facts(case)
    rules = retriever().search(question + " " + facts)
    system = ("You are a fraud investigation assistant for bank analysts. Use ONLY the case facts and rules given. "
              "Explain the model's score in simple English. Never change the model's decision. Be concise.")
    user = f"CASE FACTS:\n{facts}\n\nRULES:\n" + "\n\n".join(rules) + f"\n\nQUESTION: {question}"
    answer = _llm(system, user)
    if not answer:
        answer = _template_answer(question, case, rules)
        source = "template"
    else:
        source = f"llm:{LLM_MODEL}"
    return {"answer": answer, "retrieved_rules": [r.splitlines()[0][3:] for r in rules], "source": source}


def investigation_report(case: dict) -> str:
    from src.explainable_ai.explain import reasons_in_words
    t = case["transaction"]
    reasons = reasons_in_words(case.get("explanation", []))
    action = {"BLOCKED": "Keep the transaction blocked, contact the customer, and freeze the receiver account pending review.",
              "REVIEW": "Analyst should verify with the customer before releasing the funds.",
              "APPROVED": "No action needed. Keep monitoring the accounts."}[case["decision"]]
    g = case.get("graph") or {}
    return f"""# Fraud Investigation Report
Generated: {datetime.now():%Y-%m-%d %H:%M}

## 1. Transaction
- ID: {t.get('txn_id', 'NEW')}
- Type: {t['type']}
- Amount: {t['amount']:,.2f}
- From: {t.get('nameOrig')}  ->  To: {t.get('nameDest')}
- Hour of day: {int(t.get('step', 0)) % 24}

## 2. Model result
- Fraud probability: {case['probability']:.1%}
- Decision: {case['decision']}

## 3. Why (SHAP explanation)
""" + "\n".join(f"- {r}" for r in reasons) + f"""

## 4. Network findings
- Receiver senders: {g.get('in_degree', 'n/a')}
- Linked fraud-involved accounts: {g.get('fraud_neighbours', 'n/a')}
- Graph risk score: {g.get('graph_risk', 'n/a')}/100

## 5. Recommended action
{action}

_Prototype evaluated on PaySim-format public/synthetic data. The ML model makes the score; this report only explains it._
"""
