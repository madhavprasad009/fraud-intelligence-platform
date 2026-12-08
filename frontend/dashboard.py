"""
Streamlit dashboard: professional fraud-monitoring console.

Run:  streamlit run frontend/dashboard.py
Every number on screen is computed from the trained model's scores on the held-out test period.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import service  # noqa: E402
from src.config import METRICS_PATH, REPORT_DIR, SCORED, GRAPH_PATH  # noqa: E402

st.set_page_config(page_title="Fraud Intelligence", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)

RED, ORANGE, GREEN, CYAN, PURPLE, MUTED = "#f43f5e", "#f59e0b", "#22c55e", "#22d3ee", "#a78bfa", "#7c8496"
CUR = "₹"


# ---------------------------------------------------------------- data
@st.cache_data
def load_scored():
    if not SCORED.exists():
        return None
    return pd.read_parquet(SCORED)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


@st.cache_data
def load_graph():
    return pd.read_csv(GRAPH_PATH) if GRAPH_PATH.exists() else None


def money(x):
    x = float(x)
    if x >= 1e7:
        return f"{CUR}{x / 1e7:.2f}Cr"
    if x >= 1e5:
        return f"{CUR}{x / 1e5:.2f}L"
    if x >= 1e3:
        return f"{CUR}{x / 1e3:.1f}K"
    return f"{CUR}{x:,.0f}"


def plot_layout(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11, family="Inter"),
                      showlegend=False, hovermode="x unified")
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#1f2430")
    fig.update_yaxes(gridcolor="#1a1f2b", zeroline=False)
    return fig


def topbar(title, sub, right=""):
    st.markdown(f"""<div class="topbar"><div><h1>{title}</h1><p>{sub}</p></div><div>{right}</div></div>""",
                unsafe_allow_html=True)


def kpi(label, value, icon, color, delta=None, good=False, hot=False):
    d = ""
    if delta is not None:
        arrow = "↑" if delta >= 0 else "↓"
        d = f'<div class="delta"><b class="{"good" if good else ""}">{arrow} {abs(delta):.0f}%</b>vs previous period</div>'
    st.markdown(f"""<div class="kpi {'hot' if hot else ''}">
        <div class="label">{label}</div><div class="value" style="color:{color if hot or color in (GREEN,) else '#e8eaf0'}">{value}</div>{d}
        <div class="icon" style="background:{color}22;color:{color}">{icon}</div></div>""", unsafe_allow_html=True)


def no_data():
    st.error("No trained model found. Run `python run_pipeline.py` first, then refresh this page.")
    st.stop()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("""<div class="logo"><div class="logo-badge">🛡️</div>
        <div class="logo-text">FraudShield AI<span>Risk Intelligence</span></div></div>""", unsafe_allow_html=True)
    page = st.radio("nav", ["📊  Overview", "🔎  Transactions", "⚡  Fraud Prediction", "🕸️  Network Analysis",
                            "🤖  AI Investigation", "📄  Reports"], label_visibility="collapsed")
    m = load_metrics()
    if m:
        st.markdown(f"<div style='margin-top:30px;font-size:11px;color:{MUTED}'>Model: XGBoost<br>"
                    f"Trained on {m['n_rows']:,} transactions<br>{m['dataset']}</div>", unsafe_allow_html=True)

df = load_scored()
metrics = load_metrics()
if df is None or metrics is None:
    no_data()

last = int(df["step"].max())

# ================================================================ OVERVIEW
if page.endswith("Overview"):
    c1, c2 = st.columns([5, 1.3])
    with c1:
        topbar("Fraud Analytics", "Real-time detection metrics &amp; model performance (held-out test period)")
    with c2:
        st.markdown('<div style="height:6px"></div><span class="pill">System Active</span>', unsafe_allow_html=True)
        window = st.segmented_control("Window", ["24H", "72H", "7D"], default="24H", label_visibility="collapsed")
    hours = {"24H": 24, "72H": 72, "7D": 168}[window or "24H"]

    cur = df[df["step"] > last - hours]
    prev = df[(df["step"] > last - 2 * hours) & (df["step"] <= last - hours)]

    def pct(a, b):
        return None if b == 0 else (a - b) / b * 100

    prevented = cur.loc[(cur.decision == "BLOCKED") & (cur.isFraud == 1), "amount"].sum()
    prevented_p = prev.loc[(prev.decision == "BLOCKED") & (prev.isFraud == 1), "amount"].sum()
    blocked, blocked_p = (cur.decision == "BLOCKED").sum(), (prev.decision == "BLOCKED").sum()
    fraud_cur = cur[cur.isFraud == 1]
    det_rate = (fraud_cur.decision != "APPROVED").mean() * 100 if len(fraud_cur) else 0
    review = (cur.decision == "REVIEW").sum()

    k = st.columns(5)
    with k[0]:
        kpi("Fraud Prevented", money(prevented), "🛡", RED, pct(prevented, prevented_p), good=True, hot=True)
    with k[1]:
        kpi("Blocked", f"{blocked:,}", "✋", ORANGE, pct(blocked, blocked_p))
    with k[2]:
        kpi("Detection Rate", f"{det_rate:.1f}%", "✓", GREEN)
    with k[3]:
        kpi("Avg Response", f"{metrics['latency_ms']:.1f}ms", "⚡", CYAN)
    with k[4]:
        kpi("Under Review", f"{review:,}", "◷", PURPLE)

    st.write("")
    a, b = st.columns([2.05, 1])
    with a:
        with st.container(border=True):
            st.markdown(f"""<div class="panel-title">Detection Timeline
                <span style="font-size:11.5px;font-weight:500;color:{MUTED}">
                <span style="color:{RED}">●</span> Blocked &nbsp; <span style="color:{ORANGE}">●</span> Flagged for review</span></div>
                <div class="panel-sub">Blocked vs flagged transactions (rolling 6-hour count)</div>""", unsafe_allow_html=True)
            # hourly counts, shown as a 6-hour rolling total so the trend is readable
            span = df[df["step"] > last - hours - 6]
            g = span.groupby("step").agg(blocked=("decision", lambda s: (s == "BLOCKED").sum()),
                                         flagged=("decision", lambda s: (s == "REVIEW").sum()))
            g = g.reindex(range(last - hours - 5, last + 1), fill_value=0).rolling(6).sum().iloc[6:]
            x = [f"-{last - st_}h" if last - st_ else "Now" for st_ in g.index]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=g.blocked, name="Blocked", mode="lines", line=dict(color=RED, width=2.5, shape="spline"),
                                     fill="tozeroy", fillcolor="rgba(244,63,94,0.12)"))
            fig.add_trace(go.Scatter(x=x, y=g.flagged, name="Flagged", mode="lines", line=dict(color=ORANGE, width=2.5, shape="spline"),
                                     fill="tozeroy", fillcolor="rgba(245,158,11,0.08)"))
            fig = plot_layout(fig, 285)
            fig.update_xaxes(nticks=8)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with b:
        with st.container(border=True):
            st.markdown('<div class="panel-title">High-Risk Receivers <span class="link">Network →</span></div>',
                        unsafe_allow_html=True)
            risky = (cur[cur.decision != "APPROVED"].groupby("nameDest")
                     .agg(n=("amount", "size"), p=("fraud_probability", "mean"), amt=("amount", "sum"))
                     .sort_values(["n", "p"], ascending=False).head(4))
            if risky.empty:
                st.caption("No flagged receivers in this window.")
            for acc, r in risky.iterrows():
                col = RED if r.p >= 0.9 else ORANGE
                st.markdown(f"""<div class="orow {'hot' if r.p >= .9 else ''}"><div><div class="n">🏦 {acc}</div>
                    <div class="s">{int(r.n)} flagged transfers · {money(r.amt)}</div></div>
                    <div class="p" style="color:{col}">{r.p:.0%}</div></div>""", unsafe_allow_html=True)

    st.write("")
    p1, p2, p3 = st.columns([1.45, 1.05, 0.95])
    with p1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Fraud by Pattern</div>', unsafe_allow_html=True)
            caught = cur[(cur.decision != "APPROVED") & (cur.isFraud == 1)]
            drains = caught.get("f_drains_account", pd.Series(0, index=caught.index)) == 1
            pats = [("Account Takeover (full drain)", "👤", RED, caught[(caught.type == "TRANSFER") & drains].amount.sum()),
                    ("Mule Cash-Out", "💸", ORANGE, caught[caught.type == "CASH_OUT"].amount.sum()),
                    ("Partial Transfer", "🔀", PURPLE, caught[(caught.type == "TRANSFER") & ~drains].amount.sum())]
            top = max([p[3] for p in pats] + [1])
            for name, ico, col, val in pats:
                st.markdown(f"""<div class="pat"><div class="pat-head"><span><span class="ico" style="background:{col}22">{ico}</span>{name}</span>
                    <b>{money(val)}</b></div><div class="bar"><div style="width:{val / top * 100:.0f}%;background:{col}"></div></div></div>""",
                            unsafe_allow_html=True)
    with p2:
        with st.container(border=True):
            x = metrics["models"]["XGBoost"]
            st.markdown(f"""<div class="panel-title">ML Model Health <span class="badge">XGBoost · Live</span></div>
                <div class="mgrid">
                <div class="mcell"><div class="v" style="color:{GREEN}">{x['precision'] * 100:.1f}%</div><div class="l">Precision</div></div>
                <div class="mcell"><div class="v" style="color:{CYAN}">{x['recall'] * 100:.1f}%</div><div class="l">Recall</div></div>
                <div class="mcell"><div class="v" style="color:{PURPLE}">{x['f1'] * 100:.1f}%</div><div class="l">F1 Score</div></div>
                <div class="mcell"><div class="v" style="color:{ORANGE}">{x['pr_auc']:.3f}</div><div class="l">PR-AUC</div></div>
                </div>""", unsafe_allow_html=True)
    with p3:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Recent Blocks</div>', unsafe_allow_html=True)
            rb = cur[cur.decision == "BLOCKED"].sort_values("step", ascending=False).head(4)
            for r in rb.itertuples():
                st.markdown(f'<div class="rrow"><span class="id">{r.txn_id}</span><span class="amt">{money(r.amount)}</span></div>',
                            unsafe_allow_html=True)

# ================================================================ TRANSACTIONS
elif page.endswith("Transactions"):
    topbar("Transaction Analysis", "Search and inspect scored transactions")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    q = f1.text_input("Search transaction or account ID", placeholder="TXN-0251000 or C900000133")
    dec = f2.multiselect("Decision", ["BLOCKED", "REVIEW", "APPROVED"], default=["BLOCKED", "REVIEW"])
    typ = f3.multiselect("Type", sorted(df.type.unique()))
    minp = f4.slider("Min risk", 0.0, 1.0, 0.0, 0.05)
    v = df[df.decision.isin(dec) & (df.fraud_probability >= minp)] if dec else df[df.fraud_probability >= minp]
    if typ:
        v = v[v.type.isin(typ)]
    if q:
        v = v[v.txn_id.str.contains(q, case=False) | v.nameOrig.str.contains(q, case=False) | v.nameDest.str.contains(q, case=False)]
    st.caption(f"{len(v):,} transactions")
    show = v.sort_values("fraud_probability", ascending=False)[
        ["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "fraud_probability", "decision", "isFraud"]].head(500)
    st.dataframe(show, width="stretch", hide_index=True, height=420,
                 column_config={"fraud_probability": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f"),
                                "amount": st.column_config.NumberColumn("Amount", format="₹%.0f"),
                                "isFraud": st.column_config.CheckboxColumn("Actual fraud")})
    if len(show):
        pick = st.selectbox("Inspect a transaction", show.txn_id.head(50))
        row = df[df.txn_id == pick].iloc[0]
        case = service.score({k: row[k] for k in ["txn_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg",
                                                   "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]})
        cl, cr = st.columns([1, 1.4])
        lvl = "high" if case["probability"] >= .9 else "med" if case["probability"] >= .5 else "low"
        cl.markdown(f"""<div class="result {lvl}"><div style="color:{MUTED};font-size:12px">{pick}</div>
            <div class="big">{case['probability']:.0%}</div><div><b>{service.risk_level(case['probability'])}</b> · {case['decision']}</div></div>""",
                    unsafe_allow_html=True)
        with cr:
            for r in case["reasons"]:
                st.markdown(f'<div class="reason">{r}</div>', unsafe_allow_html=True)

# ================================================================ PREDICTION
elif page.endswith("Prediction"):
    topbar("Fraud Prediction", "Enter a transaction and get a live risk score with SHAP explanation")
    with st.form("pred"):
        a, b, c = st.columns(3)
        ttype = a.selectbox("Transaction type", ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"])
        amount = b.number_input("Amount (₹)", min_value=1.0, value=50000.0, step=1000.0)
        hour = c.slider("Hour of day", 0, 23, 2)
        a, b, c = st.columns(3)
        old_o = a.number_input("Sender balance before", min_value=0.0, value=50000.0, step=1000.0)
        new_o = b.number_input("Sender balance after", min_value=0.0, value=0.0, step=1000.0)
        vel = c.number_input("Sender transactions in last 24h", min_value=0, value=3)
        a, b, c = st.columns(3)
        old_d = a.number_input("Receiver balance before", min_value=0.0, value=0.0, step=1000.0)
        new_d = b.number_input("Receiver balance after", min_value=0.0, value=0.0, step=1000.0)
        dest = c.text_input("Receiver account", "C900000133")
        go_btn = st.form_submit_button("Analyse transaction", width="stretch")
    if go_btn:
        txn = dict(step=hour, type=ttype, amount=amount, nameOrig="C100000999", oldbalanceOrg=old_o, newbalanceOrig=new_o,
                   nameDest=dest, oldbalanceDest=old_d, newbalanceDest=new_d, recent_txn_24h=vel)
        case = service.score(txn)
        st.session_state["last_case"] = case
        p = case["probability"]
        lvl, col = ("high", RED) if p >= .9 else ("med", ORANGE) if p >= .5 else ("low", GREEN)
        l, r = st.columns([1, 1.5])
        with l:
            st.markdown(f"""<div class="result {lvl}"><div style="color:{MUTED};font-size:12px">Transaction ID: {case['transaction']['txn_id']}</div>
                <div class="big" style="color:{col}">{p:.0%}</div><div style="font-size:16px;font-weight:700">{service.risk_level(p)}</div>
                <div style="color:{MUTED};font-size:12px;margin-top:6px">Decision: <b style="color:{col}">{case['decision']}</b> · {case['latency_ms']} ms</div></div>""",
                        unsafe_allow_html=True)
            if case["graph"]:
                gi = case["graph"]
                st.markdown(f"""<div class="orow hot"><div><div class="n">Receiver network</div>
                    <div class="s">{gi['in_degree']} senders · {gi['fraud_neighbours']} fraud-linked accounts</div></div>
                    <div class="p" style="color:{RED}">{gi['graph_risk']:.0f}/100</div></div>""", unsafe_allow_html=True)
        with r:
            st.markdown("**Reasons identified**")
            for x in case["reasons"]:
                st.markdown(f'<div class="reason">{x}</div>', unsafe_allow_html=True)
            ex = pd.DataFrame(case["explanation"])
            fig = go.Figure(go.Bar(x=ex.shap_value[::-1], y=ex.description[::-1], orientation="h",
                                   marker_color=[RED if v > 0 else GREEN for v in ex.shap_value[::-1]]))
            st.plotly_chart(plot_layout(fig, 230), width="stretch", config={"displayModeBar": False})
            st.caption("SHAP: red bars push risk up, green bars push it down.")

# ================================================================ NETWORK
elif page.endswith("Network Analysis"):
    import networkx as nx
    from src.graph_analytics.graph import build_graph, ego_network
    topbar("Network Analysis", "Sender → receiver money-flow graph (TRANSFER and CASH_OUT)")
    gt = load_graph()
    if gt is None:
        st.warning("Run `python -m src.graph_analytics.graph` first.")
        st.stop()
    l, r = st.columns([1, 2])
    with l:
        st.markdown("**Highest graph-risk accounts**")
        st.dataframe(gt.head(15)[["account", "in_degree", "fraud_neighbours", "graph_risk"]], hide_index=True,
                     width="stretch", height=430)
    with r:
        acc = st.selectbox("Account to visualise", gt.head(30).account)
        edges = ROOT / "datasets" / "edges.parquet"
        proc = pd.read_parquet(edges if edges.exists() else ROOT / "datasets" / "processed.parquet",
                               columns=["nameOrig", "nameDest", "type", "amount", "isFraud"])
        g = ego_network(build_graph(proc), acc, radius=2, max_nodes=45)
        pos = nx.spring_layout(g, seed=3, k=0.6)
        ex, ey, ecol = [], [], []
        fig = go.Figure()
        for u, v, d in g.edges(data=True):
            fig.add_trace(go.Scatter(x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]], mode="lines",
                                     line=dict(color=RED if d["fraud"] else "#3a4152", width=1.6 if d["fraud"] else 0.8),
                                     hoverinfo="none"))
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in g], y=[pos[n][1] for n in g], mode="markers",
                                 text=[n for n in g], hoverinfo="text",
                                 marker=dict(size=[22 if n == acc else 9 + 2 * g.in_degree(n) for n in g],
                                             color=[RED if n == acc else ORANGE if g.in_degree(n) > 2 else CYAN for n in g],
                                             line=dict(color="#0b0d12", width=1.5))))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(plot_layout(fig, 470), width="stretch", config={"displayModeBar": False})
        st.caption("Red node: selected account · orange: receives from 3+ accounts · red lines: fraud-labelled transfers")

# ================================================================ AI INVESTIGATION
elif page.endswith("AI Investigation"):
    from src.genai.assistant import ask
    topbar("AI Investigation Assistant", "Ask questions about a flagged transaction (RAG over the fraud rulebook)")
    flagged = df[df.decision != "APPROVED"].sort_values("fraud_probability", ascending=False)
    pick = st.selectbox("Flagged transaction", flagged.txn_id.head(100))
    row = flagged[flagged.txn_id == pick].iloc[0]
    case = service.score({k: row[k] for k in ["txn_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg",
                                               "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]})
    st.caption(f"{row.type} · {money(row.amount)} · {row.nameOrig} → {row.nameDest} · risk {case['probability']:.0%} · {case['decision']}")
    chips = st.columns(4)
    preset = None
    for c, qq in zip(chips, ["Why was this transaction flagged?", "What are the main risk indicators?",
                             "Summarize the suspicious account's activity.", "Generate an investigation report."]):
        if c.button(qq, width="stretch"):
            preset = qq
    hist = st.session_state.setdefault("chat", [])
    user_q = st.chat_input("Ask about this case…") or preset
    if user_q:
        res = ask(user_q, case)
        hist.append(("user", user_q))
        hist.append(("assistant", res["answer"] + f"\n\n*Sources: {', '.join(res['retrieved_rules'])} · {res['source']}*"))
    for role, msg in hist[-10:]:
        with st.chat_message(role):
            st.markdown(msg)

# ================================================================ REPORTS
elif page.endswith("Reports"):
    from src.genai.assistant import investigation_report
    topbar("Reports", "Model evaluation and downloadable investigation reports")
    rows = [{"Model": k, "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1"], "PR-AUC": v["pr_auc"],
             "ROC-AUC": v["roc_auc"], "False Positive Rate": v["false_positive_rate"]} for k, v in metrics["models"].items()]
    st.markdown("**Model comparison (time-based test split, threshold 0.5)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        fi = pd.DataFrame(metrics["feature_importance"], columns=["feature", "importance"])
        fig = go.Figure(go.Bar(x=fi.importance[::-1], y=fi.feature[::-1], orientation="h", marker_color=RED))
        st.markdown("**XGBoost feature importance**")
        st.plotly_chart(plot_layout(fig, 360), width="stretch", config={"displayModeBar": False})
    with b:
        if (REPORT_DIR / "shap_summary.png").exists():
            st.markdown("**SHAP summary**")
            st.image(str(REPORT_DIR / "shap_summary.png"))
    st.markdown("**Investigation report**")
    flagged = df[df.decision != "APPROVED"].sort_values("fraud_probability", ascending=False)
    pick = st.selectbox("Transaction", flagged.txn_id.head(100))
    row = flagged[flagged.txn_id == pick].iloc[0]
    case = service.score({k: row[k] for k in ["txn_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg",
                                               "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]})
    rep = investigation_report(case)
    st.download_button("Download report (.md)", rep, file_name=f"{pick}_report.md")
    with st.expander("Preview"):
        st.markdown(rep)
