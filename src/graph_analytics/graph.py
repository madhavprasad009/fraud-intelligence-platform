"""
Module 6: graph analytics with NetworkX.

Accounts are nodes, money transfers are directed edges (sender -> receiver).
We find:
  * "collector" accounts that receive money from many senders (possible mule accounts)
  * accounts linked to known fraud (1 hop away)
  * connected fraud rings (weakly connected components that contain fraud)
"""
import networkx as nx
import pandas as pd

from src.config import GRAPH_PATH, PROCESSED


def build_graph(df: pd.DataFrame, only_risky_types: bool = True) -> nx.DiGraph:
    if only_risky_types:
        df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    g = nx.DiGraph()
    agg = (df.groupby(["nameOrig", "nameDest"])
             .agg(amount=("amount", "sum"), n=("amount", "size"), fraud=("isFraud", "max"))
             .reset_index())
    for r in agg.itertuples(index=False):
        g.add_edge(r.nameOrig, r.nameDest, amount=float(r.amount), n=int(r.n), fraud=int(r.fraud))
    return g


def account_risk_table(g: nx.DiGraph) -> pd.DataFrame:
    fraud_nodes = {u for u, v, d in g.edges(data=True) if d["fraud"]} | \
                  {v for u, v, d in g.edges(data=True) if d["fraud"]}
    rows = []
    for n in g.nodes:
        preds, succs = set(g.predecessors(n)), set(g.successors(n))
        neigh = preds | succs
        rows.append({
            "account": n,
            "in_degree": len(preds),
            "out_degree": len(succs),
            "amount_in": sum(g[p][n]["amount"] for p in preds),
            "amount_out": sum(g[n][s]["amount"] for s in succs),
            "in_fraud_txn": n in fraud_nodes,
            "fraud_neighbours": len(neigh & fraud_nodes),
        })
    t = pd.DataFrame(rows)
    # simple explainable graph risk score 0-100
    t["graph_risk"] = (
        30 * t["in_fraud_txn"].astype(int)
        + 40 * (t["fraud_neighbours"].clip(upper=5) / 5)
        + 30 * (t["in_degree"].clip(upper=10) / 10)
    ).round(1)
    return t.sort_values("graph_risk", ascending=False)


def fraud_rings(g: nx.DiGraph, min_size: int = 3) -> list[set]:
    """Groups of accounts joined only by fraud-labelled transfers (victims -> mule -> cash-out)."""
    fraud_edges = [(u, v) for u, v, d in g.edges(data=True) if d["fraud"]]
    fg = nx.DiGraph(fraud_edges)
    rings = [c for c in nx.weakly_connected_components(fg) if len(c) >= min_size]
    return sorted(rings, key=len, reverse=True)


def ego_network(g: nx.DiGraph, account: str, radius: int = 2, max_nodes: int = 60) -> nx.DiGraph:
    if account not in g:
        return nx.DiGraph()
    dist = nx.single_source_shortest_path_length(g.to_undirected(as_view=True), account, cutoff=radius)
    nodes = sorted(dist, key=dist.get)[:max_nodes]          # closest accounts first, selected account always kept
    return g.subgraph(nodes).copy()


def main():
    df = pd.read_parquet(PROCESSED, columns=["nameOrig", "nameDest", "type", "amount", "isFraud"])
    g = build_graph(df)
    t = account_risk_table(g)
    t.to_csv(GRAPH_PATH, index=False)
    rings = fraud_rings(g)
    print(f"Graph: {g.number_of_nodes():,} accounts, {g.number_of_edges():,} links")
    print(f"Fraud rings (3+ accounts linked by fraud transfers): {len(rings)}, largest = {len(rings[0]) if rings else 0}")
    print(t.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
