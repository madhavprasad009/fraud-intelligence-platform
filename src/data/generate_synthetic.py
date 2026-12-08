"""
Generate a PaySim-style sample so the project runs before you download Kaggle data.

It uses EXACTLY the same columns as the real PaySim file:
step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

Fraud story (same as PaySim): a fraudster takes over a customer account,
TRANSFERs the money to a "mule" account, then the mule does a CASH_OUT.
Noise is added on purpose so the problem is not trivially easy.

When you have the real file, put it in datasets/ and the pipeline uses it instead.
"""
import numpy as np
import pandas as pd
from src.config import PAYSIM_SAMPLE

TYPES = ["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"]
TYPE_P = [0.34, 0.22, 0.35, 0.08, 0.01]


def generate(n_legit: int = 250_000, n_fraud_events: int = 900, steps: int = 744, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_customers, n_merchants = 40_000, 8_000

    # ---------- legitimate transactions ----------
    hour_w = np.array([1, 1, 1, 1, 1, 2, 4, 7, 9, 10, 10, 10, 10, 10, 10, 9, 9, 9, 8, 7, 5, 3, 2, 1], float)
    days = rng.integers(0, steps // 24, n_legit)
    hours = rng.choice(24, n_legit, p=hour_w / hour_w.sum())
    step = days * 24 + hours + 1

    ttype = rng.choice(TYPES, n_legit, p=TYPE_P)
    orig = np.char.add("C", rng.integers(1e8, 1e8 + n_customers, n_legit).astype(str))
    dest_c = np.char.add("C", rng.integers(1e8, 1e8 + n_customers, n_legit).astype(str))
    dest_m = np.char.add("M", rng.integers(5e8, 5e8 + n_merchants, n_legit).astype(str))
    dest = np.where(ttype == "PAYMENT", dest_m, dest_c)

    old_o = np.round(rng.lognormal(10.5, 1.6, n_legit), 2)
    old_o[rng.random(n_legit) < 0.30] = 0.0                      # many PaySim accounts start at 0
    amt = np.round(rng.lognormal(9.6, 1.3, n_legit), 2)
    amt = np.where(ttype == "PAYMENT", np.round(rng.lognormal(8.5, 1.0, n_legit), 2), amt)

    # 4% of legit transfers/cash-outs empty the whole account (realistic noise)
    drain = np.isin(ttype, ["TRANSFER", "CASH_OUT"]) & (rng.random(n_legit) < 0.04) & (old_o > 0)
    amt = np.where(drain, old_o, amt)

    new_o = np.where(ttype == "CASH_IN", old_o + amt, np.maximum(old_o - amt, 0))
    old_d = np.where(ttype == "PAYMENT", 0.0, np.round(rng.lognormal(11, 1.8, n_legit), 2))
    old_d[(ttype != "PAYMENT") & (rng.random(n_legit) < 0.35)] = 0.0
    new_d = np.where(ttype == "PAYMENT", 0.0,
                     np.where(ttype == "CASH_IN", np.maximum(old_d - amt, 0), old_d + amt))
    # PaySim quirk: some destination balances are not updated
    quirk = rng.random(n_legit) < 0.05
    new_d = np.where(quirk, old_d, new_d)

    legit = pd.DataFrame(dict(step=step, type=ttype, amount=amt, nameOrig=orig, oldbalanceOrg=old_o,
                              newbalanceOrig=new_o, nameDest=dest, oldbalanceDest=old_d,
                              newbalanceDest=np.round(new_d, 2), isFraud=0))

    # ---------- fraud: TRANSFER to mule, then mule CASH_OUT ----------
    mules = np.char.add("C", rng.integers(9e8, 9e8 + 260, n_fraud_events).astype(str))  # mules get reused
    rows = []
    for i in range(n_fraud_events):
        s = int(rng.integers(1, steps - 3))                     # fraud happens at any hour
        victim = f"C{rng.integers(1e8, 1e8 + n_customers)}"
        bal = float(np.round(rng.lognormal(11.5, 1.4), 2))
        full = rng.random() < 0.75                              # most frauds drain the account
        a = bal if full else float(np.round(bal * rng.uniform(0.3, 0.95), 2))
        a = min(a, 10_000_000.0)
        hide = rng.random() < 0.5                               # dest balance not recorded (PaySim quirk)
        od = 0.0 if hide else float(np.round(rng.lognormal(9, 2), 2))
        rows.append([s, "TRANSFER", a, victim, bal, round(bal - a, 2), mules[i], od, od if hide else od + a, 1])
        if rng.random() < 0.9:                                  # mule cashes out soon after
            s2 = s + int(rng.integers(0, 3))
            mule_bal = od + a
            rows.append([s2, "CASH_OUT", a, mules[i], mule_bal, round(mule_bal - a, 2),
                         f"C{rng.integers(1e8, 1e8 + n_customers)}", 0.0, a, 1])
    fraud = pd.DataFrame(rows, columns=legit.columns)

    df = pd.concat([legit, fraud], ignore_index=True)
    # isFlaggedFraud = PaySim's naive rule (transfer > 200k)
    df["isFlaggedFraud"] = ((df["type"] == "TRANSFER") & (df["amount"] > 200_000)).astype(int)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    return df


def main():
    df = generate()
    df.to_csv(PAYSIM_SAMPLE, index=False)
    print(f"Saved {len(df):,} rows ({df.isFraud.sum():,} fraud, {df.isFraud.mean():.3%}) -> {PAYSIM_SAMPLE}")


if __name__ == "__main__":
    main()
