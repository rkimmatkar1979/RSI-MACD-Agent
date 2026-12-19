"""Buy more in weak-market weeks (rules fixed before running). My 250 only, 2018 - Sep 2026."""
import sys
import numpy as np
import pandas as pd
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
sys.path.insert(0, S)
from long_lib import picks, block_boot, PERIODS

r = pd.read_pickle(S + r"\rank_rows_live2.pkl")
pool = pd.read_pickle(S + r"\pool_trees_eps_wf.pkl")
allmk = r.groupby("date")["breadth200"].first()
weak_all = allmk < 0.40
dates = sorted(pool["date"].unique()); didx = {d: i for i, d in enumerate(sorted(r["date"].unique()))}

def top(kind, n):
    if kind == "Live score":
        return picks(r[r["date"] >= "2018-01-01"], top=n)
    return pool.sort_values(["date", "t"], ascending=[True, False]).groupby("date").head(n)

# V3 walk-forward switch: double in year Y only if weak weeks beat normal weeks per trade in all data before Y-100d (2016-04 on)
def wf_switch(kind):
    g = top(kind, 15) if kind == "Live score" else None
    base = picks(r, top=15) if kind == "Live score" else None
    on = {}
    for yr in range(2018, 2027):
        cut = pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=100)
        if kind == "Live score":
            h = base[base["date"] < cut]
        else:   # trees preds only exist from 2018: use live picks history before 2018, model picks after
            h = pd.concat([picks(r[r["date"] < "2018-01-01"], top=15), pool[pool["date"] < cut].sort_values(["date", "t"], ascending=[True, False]).groupby("date").head(15)])
            h = h[h["date"] < cut]
        pdh = h.groupby("date")["ret8"].mean()
        w = weak_all.reindex(pdh.index).fillna(False)
        on[yr] = bool(w.any() and pdh[w].mean() > pdh[~w].mean())
    return on

def book(trades):
    """trades: date, ret8, days8, size. Returns profit, money invested, peak money tied up, worst 12-month profit."""
    t = trades.copy()
    t["s0"] = t["date"].map(didx) * 5
    t["s1"] = t["s0"] + 1 + t["days8"].fillna(63)
    peak = 0
    ev = sorted([(a, s) for a, s in zip(t["s0"], t["size"])] + [(b, -s) for b, s in zip(t["s1"], t["size"])])
    cur = 0
    for _, s in ev:
        cur += s; peak = max(peak, cur)
    t["pnl"] = t["ret8"] * t["size"]
    yrs = t.groupby(t["date"].dt.to_period("Q"))["pnl"].sum().rolling(4).sum()
    return t["pnl"].sum(), t["size"].sum(), peak, yrs.min()

rows, diffs = [], {}
for kind in ["Live score", "Trees + surprise"]:
    p15, p30 = top(kind, 15), top(kind, 30)
    sw = wf_switch(kind)
    weak = weak_all.reindex(p15["date"]).to_numpy()
    plans = {"Base: 15 x ₹10k every week": p15.assign(size=10000)}
    plans["V1: ₹20k per trade in weak weeks"] = p15.assign(size=np.where(weak, 20000, 10000))
    p30w = p30[p30["date"].map(weak_all).fillna(False).astype(bool)]
    plans["V2: top 30 in weak weeks"] = pd.concat([p15, p30w[~p30w.set_index(["date", "ticker"]).index.isin(p15.set_index(["date", "ticker"]).index)]]).assign(size=10000)
    plans["V3: V1 only if past years agreed"] = p15.assign(size=np.where(weak & p15["date"].dt.year.map(sw).to_numpy(), 20000, 10000))
    for name, t in plans.items():
        pnl, inv, peak, worst = book(t)
        pd_ = t.assign(p=t["ret8"] * t["size"]).groupby("date").agg(p=("p", "sum"), s=("size", "sum"))
        rows.append({"strategy": kind, "plan": name, "trades": len(t), "total profit ₹": round(pnl),
                     "₹ per ₹10k invested": round(pnl / inv * 10000), "peak money tied up ₹": round(peak),
                     "profit / peak money %": round(pnl / peak * 100, 1), "worst 12 months ₹": round(worst),
                     **{pn: round(pd_[(pd_.index >= a) & (pd_.index <= b)]["p"].sum()) for pn, a, b in PERIODS}})
        diffs[(kind, name)] = pd_["p"]
    print(kind, "V3 switch by year:", sw)
pd.set_option("display.width", 260)
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== extra profit vs base, per week (block bootstrap) ===")
for kind in ["Live score", "Trees + surprise"]:
    b = diffs[(kind, "Base: 15 x ₹10k every week")]
    for name in ["V1: ₹20k per trade in weak weeks", "V2: top 30 in weak weeks", "V3: V1 only if past years agreed"]:
        d = (diffs[(kind, name)] - b).reindex(b.index).fillna(0)
        m, lo, hi, z = block_boot(d)
        print(f"{kind} | {name}: +₹{d.sum():,.0f} total, z {z:.2f}, periods:",
              [round(d[(d.index >= a) & (d.index <= b_)].sum()) for _, a, b_ in PERIODS])
# per-trade quality of picks 16-30 in weak weeks
for kind in ["Live score", "Trees + surprise"]:
    p30 = top(kind, 30); p30 = p30.assign(rank=p30.groupby("date").cumcount() + 1, weak=p30["date"].map(weak_all))
    print(kind, "weak weeks ₹/100 trades: picks 1-15", round(p30[(p30.weak) & (p30["rank"] <= 15)]["ret8"].mean() * 1e6),
          "| picks 16-30", round(p30[(p30.weak) & (p30["rank"] > 15)]["ret8"].mean() * 1e6),
          "| weak weeks", int(p30[p30.weak]["date"].nunique()), "of", p30["date"].nunique())
