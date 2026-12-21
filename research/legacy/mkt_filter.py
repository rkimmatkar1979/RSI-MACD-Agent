"""#1 market filter (rules fixed before running). Skipped week = no buys (0 return). On my 250 only, 2018 - Sep 2026."""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
sys.path.insert(0, S); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
from long_lib import picks, per_date, block_boot, PERIODS
from ml.dip_rank import TREES_FEATS, MARKET

r = pd.read_pickle(S + r"\rank_rows_live2.pkl")
pool = r[r["off90"] >= 0.05].copy()
y = (pool["ret8"] - pool.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)
X = pool.groupby("date")[TREES_FEATS].rank(pct=True).fillna(0.5) - 0.5
for c in MARKET:
    X[c] = pool[c].fillna(pool[c].median())
pool["t"] = np.nan
for yr in range(2018, 2027):
    st = pd.Timestamp(f"{yr}-01-01")
    tr = pool["date"] < st - pd.Timedelta(days=100)
    te = (pool["date"] >= st) & (pool["date"] < pd.Timestamp(f"{yr + 1}-01-01"))
    m = XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=50, reg_lambda=5, n_jobs=8, random_state=7)
    pool.loc[te, "t"] = m.fit(X.loc[tr, TREES_FEATS + MARKET], y[tr]).predict(X.loc[te, TREES_FEATS + MARKET])
pool = pool[pool["date"] >= "2018-01-01"]
pool.to_pickle(S + r"\pool_trees_eps_wf.pkl")
mk = r.groupby("date")[["breadth200", "mkt20"]].first()
mk = mk[mk.index >= "2018-01-01"]
rules = {"F1 breadth < 40%": mk["breadth200"] < 0.40, "F2 market down 20d": mk["mkt20"] < 0,
         "F3 market down >5% 20d": mk["mkt20"] < -0.05}
strats = {"Live score": picks(r[r["date"] >= "2018-01-01"]),
          "Trees + surprise": pool.sort_values(["date", "t"], ascending=[True, False]).groupby("date").head(15)}
rows = []
for sn, g in strats.items():
    pdr = per_date(g)
    base_total = pdr.sum() * 15 * 10000
    rows.append({"strategy": sn, "rule": "(no filter)", "weeks skipped %": 0, "₹ per 100 trades taken": round(pdr.mean() * 1e6),
                 "total ₹ (15 x ₹10k a week)": round(base_total), "₹ vs no filter": 0, "z": np.nan,
                 **{p: round(pdr[(pdr.index >= a) & (pdr.index <= b)].mean() * 1e6) for p, a, b in PERIODS}})
    for rn, weak in rules.items():
        w = weak.reindex(pdr.index).fillna(False)
        diff = (-pdr.where(w, 0)) * 1e6   # per-date gain of skipping = minus the skipped week's result
        m, lo, hi, z = block_boot(diff)
        kept = pdr[~w]
        rows.append({"strategy": sn, "rule": rn, "weeks skipped %": round(w.mean() * 100, 1),
                     "₹ per 100 trades taken": round(kept.mean() * 1e6),
                     "total ₹ (15 x ₹10k a week)": round(kept.sum() * 15 * 10000),
                     "₹ vs no filter": round(kept.sum() * 15 * 10000 - base_total), "z": round(z, 2),
                     **{p: round(diff[(diff.index >= a) & (diff.index <= b)].sum() * 15 / 100) for p, a, b in PERIODS}})
pd.set_option("display.width", 250)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
print("\n(period columns: no-filter rows = ₹ per 100 trades; filter rows = ₹ gained by skipping in that period)")
for sn, g in strats.items():
    pdr = per_date(g)
    for rn, weak in rules.items():
        w = weak.reindex(pdr.index).fillna(False)
        print(sn, "|", rn, "| skipped weeks avg ₹/100:", round(pdr[w].mean() * 1e6), "| kept weeks:", round(pdr[~w].mean() * 1e6))
