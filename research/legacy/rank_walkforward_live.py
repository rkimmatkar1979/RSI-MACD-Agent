"""
Walk-forward test of new dip rankings (declared before running):
  M1 ridge (alpha 10) on per-date ranked features
  M2 shallow XGBoost (depth 3, 300 trees, lr 0.03) on the same
  M3 70% live score rank + 30% M2 rank
Pool: stocks >= 5% below 90-day high. Target: trade result (ret8) minus that date's pool average.
Retrained each January on earlier years only, rows ending >= 100 days before the test year.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from long_lib import S, picks, summary, compare, per_date, block_boot

r = pd.read_pickle(S + r"\rank_rows_live.pkl")
FEATS = ["score", "p_fib", "p_rsi", "p_macd", "p_swing", "p_sector", "off90", "day_ret", "ret5_back",
         "res_recent", "res_react", "res_coming", "rsi14", "rsi_chg3", "off252", "dist_ma50", "dist_ma200",
         "ret20", "vol20", "vol_ratio_60_250", "atr_pct", "volu_ratio", "volu_ratio5", "close_loc",
         "down_days10", "max_drop_day20", "days_since_90h", "rel_sector20", "sector_ret20"]
MARKET = ["mkt20", "mkt_vol20", "breadth200"]   # same for every stock on a date: only useful inside trees

pool = r[r["off90"] >= 0.05].copy()
X = pool.groupby("date")[FEATS].rank(pct=True).fillna(0.5) - 0.5
for c in MARKET:
    X[c] = pool[c].fillna(pool[c].median())
y = (pool["ret8"] - pool.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)

pred1 = pd.Series(np.nan, index=pool.index)
pred2 = pd.Series(np.nan, index=pool.index)
imp = []
for yr in range(2018, 2027):
    start = pd.Timestamp(f"{yr}-01-01")
    tr = pool["date"] < start - pd.Timedelta(days=100)
    te = (pool["date"] >= start) & (pool["date"] < pd.Timestamp(f"{yr + 1}-01-01"))
    if te.sum() == 0:
        continue
    m1 = Ridge(alpha=10).fit(X.loc[tr, FEATS], y[tr])
    pred1[te] = m1.predict(X.loc[te, FEATS])
    m2 = XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=50, reg_lambda=5, n_jobs=8, random_state=7)
    m2.fit(X.loc[tr, FEATS + MARKET], y[tr])
    pred2[te] = m2.predict(X.loc[te, FEATS + MARKET])
    imp.append(pd.Series(m2.feature_importances_, index=FEATS + MARKET).rename(yr))
    print(yr, "train rows", int(tr.sum()), "test rows", int(te.sum()), flush=True)

pool["m1"], pool["m2"] = pred1, pred2
pool = pool[pool["date"] >= "2018-01-01"]
pool["m3"] = 0.7 * pool.groupby("date")["score"].rank(pct=True) + 0.3 * pool.groupby("date")["m2"].rank(pct=True)
r18 = r[r["date"] >= "2018-01-01"]
live = picks(r18)
rng = np.random.default_rng(3)
d = r18[r18["off90"] >= 0.08].assign(rnd=lambda x: rng.random(len(x)))
rnd = d.sort_values(["date", "rnd"]).groupby("date").head(15)


def top(col):
    return pool.sort_values(["date", col], ascending=[True, False]).groupby("date").head(15)


sets = {"Live score (the app)": live, "Random dips": rnd, "M1 weighted": top("m1"), "M2 trees": top("m2"),
        "M3 70% live + 30% trees": top("m3")}
print("\n=== 2018 - Sep 2026, every year unseen by the models ===")
tab = pd.DataFrame({k: {**summary(v), "stock daily swing %": v["vol20"].mean() * 100 if "vol20" in v else np.nan}
                    for k, v in sets.items()}).T
print(tab.round(2).to_string())
print("\n=== vs the live score (pass = +₹2,000, every period positive, z >= 2.9) ===")
print(pd.DataFrame([compare(sets[k], live, k) for k in ["M1 weighted", "M2 trees", "M3 70% live + 30% trees"]]).to_string(index=False))
print("\n=== vs random dips ===")
print(pd.DataFrame([compare(sets[k], rnd, k) for k in ["Live score (the app)", "M1 weighted", "M2 trees", "M3 70% live + 30% trees"]]).to_string(index=False))

for k in ["m1", "m2"]:
    ic = pool.groupby("date").apply(lambda g: g[k].rank().corr(g["ret8"].rank()))
    no = ic.iloc[::13]
    print(f"{k}: rank link {ic.mean():+.3f}, z {no.mean() / no.std() * np.sqrt(len(no)):+.2f}")
ic = pool.groupby("date").apply(lambda g: g["score"].rank().corr(g["ret8"].rank()))
print(f"live score in same pool: rank link {ic.mean():+.3f}")
print("\nRidge weights (last fit, biggest):")
print(pd.Series(m1.coef_, index=FEATS).sort_values().round(4).to_string())
print("\nTree importance (average):")
print(pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False).head(12).round(3).to_string())
pool.to_pickle(S + r"\rank_pool_preds_live.pkl")
