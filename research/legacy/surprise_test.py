"""
#3: earnings-surprise inputs (declared before running). Known only if announced before the scan date's
close (announcements at/after 15:30 IST count from the next day). Results older than 100 days -> missing.
  sur_last   last reported-vs-forecast EPS surprise %, clipped to +-100
  sur_beat   +1 beat / -1 miss / 0 none
  eps_yoy    (EPS - EPS same quarter a year earlier) / max(|year-earlier EPS|, 0.5), clipped to +-2
  days_res   calendar days since that results announcement
Walk-forward exactly as rank_walkforward_live.py, with and without these four inputs.
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
import sys; sys.path.insert(0, S)
from long_lib import picks, summary, compare

r = pd.read_pickle(S + r"\rank_rows_live.pkl")
E = pickle.load(open(S + r"\earn_dates.pkl", "rb"))

feat = []
for t, g in r.groupby("ticker"):
    e = E.get(t)
    if e is None or e.empty:
        continue
    e = e.dropna(subset=["ts_ist"]).sort_values("ts_ist").reset_index(drop=True)
    e["known_from"] = e["ts_ist"].dt.normalize() + pd.to_timedelta(
        ((e["ts_ist"].dt.hour * 60 + e["ts_ist"].dt.minute) >= 15 * 60 + 30).astype(int), unit="D")
    e["eps_prev4"] = e["eps"].shift(4)
    e["eps_yoy"] = ((e["eps"] - e["eps_prev4"]) / e["eps_prev4"].abs().clip(lower=0.5)).clip(-2, 2)
    e = e[e["known_from"] <= pd.Timestamp("2026-12-31")]
    kf = e["known_from"].to_numpy()
    for d in g["date"]:
        k = np.searchsorted(kf, np.datetime64(d), side="right") - 1
        if k < 0:
            continue
        row = e.iloc[k]
        days = (d - row["known_from"]).days
        if days > 100:
            continue
        s = row["surprise"]
        feat.append({"date": d, "ticker": t, "sur_last": np.clip(s, -100, 100) if pd.notna(s) else np.nan,
                     "sur_beat": float(np.sign(s)) if pd.notna(s) else 0.0,
                     "eps_yoy": row["eps_yoy"], "days_res": float(days)})
f = pd.DataFrame(feat)
r = r.merge(f, on=["date", "ticker"], how="left")
r["sur_beat"] = r["sur_beat"].fillna(0.0)
print("rows with a recent surprise figure:", f"{r['sur_last'].notna().mean():.1%}",
      "| with EPS growth:", f"{r['eps_yoy'].notna().mean():.1%}")

BASE = ["score", "p_fib", "p_rsi", "p_macd", "p_swing", "p_sector", "off90", "day_ret", "ret5_back",
        "res_recent", "res_react", "res_coming", "rsi14", "rsi_chg3", "off252", "dist_ma50", "dist_ma200",
        "ret20", "vol20", "vol_ratio_60_250", "atr_pct", "volu_ratio", "volu_ratio5", "close_loc",
        "down_days10", "max_drop_day20", "days_since_90h", "rel_sector20", "sector_ret20"]
NEW = ["sur_last", "sur_beat", "eps_yoy", "days_res"]
MARKET = ["mkt20", "mkt_vol20", "breadth200"]

pool = r[r["off90"] >= 0.05].copy()
y = (pool["ret8"] - pool.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)


def walk(feats):
    X = pool.groupby("date")[feats].rank(pct=True).fillna(0.5) - 0.5
    for c in MARKET:
        X[c] = pool[c].fillna(pool[c].median())
    p1 = pd.Series(np.nan, index=pool.index); p2 = pd.Series(np.nan, index=pool.index)
    for yr in range(2018, 2027):
        start = pd.Timestamp(f"{yr}-01-01")
        tr = pool["date"] < start - pd.Timedelta(days=100)
        te = (pool["date"] >= start) & (pool["date"] < pd.Timestamp(f"{yr + 1}-01-01"))
        if te.sum() == 0:
            continue
        p1[te] = Ridge(alpha=10).fit(X.loc[tr, feats], y[tr]).predict(X.loc[te, feats])
        m = XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=50, reg_lambda=5, n_jobs=8, random_state=7)
        p2[te] = m.fit(X.loc[tr, feats + MARKET], y[tr]).predict(X.loc[te, feats + MARKET])
    return p1, p2


out = pool.copy()
out["w_base"], out["t_base"] = walk(BASE)
out["w_new"], out["t_new"] = walk(BASE + NEW)
out = out[out["date"] >= "2018-01-01"]
live = picks(r[r["date"] >= "2018-01-01"])
top = lambda c: out.sort_values(["date", c], ascending=[True, False]).groupby("date").head(15)
sets = {"Live score": live, "Weighted": top("w_base"), "Weighted + surprise": top("w_new"),
        "Trees": top("t_base"), "Trees + surprise": top("t_new")}
print(pd.DataFrame({k: summary(v) for k, v in sets.items()}).T.round(1).to_string())
print("\n=== vs the live score (pass bar) ===")
print(pd.DataFrame([compare(sets[k], live, k) for k in ["Weighted + surprise", "Trees + surprise"]]).to_string(index=False))
print("\n=== what the surprise inputs add (with vs without) ===")
print(pd.DataFrame([compare(top("w_new"), top("w_base"), "weighted: + surprise"),
                    compare(top("t_new"), top("t_base"), "trees: + surprise")]).drop(columns="PASS").to_string(index=False))

# plain read: among dips, beat vs miss
d = r[(r["off90"] >= 0.08) & r["sur_last"].notna()]
print("\nAmong dips with recent results (₹ per 100 trades):",
      {"beat": round(d[d["sur_beat"] > 0]["ret8"].mean() * 1e6), "miss": round(d[d["sur_beat"] < 0]["ret8"].mean() * 1e6),
       "EPS growing": round(d[d["eps_yoy"] > 0]["ret8"].mean() * 1e6), "EPS shrinking": round(d[d["eps_yoy"] < 0]["ret8"].mean() * 1e6)})
