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

import sys
r2 = pd.read_pickle(S + r"\rank_rows_live2.pkl")
old = pd.read_pickle(S + r"\rank_rows_live.pkl")
m = r.merge(r2, on=["date", "ticker"], suffixes=("_t", "_l"))
for c in ["sur_last", "sur_beat", "eps_yoy", "days_res"]:
    a, b = m[c + "_t"].astype(float), m[c + "_l"].astype(float)
    same = ((a - b).abs() < 1e-9) | (a.isna() & b.isna())
    print(f"{c}: {same.mean():.4%} identical")
m2 = old.merge(r2, on=["date", "ticker"], suffixes=("_o", "_n"))
bad = [c for c in ["off90", "rsi14", "res_react", "res_recent", "res_coming", "breadth200", "sector_ret20"]
       if not (((m2[c + "_o"] - m2[c + "_n"]).abs() < 1e-9) | (m2[c + "_o"].isna() & m2[c + "_n"].isna())).all()]
print("other inputs changed:", bad or "none")
