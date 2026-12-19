"""Earnings ideas from outside the chart (rules locked 16 Dec 2026, before running). Exit unchanged (+8%, else day-63 close).
Only results announced BEFORE the scan day count.
E1 Shortlist: skip dips within 30 days after a result that missed estimates by more than 5% (no data = keep).
E2 Shortlist: skip companies that beat estimates in 0-1 of their last 4 results (needs >= 3 results in 400 days).
E3 Shortlist: skip dips in the bottom fifth of the day's dip pool by sector beat share (share of the sector's
   stocks whose latest result, within 100 days, beat estimates; needs >= 3 stocks).
E123 all three skips together.  E4 trees + surprise retrained yearly with beats4 and sector_beat added.
Pass: >= +Rs 2,000 / 100 trades, z >= 3.05, every period better, no more deep losers."""
import os, pickle, sys
import numpy as np, pandas as pd
from xgboost import XGBRegressor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
sys.path.insert(0, S); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
from long_lib import block_boot, PERIODS, MIN
from ml.dip_rank import TREES_FEATS, MARKET, TREES_PARAMS
r = pd.read_pickle(os.path.join(S, "rank_rows_live2.pkl")); P = pickle.load(open(os.path.join(S, "prices_long.pkl"), "rb"))
E = pd.read_pickle(os.path.join(S, "earn_dates.pkl"))
b4 = np.full(len(r), np.nan)
for t, g in r.groupby("ticker"):
    e = E.get(t)
    if e is None: continue
    e = e.dropna(subset=["surprise"]).copy(); e["d"] = pd.to_datetime(e["ts_ist"]).dt.tz_localize(None).dt.normalize()
    e = e.sort_values("d"); ed = e["d"].to_numpy(); es = e["surprise"].to_numpy()
    for ix, D in zip(g.index, g["date"]):
        k = np.searchsorted(ed, np.datetime64(D), side="left")     # results strictly before the scan day
        lo = max(0, k - 4); last = es[lo:k][ed[lo:k] >= np.datetime64(D - pd.Timedelta(days=400))]
        if len(last) >= 3: b4[r.index.get_loc(ix)] = (last > 0).sum() * 4 / len(last)
r["beats4"] = b4
rec = r["sur_last"].notna() & (r["days_res"] <= 100)
r["_beat"] = np.where(rec, (r["sur_last"] > 0).astype(float), np.nan)
grp = r.groupby(["date", "sector"])["_beat"]
r["sector_beat"] = grp.transform("mean").where(grp.transform("count") >= 3)
r["miss_dip"] = (r["days_res"] <= 30) & (r["sur_last"] < -5)
first = {t: df.index[0] for t, df in P.items()}
r["recent"] = [(D - first[t]).days < 730 and first[t] > pd.Timestamp("2014-07-01") for t, D in zip(r["ticker"], r["date"])]
pool = r[r["off90"] >= 0.05].copy()
pool["sb_rk"] = pool.groupby("date")["sector_beat"].rank(pct=True)
print("coverage in dip pool by year (beats4, sector_beat):", {y: (round(g.beats4.notna().mean(), 2), round(g.sector_beat.notna().mean(), 2)) for y, g in pool.groupby(pool.date.dt.year)})
print("\n=== on their own (dip pool) ===")
def tab(lab, mask_groups, p):
    out = []
    for nm, m in mask_groups:
        q = p[m]; out.append(f"{nm}: n {len(q):6d} ₹/100 {q.ret8.mean()*1e6:7,.0f} win {q.hit8.mean()*100:4.1f} deep {(q.ret8<-.15).mean()*100:4.1f}")
    print(f"  {lab}\n     " + "\n     ".join(out))
for per, lo, hi in [("2016-17", "2016-01-01", "2017-12-31"), ("2018-Sep 2026", "2018-01-01", "2026-12-31")]:
    p = pool[(pool.date >= lo) & (pool.date <= hi)]
    tab(f"{per} – dip within 30 days of results", [("after a miss (< -5%)", p.miss_dip), ("after a beat (> +5%)", (p.days_res <= 30) & (p.sur_last > 5)), ("no result in last 30 days", ~(p.days_res <= 30))], p)
    tab(f"{per} – beats in last 4 results", [(f"{k} of 4", p.beats4.round() == k) for k in range(5)], p)
    tab(f"{per} – sector beat share fifths (low→high)", [(f"fifth {i+1}", (p.sb_rk > i / 5) & (p.sb_rk <= (i + 1) / 5)) for i in range(5)], p)
def shortlist(rr):
    g = rr[(rr["score"] >= MIN) & ~rr["recent"]].sort_values(["date", "score"], ascending=[True, False], kind="stable")
    return g[g.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(15)
PER = [("2016-17", "2016-01-01", "2017-12-31")] + [(n, max(p, "2018-01-01"), q) for n, p, q in PERIODS]
def judge(name, a, b, lo="2016-01-01", hi="2026-12-31"):
    a = a[(a.date >= lo) & (a.date <= hi)]; b = b[(b.date >= lo) & (b.date <= hi)]
    d = (a.groupby("date")["ret8"].mean() - b.groupby("date")["ret8"].mean()).dropna() * 1e4
    per = [round(d[(d.index >= p) & (d.index <= q)].mean()) for _, p, q in PER if ((d.index >= p) & (d.index <= q)).any()]
    lift = (a.ret8.mean() - b.ret8.mean()) * 1e6; z = block_boot(d)[3]; da, db = (a.ret8 < -.15).mean() * 100, (b.ret8 < -.15).mean() * 100
    ok = lift >= 2000 and z >= 3.05 and min(per) > 0 and da <= db + 0.05
    print(f"  {name:44s} ₹/100 {a.ret8.mean()*1e6:8,.0f} vs {b.ret8.mean()*1e6:8,.0f} = {lift:+7,.0f} | z {z:5.2f} | periods {per} | winners/100 {a.hit8.mean()*100:4.1f} vs {b.hit8.mean()*100:4.1f} | deep/100 {da:4.1f} vs {db:4.1f} | PASS {ok}")
sb_bad = set(zip(pool.loc[pool.sb_rk <= 0.2, "date"], pool.loc[pool.sb_rk <= 0.2, "ticker"]))
r["sb_bad"] = [(d, t) in sb_bad for d, t in zip(r.date, r.ticker)]
e1, e2, e3 = r["miss_dip"], r["beats4"].round() <= 1, r["sb_bad"]
s0 = shortlist(r)
print("\n=== Shortlist rules, 2016 - Sep 2026 (periods: 2016-17, 2018, 19-20, 21-22, 23-24, 25-26) ===")
for nm, m in [("E1 skip dips right after a miss", e1), ("E2 skip consistent missers (0-1 of 4)", e2), ("E3 skip weakest earnings sectors", e3), ("E123 all three skips", e1 | e2 | e3)]:
    judge(nm, shortlist(r[~m]), s0)
print("\n=== trees + surprise (2018 - Sep 2026) ===")
R = pool.sort_values(["date", "ticker"]).reset_index(drop=True)
F2 = TREES_FEATS + ["beats4", "sector_beat"]
X = R.groupby("date")[F2].rank(pct=True).fillna(0.5) - 0.5
for c in MARKET: X[c] = R[c].fillna(R[c].median())
y = (R["ret8"] - R.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)
R["base"] = np.nan; R["e4"] = np.nan
for yr in range(2018, 2027):
    st = pd.Timestamp(f"{yr}-01-01"); tr = (R["date"] < st - pd.Timedelta(days=100)).to_numpy()
    te = ((R["date"] >= st) & (R["date"] < pd.Timestamp(f"{yr + 1}-01-01"))).to_numpy()
    for v, F in [("base", TREES_FEATS), ("e4", F2)]:
        R.loc[te, v] = XGBRegressor(n_jobs=8, **TREES_PARAMS).fit(X.loc[tr, F + MARKET], y[tr]).predict(X.loc[te, F + MARKET])
R = R[R.date >= "2018-01-01"]
top = lambda rr, col: rr.sort_values(["date", col], ascending=[True, False]).groupby("date").head(15)
base = top(R, "base")
judge("E4 trees + beat streak + sector beat share", top(R, "e4"), base)
bad123 = R.miss_dip | (R.beats4.round() <= 1) | (R.sb_rk <= 0.2)
judge("E123 skips applied to trees picks", top(R[~bad123], "base"), base)
