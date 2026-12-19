"""PRD Phase 2 (Gate 2) + re-run of 1.2 with full Nifty history. Rules locked 15 Dec 2026 before data arrived.
2.1 delivery: deliv_pct_vs_20d = today's delivery % / own previous-20-day average; up_vs_down_deliv_5d =
    avg delivered qty on up days / on down days, last 5 sessions.
2.2 quality_score 0-3 from yearly results usable 75 days after the year ends: ROE > 12% (+1), borrowings < 1x
    equity (+1), cash from operations > 0 AND net profit up on the year (+1). (Shareholding changes: no history.)
2.3 F&O: oi_chg_5d = futures OI (all expiries) vs 5 sessions earlier; short_buildup_flag = price down over 5
    sessions AND OI up > 10%. Non-F&O stocks: blank.
Each group added on its own to trees + surprise (retrained yearly), plus all together; and two simple Shortlist
filters: skip quality_score <= 1, skip short build-up. Pass: +Rs 2,000 / 100 trades, every period better,
z >= 2.9 (PRD) - also shown vs 3.05 - and no more deep losers (< -15%)."""
import os, pickle, re, sys
import numpy as np, pandas as pd
from xgboost import XGBRegressor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); N = os.path.join(S, "nse")
sys.path.insert(0, S); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
from long_lib import block_boot, PERIODS, MIN
from ml.dip_rank import TREES_FEATS, MARKET, TREES_PARAMS
r = pd.read_pickle(os.path.join(S, "rank_rows_live2.pkl"))
P = pickle.load(open(os.path.join(S, "prices_long.pkl"), "rb"))
r["sym"] = r["ticker"].str.replace(".NS", "", regex=False)

# ---- 1.2 again, with full Nifty history
nifty = pd.read_pickle(os.path.join(S, "nifty_long.pkl"))["Close"]; nret = np.log(nifty).diff()
fe = []
for t, df in P.items():
    Cl = df["Close"].astype(float); sr = np.log(Cl).diff(); nr = nret.reindex(sr.index)
    beta = sr.rolling(60, min_periods=40).cov(nr) / nr.rolling(60, min_periods=40).var()
    ret10 = Cl / Cl.shift(10) - 1; n10 = (nifty / nifty.shift(10) - 1).reindex(Cl.index)
    fe.append(pd.DataFrame({"ticker": t, "date": df.index, "stock_beta_60d": beta, "residual_ret_10d": ret10 - beta * n10,
                            "ret10": ret10, "ret5": Cl / Cl.shift(5) - 1}).reset_index(drop=True))
r = r.merge(pd.concat(fe), on=["ticker", "date"], how="left")
r["sector_residual_ret_10d"] = r["ret10"] - r.groupby(["date", "sector"])["ret10"].transform("mean")

# ---- 2.1 delivery
dv = pd.read_pickle(os.path.join(N, "deliv.pkl"))
dv["date"] = pd.to_datetime(dv["date"]).astype(r["date"].dtype); dv[["qty", "deliv_qty"]] = dv[["qty", "deliv_qty"]].astype(float)
dv = dv.sort_values("series").drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"])   # EQ first
dv["pct"] = dv["deliv_qty"] / dv["qty"].where(dv["qty"] > 0)
cls = pd.concat([pd.DataFrame({"symbol": t.replace(".NS", ""), "date": df.index, "close": df["Close"].values}) for t, df in P.items()])
cls["date"] = cls["date"].astype(r["date"].dtype)
dv = dv.merge(cls, on=["symbol", "date"], how="left")
g = dv.groupby("symbol")
dv["deliv_pct_vs_20d"] = dv["pct"] / g["pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
dv["up"] = g["close"].diff() > 0; dv["down"] = g["close"].diff() < 0
upq = dv["deliv_qty"].where(dv["up"]); dnq = dv["deliv_qty"].where(dv["down"])
dv["up_vs_down_deliv_5d"] = (upq.groupby(dv["symbol"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
                             / dnq.groupby(dv["symbol"]).transform(lambda s: s.rolling(5, min_periods=1).mean()))
r = r.merge(dv[["symbol", "date", "deliv_pct_vs_20d", "up_vs_down_deliv_5d"]].rename(columns={"symbol": "sym"}), on=["sym", "date"], how="left")

# ---- 2.3 futures OI
oi = pd.read_pickle(os.path.join(N, "fo_oi.pkl"))
oi["date"] = pd.to_datetime(oi["date"]).astype(r["date"].dtype); oi["fut_oi"] = oi["fut_oi"].astype(float)
cnt = pd.Series([d for df in P.values() for d in df.index]).value_counts().sort_index()
days = list(cnt[cnt >= 150].index); pos = {d: i for i, d in enumerate(days)}
r["d5"] = pd.to_datetime(pd.Series([days[pos[d] - 5] if d in pos and pos[d] >= 5 else pd.NaT for d in r["date"]], index=r.index)).astype(r["date"].dtype)
o = oi.rename(columns={"symbol": "sym"})
r = r.merge(o.rename(columns={"fut_oi": "oi_now"}), on=["sym", "date"], how="left")
r = r.merge(o.rename(columns={"date": "d5", "fut_oi": "oi_5"}), on=["sym", "d5"], how="left")
r["oi_chg_5d"] = r["oi_now"] / r["oi_5"].where(r["oi_5"] > 0) - 1
r["short_buildup_flag"] = np.where(r["oi_chg_5d"].isna(), np.nan, ((r["ret5"] < 0) & (r["oi_chg_5d"] > 0.10)).astype(float))

# ---- 2.2 quality, point in time
sc = pickle.load(open(os.path.join(N, "screener_annual.pkl"), "rb"))
qrows = []
for sym, b in sc.items():
    if not b: continue
    t = b[2]
    pl, bs, cf = t.get("profit-loss"), t.get("balance-sheet"), t.get("cash-flow")
    if pl is None or bs is None or "Net Profit" not in pl: continue
    yrs = [c for c in pl.index if re.match(r"^[A-Z][a-z]{2} \d{4}$", c)]
    eq = (bs.get("Equity Capital", 0) + bs.get("Reserves", 0)) if "Reserves" in bs else None
    debt = bs["Borrowings"] if "Borrowings" in bs else bs.get("Borrowing")
    for i, y in enumerate(yrs):
        if eq is None or y not in bs.index: continue
        np_, e_now = pl.at[y, "Net Profit"], eq.get(y)
        e_prev = eq.get(yrs[i - 1]) if i > 0 else None
        e_avg = np.nanmean([x for x in (e_now, e_prev) if x is not None]) if e_now is not None else None
        roe = np_ / e_avg if (np_ is not None and e_avg and e_avg > 0) else None
        de = (debt.get(y) / e_now) if (debt is not None and e_now and e_now > 0 and debt.get(y) is not None) else None
        cfo = cf.at[y, "Cash from Operating Activity"] if (cf is not None and y in cf.index and "Cash from Operating Activity" in cf) else None
        npg = (np_ > pl.at[yrs[i - 1], "Net Profit"]) if (i > 0 and np_ is not None and pl.at[yrs[i - 1], "Net Profit"] is not None) else None
        parts = [None if roe is None else roe > 0.12, None if de is None else de < 1.0,
                 None if (cfo is None or npg is None) else (cfo > 0 and npg)]
        if all(p is None for p in parts): continue
        avail = pd.Timestamp(pd.to_datetime(y, format="%b %Y") + pd.offsets.MonthEnd(0)) + pd.Timedelta(days=75)
        qrows.append((sym, avail, float(sum(bool(p) for p in parts if p is not None))))
q = pd.DataFrame(qrows, columns=["sym", "avail", "quality_score"]).sort_values("avail")
q["sym"] = q["sym"].astype(object); r["sym"] = r["sym"].astype(object); q["avail"] = pd.to_datetime(q["avail"]).astype(r["date"].dtype)
r = pd.merge_asof(r.sort_values("date"), q, left_on="date", right_on="avail", by="sym", direction="backward")
r.loc[(r["date"] - r["avail"]).dt.days > 500, "quality_score"] = np.nan          # stale (> ~16 months)

G12 = ["stock_beta_60d", "residual_ret_10d", "sector_residual_ret_10d"]
G21 = ["deliv_pct_vs_20d", "up_vs_down_deliv_5d"]; G22 = ["quality_score"]; G23 = ["oi_chg_5d", "short_buildup_flag"]
t18 = r[r["date"] >= "2018-01-01"]
print("coverage 2018+:", t18[G12 + G21 + G22 + G23].notna().mean().round(3).to_dict(), flush=True)
print("coverage by year (deliv, quality, OI):", t18.groupby(t18.date.dt.year)[["deliv_pct_vs_20d", "quality_score", "oi_chg_5d"]].apply(lambda x: x.notna().mean()).round(2).to_dict("index"), flush=True)

first = {t: df.index[0] for t, df in P.items()}
r["recent"] = [(D - first[t]).days < 730 and first[t] > pd.Timestamp("2014-07-01") for t, D in zip(r["ticker"], r["date"])]
def shortlist(rr):
    g = rr[(rr["date"] >= "2018-01-01") & (rr["score"] >= MIN) & ~rr["recent"]].sort_values(["date", "score"], ascending=[True, False], kind="stable")
    return g[g.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(15)
short = shortlist(r)

R = r[r["off90"] >= 0.05].sort_values(["date", "ticker"]).reset_index(drop=True)
ALL = TREES_FEATS + G12 + G21 + G22 + G23
X = R.groupby("date")[ALL].rank(pct=True).fillna(0.5) - 0.5
for c in MARKET:
    X[c] = R[c].fillna(R[c].median())
y = (R["ret8"] - R.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)
VARS = {"base": TREES_FEATS, "g12": TREES_FEATS + G12, "g21": TREES_FEATS + G21, "g22": TREES_FEATS + G22,
        "g23": TREES_FEATS + G23, "p2all": TREES_FEATS + G21 + G22 + G23}
for v in VARS: R[v] = np.nan
for yr in range(2018, 2027):
    st = pd.Timestamp(f"{yr}-01-01"); tr = (R["date"] < st - pd.Timedelta(days=100)).to_numpy()
    te = ((R["date"] >= st) & (R["date"] < pd.Timestamp(f"{yr + 1}-01-01"))).to_numpy()
    for v, F in VARS.items():
        R.loc[te, v] = XGBRegressor(n_jobs=8, **TREES_PARAMS).fit(X.loc[tr, F + MARKET], y[tr]).predict(X.loc[te, F + MARKET])
    print("trained", yr, flush=True)
R = R[R["date"] >= "2018-01-01"]
top = lambda col: R.sort_values(["date", col], ascending=[True, False]).groupby("date").head(15)
def judge(name, a, b):
    d = (a.groupby("date")["ret8"].mean() - b.groupby("date")["ret8"].mean()).dropna() * 10000
    m, lo, hi, z = block_boot(d); per = [round(d[(d.index >= p) & (d.index <= q)].mean()) for _, p, q in PERIODS]
    lift = (a["ret8"].mean() - b["ret8"].mean()) * 1e6
    da, db = (a["ret8"] < -0.15).mean() * 100, (b["ret8"] < -0.15).mean() * 100
    ok = lift >= 2000 and min(per) > 0 and z >= 2.9 and da <= db + 0.05
    print(f"  {name:44s} ₹/100 {a['ret8'].mean()*1e6:8,.0f} vs {b['ret8'].mean()*1e6:8,.0f} = {lift:+7,.0f} | z {z:5.2f} | periods {per} | "
          f"winners/100 {a['hit8'].mean()*100:4.1f} vs {b['hit8'].mean()*100:4.1f} | deep/100 {da:4.1f} vs {db:4.1f} | PASS(2.9) {ok} | z≥3.05 {z >= 3.05}")
base = top("base")
print(f"\nBaseline trees + surprise: ₹{base['ret8'].mean()*1e6:,.0f} per 100 trades; your Shortlist ₹{short['ret8'].mean()*1e6:,.0f}")
print("\n=== added to trees + surprise ===")
for v, nm in [("g12", "1.2 beta/sector dip (full Nifty history)"), ("g21", "2.1 delivery %"), ("g22", "2.2 quality score"),
              ("g23", "2.3 futures open interest"), ("p2all", "Phase 2 all together")]:
    judge(nm, top(v), base)
print("\n=== simple filters on your Shortlist (next stock fills the gap) ===")
judge("skip quality score 0-1", shortlist(r[~(r["quality_score"] <= 1)]), short)
judge("skip short build-up (F&O)", shortlist(r[~(r["short_buildup_flag"] == 1)]), short)
print("\n=== what the new inputs say on their own (pool, 2018+) ===")
pool = r[(r["off90"] >= 0.05) & (r["date"] >= "2018-01-01")]
for c, cuts in [("quality_score", [-0.5, 0.5, 1.5, 2.5, 3.5]), ("short_buildup_flag", [-0.5, 0.5, 1.5])]:
    b_ = pd.cut(pool[c], cuts); print(f"  {c}:", pool.groupby(b_, observed=True).agg(n=("ret8", "size"), rs_per_100=("ret8", lambda s: round(s.mean() * 1e6)), deep_per_100=("ret8", lambda s: round((s < -0.15).mean() * 100, 1))).to_dict("index"))
for c in ["deliv_pct_vs_20d", "up_vs_down_deliv_5d", "oi_chg_5d"]:
    qq = pd.qcut(pool[c], 5, duplicates="drop"); print(f"  {c} fifths (low→high) ₹/100:", pool.groupby(qq, observed=True)["ret8"].mean().mul(1e6).round().tolist())
