"""Top-10 Shortlist with company fundamentals and a Rs 100 price floor (rules locked 16 Dec 2026, before running).
Exit unchanged: buy next open, sell at +8%, else close at day 63, 0.45% costs. Shortlist rules kept: score >= 20,
skip listings under 2 years, max 3 per sector. Fundamentals from yearly results, usable 75 days after year end.
Points: D/E < 0.5 +5, > 1.5 -5 (Banking / Financial Services: 0). P/E <= sector median that day +5; P/E > 2x sector
median or loss-making -5. Missing data 0. Points only re-order; eligibility uses the plain score.
Price floor: actual traded price (split/bonus adjustment undone) < Rs 100 -> skipped."""
import os, pickle, re, sys
import numpy as np, pandas as pd
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
from long_lib import block_boot, PERIODS, MIN
r = pd.read_pickle(os.path.join(S, "rank_rows_live2.pkl")); P = pickle.load(open(os.path.join(S, "prices_long.pkl"), "rb"))
SP = pickle.load(open(os.path.join(S, "splits.pkl"), "rb"))
sc = pickle.load(open(os.path.join(S, "nse", "screener_annual.pkl"), "rb"))
r["sym"] = r["ticker"].str.replace(".NS", "", regex=False)
# actual price on the day
px = []
for t, D in zip(r["ticker"], r["date"]):
    c = P[t]["Close"].get(D, np.nan) if t in P else np.nan
    s = SP.get(t, pd.Series(dtype=float)); f = float(np.prod(s[s.index.tz_localize(None) > D].to_numpy())) if len(s) else 1.0
    px.append(c * f)
r["adj_close"] = [P[t]["Close"].get(D, np.nan) if t in P else np.nan for t, D in zip(r["ticker"], r["date"])]
r["real_price"] = px
# yearly fundamentals, point in time
rows = []
for sym, b in sc.items():
    if not b: continue
    pl, bs = b[2].get("profit-loss"), b[2].get("balance-sheet")
    if pl is None or bs is None or "Net Profit" not in pl: continue
    yrs = [c for c in pl.index if re.match(r"^[A-Z][a-z]{2} \d{4}$", c)]
    eps = pl["EPS in Rs"] if "EPS in Rs" in pl else None
    base = [y for y in yrs[::-1] if eps is not None and pd.notna(eps.get(y)) and eps.get(y) > 0 and pl.at[y, "Net Profit"] > 0]
    if not base: continue
    yb = base[0]; eps_now_per_np = eps.get(yb) / pl.at[yb, "Net Profit"]   # current-basis EPS per crore of profit
    eq = (bs.get("Equity Capital", 0) + bs.get("Reserves", 0)) if "Reserves" in bs else None
    debt = bs["Borrowings"] if "Borrowings" in bs else bs.get("Borrowing")
    for y in yrs:
        npf = pl.at[y, "Net Profit"]
        e_now = eq.get(y) if eq is not None else None
        de = debt.get(y) / e_now if (debt is not None and e_now is not None and e_now > 0 and debt.get(y) is not None) else np.nan
        avail = pd.Timestamp(pd.to_datetime(y, format="%b %Y") + pd.offsets.MonthEnd(0)) + pd.Timedelta(days=75)
        rows.append((sym, avail, npf * eps_now_per_np if pd.notna(npf) else np.nan, de))
f = pd.DataFrame(rows, columns=["sym", "avail", "eps_cur", "de"]).sort_values("avail")
f["sym"] = f["sym"].astype(object); r["sym"] = r["sym"].astype(object); f["avail"] = pd.to_datetime(f["avail"]).astype(r["date"].dtype)
r = pd.merge_asof(r.sort_values("date"), f, left_on="date", right_on="avail", by="sym", direction="backward").sort_values(["date", "ticker"]).reset_index(drop=True)
stale = (r["date"] - r["avail"]).dt.days > 500
r.loc[stale, ["eps_cur", "de"]] = np.nan
r["pe"] = np.where(r["eps_cur"] > 0, r["adj_close"] / r["eps_cur"], np.nan)
r["loss"] = r["eps_cur"] <= 0
r["pe_sec_med"] = r.groupby(["date", "sector"])["pe"].transform("median")
fin = r["sector"].isin(["Banking", "Financial Services"])
de_pts = np.where(fin | r["de"].isna(), 0, np.where(r["de"] < 0.5, 5, np.where(r["de"] > 1.5, -5, 0)))
pe_pts = np.where(r["loss"], -5, np.where(r["pe"].isna() | r["pe_sec_med"].isna(), 0,
                  np.where(r["pe"] <= r["pe_sec_med"], 5, np.where(r["pe"] > 2 * r["pe_sec_med"], -5, 0))))
r["fpts"] = de_pts + pe_pts
first = {t: df.index[0] for t, df in P.items()}
r["recent"] = [(D - first[t]).days < 730 and first[t] > pd.Timestamp("2014-07-01") for t, D in zip(r["ticker"], r["date"])]
r = r[r["date"] >= "2016-01-01"]
print("coverage 2016+: P/E or loss known %.0f%%, D/E known %.0f%% (non-financial)" % ((r.pe.notna() | r.loss).mean() * 100, r.loc[~fin.reindex(r.index), "de"].notna().mean() * 100))
elig = r[(r.score >= MIN) & ~r.recent]
print("eligible dips priced under Rs 100: %.0f%% | score of eligible (median, 90th pct): %.0f, %.0f" % ((elig.real_price < 100).mean() * 100, elig.score.median(), elig.score.quantile(.9)))
print("fundamental points among eligible:", elig.fpts.value_counts().sort_index().to_dict())
def sl(rr, n, key="score"):
    g = rr[(rr["score"] >= MIN) & ~rr["recent"]].sort_values(["date", key, "score"], ascending=[True, False, False], kind="stable")
    return g[g.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(n)
r["s_f10"] = r["score"] + r["fpts"]; r["s_f20"] = r["score"] + 2 * r["fpts"]
PER = [("2016-17", "2016-01-01", "2017-12-31")] + [(n, max(p, "2018-01-01"), q) for n, p, q in PERIODS]
def kpi(nm, a):
    print(f"  {nm:52s} ₹/100 {a.ret8.mean()*1e6:8,.0f} | winners/100 {a.hit8.mean()*100:4.1f} | fell -8% first/100 {a.fell8_first.mean()*100:4.1f} | deep/100 {(a.ret8<-.15).mean()*100:4.1f} | avg days to +8% {a.loc[a.hit8==1,'days8'].mean():4.1f} | picks {len(a)}")
def judge(nm, a, b):
    d = (a.groupby("date")["ret8"].mean() - b.groupby("date")["ret8"].mean()).dropna() * 1e4
    per = [round(d[(d.index >= p) & (d.index <= q)].mean()) for _, p, q in PER]
    lift = (a.ret8.mean() - b.ret8.mean()) * 1e6; z = block_boot(d)[3]; da, db = (a.ret8 < -.15).mean() * 100, (b.ret8 < -.15).mean() * 100
    ok = lift >= 2000 and z >= 3.05 and min(per) > 0 and da <= db + 0.05
    print(f"  {nm:52s} {lift:+7,.0f} vs top-10 now | z {z:5.2f} | periods (16-17,2018,19-20,21-22,23-24,25-26) {per} | deep {da:4.1f} vs {db:4.1f} | PASS {ok}")
cheap = r.real_price < 100
L = {"Top 15 now (reference)": sl(r, 15), "Top 10 now": sl(r, 10), "Top 10, skip under ₹100": sl(r[~cheap], 10),
     "Top 10 + P/E & debt points": sl(r, 10, "s_f10"), "Top 10 + P/E & debt points + skip under ₹100": sl(r[~cheap], 10, "s_f10"),
     "Top 10 + double P/E & debt points (check)": sl(r, 10, "s_f20")}
print("\n=== KPIs, Apr 2016 - Sep 2026 (per 100 trades of ₹10,000) ===")
for k, v in L.items(): kpi(k, v)
print("\n=== vs top 10 now ===")
for k in list(L)[2:]: judge(k, L[k], L["Top 10 now"])
print("\n=== the parts on their own (all eligible dips) ===")
e = r[(r.score >= MIN) & ~r.recent]
for nm, m in [("price under ₹100", e.real_price < 100), ("price ₹100+", e.real_price >= 100), ("D/E < 0.5", e.de < 0.5), ("D/E 0.5-1.5", e.de.between(0.5, 1.5)), ("D/E > 1.5 (non-fin)", (e.de > 1.5) & ~e.sector.isin(["Banking", "Financial Services"])),
              ("P/E <= sector median", e.pe <= e.pe_sec_med), ("P/E median-2x", (e.pe > e.pe_sec_med) & (e.pe <= 2 * e.pe_sec_med)), ("P/E > 2x sector", e.pe > 2 * e.pe_sec_med), ("loss-making", e.loss == True)]:
    q = e[m]; print(f"  {nm:22s} share {m.mean():4.0%} | ₹/100 {q.ret8.mean()*1e6:7,.0f} | winners {q.hit8.mean()*100:4.1f} | deep {(q.ret8<-.15).mean()*100:4.1f}")
