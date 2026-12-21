"""Discourage bad fundamentals (rules locked 18 Dec 2026, before running). Owner's concern: picks with a bad P/E or
debt took a long time to reach the +8% exit. Same data prep as fund_top10.py (yearly results, usable 75 days after
year end; banks / financial services have no D/E rule). Exit unchanged (+8% within 63 days, else day 63).
Bad = D/E > 1.5 (non-financial) | P/E > 2x its sector's median that day | loss-making (latest year net loss).
P1: -10 points for each bad thing.   P2: -5 each.   P3: skip a stock with any bad thing.   P4: skip only loss-making.
Shortlist rules kept (score >= 20 on the plain score, no listings under 2 years, max 3 per sector, top 15).
Measured: Rs per 100 trades, days money is tied up per trade (days to +8%, else 63), still not out after 63 days,
over 40 days, deep losers. Pass for adoption: money not worse AND fewer stuck trades, without more deep losers."""
import os, sys
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
src = open(os.path.join(S, "fund_top10.py"), encoding="utf-8").read()
exec(src[:src.index('print("coverage')])
import numpy as np, pandas as pd
fin = r["sector"].isin(["Banking", "Financial Services"])
PER = [("2016-17", "2016-01-01", "2017-12-31")] + [(n, max(p, "2018-01-01"), q) for n, p, q in PERIODS]
r["bad_de"] = (~fin) & (r["de"] > 1.5)
r["bad_pe"] = r["pe"] > 2 * r["pe_sec_med"]
r["bad_loss"] = r["loss"] == True
r["nbad"] = r[["bad_de", "bad_pe", "bad_loss"]].sum(axis=1)
r["held"] = np.where(r["hit8"] == 1, r["days8"], 63)
r["s_p1"] = r["score"] - 10 * r["nbad"]; r["s_p2"] = r["score"] - 5 * r["nbad"]
def sl(rr, n=15, key="score"):
    g = rr[(rr["score"] >= MIN) & ~rr["recent"]].sort_values(["date", key, "score"], ascending=[True, False, False], kind="stable")
    return g[g.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(n)
def kpi(nm, a):
    print(f"  {nm:40s} ₹/100 {a.ret8.mean()*1e6:7,.0f} | winners {a.hit8.mean()*100:4.1f} | days tied up {a.held.mean():4.1f} | "
          f"not out by day 63: {100-a.hit8.mean()*100:4.1f} | >40 days {(a.held>40).mean()*100:4.1f} | deep {(a.ret8<-.15).mean()*100:4.1f} | "
          f"bad-fundamental picks {(a.nbad>0).mean()*100:4.1f}%")
def judge(nm, a, b):
    d = (a.groupby("date")["ret8"].mean() - b.groupby("date")["ret8"].mean()).dropna() * 1e4
    dh = (a.groupby("date")["held"].mean() - b.groupby("date")["held"].mean()).dropna()
    per = [round(d[(d.index >= p) & (d.index <= q)].mean()) for _, p, q in PER]
    perh = [round(dh[(dh.index >= p) & (dh.index <= q)].mean(), 1) for _, p, q in PER]
    z = block_boot(d)[3]; zh = block_boot(dh)[3]
    ch = 15 - pd.merge(a[["date","ticker"]], b[["date","ticker"]]).groupby("date").size().reindex(b.date.unique()).fillna(0).mean()
    print(f"  {nm:40s} ₹ {(a.ret8.mean()-b.ret8.mean())*1e6:+6,.0f} (z {z:5.2f}) periods {per}\n"
          f"  {'':40s} days tied up {a.held.mean()-b.held.mean():+5.1f} (z {zh:5.2f}) periods {perh} | picks changed/week {ch:.1f}")
e = r[(r.score >= MIN) & ~r.recent]
print("=== Every eligible dip (score 20+), 2016 - Sep 2026: the bad things on their own ===")
for nm, m in [("none of the three", e.nbad == 0), ("debt/equity > 1.5", e.bad_de), ("P/E > 2x sector", e.bad_pe), ("loss-making", e.bad_loss), ("any bad thing", e.nbad > 0)]:
    kpi(f"{nm} ({m.mean():.0%} of dips)", e[m])
base = sl(r)
L = {"P1 -10 points per bad thing": sl(r, key="s_p1"), "P2 -5 points per bad thing": sl(r, key="s_p2"),
     "P3 skip any bad thing": sl(r[r.nbad == 0]), "P4 skip loss-making only": sl(r[~r.bad_loss])}
print("\n=== Shortlist top 15, Apr 2016 - Sep 2026 ===")
kpi("Now", base)
for k, v in L.items(): kpi(k, v)
print("\n=== Change vs now (periods 16-17, 2018, 19-20, 21-22, 23-24, 25-26) ===")
for k, v in L.items(): judge(k, v, base)
