"""Five new ideas (rules locked 18 Dec 2026, before running). Exit unchanged: buy next open, +8% within 63
sessions else day 63, 0.45% costs. Base = today's Shortlist rules on the 250: plain score >= 20, no listings
under 2 years, under-Rs 100 actual price skipped, -10 per bad fundamental (debt/equity > 1.5 non-fin, P/E > 2x
sector median, loss), max 3 per sector, top 15. Each idea = +10 points (re-orders only; eligibility unchanged).
 1 FAST FALL: dip >= 8% below 90-day high reached within 10 trading days of that high.
 2 DIVIDEND: yield >= 2% (latest yearly payout% x EPS / price, usable 75 days after year end).
 3 SIZE / GOVERNMENT: direction chosen on 2016-18 dips only (Nifty 100 vs Midcap 150; PSU vs private), then judged
   on 2019 - Sep 2026 only.
 4 CASH-RICH: non-financial, borrowings <= 10% of equity AND investments >= borrowings (latest yearly).
 5 MARCH: a "when" idea, so not points: 2x money on March buy dates. Judged as March dates vs other dates, each year.
Pass bar: +Rs 2,000 per 100 trades, z >= 3.05, better in every period, deep losers (< -15%) not up."""
import os, sys
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
src = open(os.path.join(S, "fund_top10.py"), encoding="utf-8").read()
exec(src[:src.index('print("coverage')])
import numpy as np, pandas as pd
fin = r["sector"].isin(["Banking", "Financial Services"])
PER = [("2016-17", "2016-01-01", "2017-12-31")] + [(n, max(p, "2018-01-01"), q) for n, p, q in PERIODS]
# --- current Score (with the bad-fundamentals points) ---
nbad = ((~fin) & (r["de"] > 1.5)).astype(int) + (r["pe"] > 2 * r["pe_sec_med"]).astype(int) + (r["loss"] == True).astype(int)
r["base"] = r["score"] - 10 * nbad
r["cheap"] = r["real_price"] < 100
# --- extra yearly facts: dividend payout, borrowings, investments ---
rows = []
for sym, b in sc.items():
    if not b: continue
    pl, bs = b[2].get("profit-loss"), b[2].get("balance-sheet")
    if pl is None or bs is None: continue
    for y in [c for c in pl.index if re.match(r"^[A-Z][a-z]{2} \d{4}$", c)]:
        avail = pd.Timestamp(pd.to_datetime(y, format="%b %Y") + pd.offsets.MonthEnd(0)) + pd.Timedelta(days=75)
        eq = bs.at[y, "Equity Capital"] + bs.at[y, "Reserves"] if y in bs.index and "Reserves" in bs else np.nan
        bor = bs.at[y, "Borrowings"] if y in bs.index and "Borrowings" in bs else np.nan
        inv = bs.at[y, "Investments"] if y in bs.index and "Investments" in bs else np.nan
        pay = pl.at[y, "Dividend Payout %"] if "Dividend Payout %" in pl else np.nan
        rows.append((sym, avail, pay, eq, bor, inv))
x = pd.DataFrame(rows, columns=["sym", "avail2", "payout", "eq", "bor", "inv"]).sort_values("avail2")
x["sym"] = x["sym"].astype(object); x["avail2"] = pd.to_datetime(x["avail2"]).astype(r["date"].dtype)
r = pd.merge_asof(r.sort_values("date"), x, left_on="date", right_on="avail2", by="sym", direction="backward").sort_values(["date", "ticker"]).reset_index(drop=True)
old = (r["date"] - r["avail2"]).dt.days > 500
r.loc[old, ["payout", "eq", "bor", "inv"]] = np.nan
fin = r["sector"].isin(["Banking", "Financial Services"])
r["yield"] = np.where(r["eps_cur"] > 0, r["payout"].fillna(0) / 100 * r["eps_cur"] / r["adj_close"], np.nan)
PSU = set("BANKBARODA BANKINDIA CANBK CENTRALBK IDBI INDIANB IOB MAHABANK PNB SBIN UCOBANK UNIONBANK BDL BEL BEML BHEL BPCL "
          "COALINDIA COCHINSHIP CONCOR ENGINERSIN FACT GAIL GICRE HAL HINDCOPPER HINDPETRO HUDCO IOC IRCTC IREDA IRFC ITI KIOCL "
          "LICI MAZDOCK MMTC MRPL NATIONALUM NBCC NHPC NIACL NLCINDIA NMDC NTPC NTPCGREEN OIL ONGC PFC POWERGRID RECLTD RVNL "
          "SAIL SJVN".split())
r["fast"] = (r["off90"] >= 0.08) & (r["days_since_90h"] <= 10)
r["slow"] = (r["off90"] >= 0.08) & (r["days_since_90h"] >= 40)
r["divy"] = r["yield"] >= 0.02
r["big"] = r["grp"] == "N100"
r["psu"] = r["sym"].isin(PSU)
r["cash"] = (~fin) & (r["bor"] <= 0.1 * r["eq"]) & (r["inv"] >= r["bor"]) & (r["eq"] > 0)
r = r[r["date"] >= "2016-01-01"].copy()
r["held"] = np.where(r["hit8"] == 1, r["days8"], 63)
pool = r[(r.score >= MIN) & ~r.recent & ~r.cheap]

def sl(key, rr=pool, n=15):
    g = rr.sort_values(["date", key, "score"], ascending=[True, False, False], kind="stable")
    return g[g.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(n)

def kpi(nm, a):
    print(f"  {nm:44s} ₹/100 {a.ret8.mean()*1e6:7,.0f} | winners {a.hit8.mean()*100:4.1f} | deep {(a.ret8<-.15).mean()*100:4.1f} | days tied up {a.held.mean():4.1f} | n {len(a):6,}")

def judge(nm, a, b, start=None):
    if start: a, b = a[a.date >= start], b[b.date >= start]
    d = (a.groupby("date")["ret8"].mean() - b.groupby("date")["ret8"].mean()).dropna() * 1e4
    per = [round(d[(d.index >= p) & (d.index <= q)].mean()) for _, p, q in PER if not start or q >= start]
    lift = (a.ret8.mean() - b.ret8.mean()) * 1e6; z = block_boot(d)[3]
    da, db = (a.ret8 < -.15).mean() * 100, (b.ret8 < -.15).mean() * 100
    ok = lift >= 2000 and z >= 3.05 and min(per) > 0 and da <= db + 0.05
    print(f"  {nm:44s} {lift:+7,.0f} (z {z:5.2f}) periods {per} | deep {da:4.1f} vs {db:4.1f} | days {a.held.mean()-b.held.mean():+4.1f} | PASS {ok}")
    return lift, z, ok

print(f"coverage: yield known {pool['yield'].notna().mean():.0%}, cash test known {(pool.bor.notna() | fin.reindex(pool.index)).mean():.0%}")
print("\n=== Among all eligible dips (score 20+), Apr 2016 - Sep 2026 ===")
for nm, m in [("fast fall (8%+ in <=10 days)", pool.fast), ("slow slide (8%+, high 40+ days ago)", pool.slow), ("other", ~pool.fast & ~pool.slow),
              ("dividend yield 2%+", pool.divy), ("yield under 2%", ~pool.divy),
              ("Nifty 100", pool.big), ("Midcap 150", ~pool.big), ("government (PSU)", pool.psu), ("private", ~pool.psu),
              ("cash-rich (non-fin)", pool.cash), ("other non-fin", ~pool.cash & ~fin.reindex(pool.index))]:
    kpi(f"{nm} ({m.mean():.0%})", pool[m])

base = sl("base")
print("\n=== Shortlist top 15 ===")
kpi("Now (current Score)", base)
res = {}
for nm, col in [("1 fast fall +10", "fast"), ("2 dividend 2%+ +10", "divy"), ("4 cash-rich +10", "cash")]:
    pool[f"s_{col}"] = pool["base"] + 10 * pool[col]; a = sl(f"s_{col}"); kpi(nm, a); res[col] = a
print("\n=== Idea 3: direction from 2016-18 dips only ===")
early = pool[pool.date <= "2018-12-31"]
for col, a_nm, b_nm in [("big", "Nifty 100", "Midcap 150"), ("psu", "PSU", "private")]:
    ya, yb = early[early[col]].ret8.mean() * 1e6, early[~early[col]].ret8.mean() * 1e6
    sign = 1 if ya > yb else -1
    print(f"  2016-18: {a_nm} ₹{ya:,.0f} vs {b_nm} ₹{yb:,.0f} -> favour {a_nm if sign > 0 else b_nm}")
    pool[f"s_{col}"] = pool["base"] + 10 * sign * (pool[col].astype(int) * 2 - 1) / 2 + 5 * (sign < 0)
    res[col] = sl(f"s_{col}")
print("\n=== Change vs now (periods 2016-17, 2018, 19-20, 21-22, 23-24, 25-26) ===")
for nm, col in [("1 fast fall +10", "fast"), ("2 dividend 2%+ +10", "divy"), ("4 cash-rich +10", "cash")]:
    judge(nm, res[col], base)
print("  -- idea 3 judged on 2019 - Sep 2026 only (direction picked on 2016-18) --")
for nm, col in [("3a size", "big"), ("3b government / private", "psu")]:
    judge(nm, res[col], base, start="2019-01-01")

print("\n=== Idea 5: March buy dates vs the rest (Shortlist, ₹ per 100 trades) ===")
by = base.assign(yr=base.date.dt.year, mar=base.date.dt.month == 3)
t = by.groupby(["yr", "mar"])["ret8"].mean().unstack() * 1e6
print(t.round(0).to_string())
print("  March better in", int((t[True] > t[False]).sum()), "of", int(t[True].notna().sum()), "years")
d = by.groupby("date")["ret8"].mean()
extra = d[d.index.month == 3]   # 2x money on March dates = one more ₹10,000 per pick on those dates
print(f"  2x in March adds ₹{extra.sum()*15*10000:,.0f} over the whole period; per extra ₹10,000: ₹{extra.mean()*1e4:,.0f} vs all dates ₹{d.mean()*1e4:,.0f}")
print("  month by month (₹ per 100 trades):", {m: round(v) for m, v in (base.groupby(base.date.dt.month)["ret8"].mean() * 1e6).items()})
