"""Phase 0 audit: what data is missing, and look-ahead leak checks. Read-only; prints a report.

    python -m research.audit.phase0_audit
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

from research.paths import data, PROJECT

sys.path.insert(0, PROJECT)
import config  # noqa: E402

P = pickle.load(open(data("prices_long.pkl"), "rb"))
M = pd.read_csv(data("pit_long.csv"), parse_dates=["start", "end"])
R = pd.read_pickle(data("rank_rows_live2.pkl"))
E = pickle.load(open(data("earn_dates.pkl"), "rb"))
END = pd.Timestamp("2026-09-03")


def h(t):
    print("\n" + "=" * 8, t, "=" * 8)


# ---------------------------------------------------------------- A. missing companies
h("A. Index members with no Yahoo prices (survivorship gap)")
M["tk"] = M["current_symbol"] + ".NS"
miss = M[~M["tk"].isin(P.keys())].copy()
miss = miss[miss["start"] <= END]
print(f"member spells: {len(M)}, companies: {M['tk'].nunique()}, with no prices: {miss['tk'].nunique()}")
days = pd.bdate_range("2016-04-01", END)
step = days[::5]


def member_days(df):
    n = 0
    for _, r in df.iterrows():
        e = r["end"] if pd.notna(r["end"]) else END
        n += ((step >= r["start"]) & (step < e)).sum()
    return n


tot = member_days(M[M["start"] <= END])
mis = member_days(miss)
print(f"member-dates on test days: {tot:,}; missing: {mis:,} ({mis / tot:.1%})")
cols = ["current_symbol", "symbol_at_entry", "grp", "start", "end"]
print(miss.sort_values("start")[cols].to_string(index=False))
miss[cols].to_csv(data("audit_missing_companies.csv"), index=False)

# ---------------------------------------------------------------- B. membership respected
h("B. Backtest rows outside the stock's index membership")
mem = M[["tk", "start", "end"]]
x = R[["date", "ticker"]].merge(mem, left_on="ticker", right_on="tk", how="left")
x["in"] = (x["start"] <= x["date"]) & (x["end"].isna() | (x["end"] > x["date"]))
ok = x.groupby(["date", "ticker"])["in"].any()
print(f"rows: {len(ok):,}; outside membership: {(~ok).sum()}")

# ---------------------------------------------------------------- C. sector map
h("C. Sector map (today's map applied to the past)")
tick = sorted(R["ticker"].unique())
nos = [t for t in tick if t not in config.SECTOR_MAP]
print(f"tickers in backtest: {len(tick)}; not in today's SECTOR_MAP (scored as 'Other'): {len(nos)}")
print("  ", nos[:40])
print("rows scored as 'Other':", f"{(R['sector'] == 'Other').mean():.1%}")

# ---------------------------------------------------------------- D. earnings dates vs BSE filings
h("D. Yahoo results dates vs BSE 'Result' filings (leak if Yahoo is EARLIER)")


def known_from(ts):
    ts = pd.Timestamp(ts)
    return ts.normalize() + pd.Timedelta(days=int(ts.hour * 60 + ts.minute >= 15 * 60 + 30))


rows = []
for f in glob.glob(data("bse", "ann_*.pkl")):
    sym = os.path.basename(f)[4:-4]
    e = E.get(sym + ".NS")
    if e is None:
        continue
    a = pd.read_pickle(f)
    a = a[a["CATEGORYNAME"].astype(str).str.strip() == "Result"]
    if a.empty:
        continue
    bt = pd.to_datetime(a["DissemDT"].fillna(a["NEWS_DT"]), errors="coerce").dropna().sort_values()
    bk = np.array(sorted({known_from(t) for t in bt}), dtype="datetime64[ns]")
    lo, hi = bt.min(), bt.max()
    for _, ev in e.dropna(subset=["surprise"]).iterrows():
        ts = pd.Timestamp(ev["ts_ist"])
        if ts < lo + pd.Timedelta(days=5) or ts > hi:
            continue
        yk = np.datetime64(known_from(ts))
        k = np.searchsorted(bk, yk)
        near = [bk[j] for j in (k - 1, k) if 0 <= j < len(bk)]
        if not near:
            continue
        d = min(((yk - b) / np.timedelta64(1, "D") for b in near), key=abs)
        rows.append((sym, ts, d))
d = pd.DataFrame(rows, columns=["sym", "ts", "yahoo_minus_bse_days"])
v = d["yahoo_minus_bse_days"]
print(f"events matched: {len(d):,} ({d['sym'].nunique()} companies)")
print(f"  same day: {(v == 0).mean():.1%} | Yahoo later: {(v > 0).mean():.1%} | Yahoo EARLIER: {(v < 0).mean():.1%} "
      f"(by 1 day {(v == -1).mean():.1%}, 2+ days {(v <= -2).mean():.1%})")
print("  Yahoo earlier, worst cases:", d[v <= -2].sort_values("yahoo_minus_bse_days").head(8).to_dict("records"))
d.to_csv(data("audit_earnings_dates.csv"), index=False)

# effect on the dip rows: rows whose surprise inputs use a result Yahoo dates earlier than BSE
early = d[v < 0][["sym", "ts"]]
print("  share of surprise events Yahoo dates early, by year:",
      d.assign(y=d.ts.dt.year, e=v < 0).groupby("y")["e"].mean().round(3).to_dict())

# ---------------------------------------------------------------- E. fundamentals lag
h("E. Fundamentals lag: yearly results assumed usable 75 days after year end")
rows = []
for f in glob.glob(data("bse", "ann_*.pkl")):
    a = pd.read_pickle(f)
    a = a[a["CATEGORYNAME"].astype(str).str.strip() == "Result"]
    t = pd.to_datetime(a["DissemDT"].fillna(a["NEWS_DT"]), errors="coerce").dropna()
    for y in range(2021, 2027):
        q4 = t[(t >= f"{y}-04-01") & (t <= f"{y}-09-30")]
        if len(q4):
            rows.append((os.path.basename(f)[4:-4], y, (q4.min() - pd.Timestamp(f"{y}-03-31")).days))
q = pd.DataFrame(rows, columns=["sym", "year", "days_after_31mar"])
print("first results filing after 31 March (days):", q["days_after_31mar"].describe()[["50%", "75%", "max"]].to_dict())
print(f"published later than day 75: {(q['days_after_31mar'] > 75).mean():.1%} of company-years "
      f"(day 60 is the legal limit)")

# ---------------------------------------------------------------- F. listing dates
h("F. Listing dates: Yahoo's first price vs NSE's listing date")
L = pd.read_csv(data("EQUITY_L.csv"))
L.columns = [c.strip() for c in L.columns]
L["listed"] = pd.to_datetime(L["DATE OF LISTING"], format="%d-%b-%Y", errors="coerce")
lst = dict(zip(L["SYMBOL"] + ".NS", L["listed"]))
rows = []
for t, df in P.items():
    if t in lst and pd.notna(lst[t]):
        rows.append((t, lst[t], df.index[0], (df.index[0] - max(lst[t], pd.Timestamp("2014-06-02"))).days))
f = pd.DataFrame(rows, columns=["ticker", "nse_listed", "yahoo_first", "gap_days"])
late = f[f["gap_days"] > 10]
print(f"companies checked: {len(f)}; Yahoo history starts >10 days after listing (or 2 Jun 2014): {len(late)}")
print(late.sort_values("gap_days", ascending=False).head(15).to_string(index=False))
# the 'skip listings under 2 years' rule uses the first Yahoo date: rows misclassified as recent
first = {t: df.index[0] for t, df in P.items()}
R2 = R[R["date"] >= "2016-04-01"]
yah = np.array([(D - first[t]).days < 730 and first[t] > pd.Timestamp("2014-07-01") for t, D in zip(R2.ticker, R2.date)])
nse = np.array([pd.notna(lst.get(t)) and (D - lst[t]).days < 730 for t, D in zip(R2.ticker, R2.date)])
print(f"rows treated as 'listed < 2 years': Yahoo rule {yah.mean():.2%}, NSE listing date {nse.mean():.2%}, "
      f"disagree {(yah != nse).mean():.2%}")
f.to_csv(data("audit_listing_dates.csv"), index=False)

# ---------------------------------------------------------------- G. training gap
h("G. Walk-forward gap: 100 calendar days vs the 64 sessions a trade can take")
idx = P["RELIANCE.NS"].index
span = pd.Series((idx[64:] - idx[:-64]).days)
print(f"calendar days spanned by 64 sessions: median {span.median():.0f}, max {span.max()}"
      f" -> gap of 100 days {'is enough' if span.max() < 100 else 'is NOT always enough'}")

# ---------------------------------------------------------------- H. dividends in Yahoo prices
h("H. Yahoo prices are dividend-adjusted (auto_adjust=True)")
print("Back-adjusting for dividends lowers past prices a little; the +8% target is measured on adjusted highs, so a"
      "\ntrade holding over an ex-dividend date looks very slightly better than reality (~1% a year). Measured in Phase 2.")
