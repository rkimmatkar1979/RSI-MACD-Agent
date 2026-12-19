"""Phase 2 prices: Yahoo for every company Yahoo has, NSE bhavcopy (split/bonus adjusted) for past members Yahoo
lost (merged / delisted). Also compares Yahoo with NSE for every company both have.

    python -m research.pipeline.prices_v2
Writes <DATA>/prices_all_v2.pkl, <DATA>/nse_built.csv, <DATA>/yahoo_vs_nse_gaps.csv, <DATA>/yahoo_vs_nse_summary.csv
"""
import pickle

import numpy as np
import pandas as pd

from research.paths import data
from research.pipeline.nse_prices import adjusted, load_bhav, raw_series, renames, symbol_chain

GAP = 0.02
BROKEN_GAPS = 100       # a Yahoo series with this many >2% disagreements is replaced by NSE's


def patch_yahoo(y, n, nse_days):
    """Yahoo bars with Open = High = Low = Close: dropped on NSE holidays (Yahoo's filler), replaced by NSE's bar
    (scaled to Yahoo's price level on the previous common day) when NSE traded the stock that day."""
    flat = (y["Open"] == y["High"]) & (y["High"] == y["Low"]) & (y["Low"] == y["Close"])
    if not flat.any():
        return y, 0, 0
    y = y.astype(float)
    holiday = flat & ~y.index.isin(nse_days)
    y = y[~holiday]
    fixed = 0
    for d in y.index[flat.reindex(y.index, fill_value=False)]:
        if n is None or d not in n.index:
            continue
        prev = [x for x in y.index[y.index < d] if x in n.index]
        if not prev:
            continue
        k = y.at[prev[-1], "Close"] / n.at[prev[-1], "Close"]
        for c in ["Open", "High", "Low", "Close"]:
            y.at[d, c] = n.at[d, c] * k
        y.at[d, "Volume"] = n.at[d, "Volume"] / k
        fixed += 1
    return y, int(holiday.sum()), fixed


def members():
    mine = pd.read_csv(data("pit_long.csv"))
    n5 = pd.read_csv(data("pit_data", "broad_intervals_NIFTY500.csv"))
    m = pd.concat([mine[["current_symbol", "symbol_at_entry"]], n5[["current_symbol", "symbol_at_entry"]]])
    return m.groupby("current_symbol")["symbol_at_entry"].agg(set).to_dict()


def main():
    yahoo = pickle.load(open(data("prices_long.pkl"), "rb"))
    yahoo.update({k: v for k, v in pickle.load(open(data("prices_500.pkl"), "rb")).items() if k not in yahoo})
    bh = load_bhav()
    rn = renames()
    comp = members()
    built, info = {}, []
    for cur, entries in sorted(comp.items()):
        if cur + ".NS" in yahoo:
            continue
        syms = set()
        for s in {cur, *entries}:
            syms |= symbol_chain(s, rn)
        g = raw_series(bh, syms)
        df, ev = adjusted(g)
        if len(df) >= 60:
            built[cur + ".NS"] = df
        info.append({"company": cur, "symbols": " ".join(sorted(syms)), "days": len(df),
                     "first": df.index.min() if len(df) else None, "last": df.index.max() if len(df) else None,
                     "adjustments": "; ".join(f"{d.date()} x{r}" for d, r in ev)})
    pd.DataFrame(info).to_csv(data("nse_built.csv"), index=False)
    print(f"rebuilt from NSE: {len(built)} of {len(info)} companies Yahoo doesn't have")

    # Yahoo vs NSE: daily returns on common days (before patching), then patch Yahoo
    nse_days = set(bh["date"].unique())
    gaps, summ = [], []
    patched, dropped, fixed_n, replaced = {}, 0, 0, []
    for t, y in yahoo.items():
        sym = t[:-3]
        g = raw_series(bh, symbol_chain(sym, rn))
        n = adjusted(g)[0] if not g.empty else None
        py, a, b = patch_yahoo(y, n, nse_days)
        patched[t], dropped, fixed_n = py, dropped + a, fixed_n + b
        if g.empty:
            continue
        j = pd.concat([y["Close"].rename("y"), n["Close"].rename("n")], axis=1, join="inner").dropna()
        j = j[j.index >= "2014-07-01"]
        if len(j) < 60:
            continue
        ry, rnse = j["y"].pct_change(), j["n"].pct_change()
        d = (ry - rnse).abs()
        bad = d[d > GAP]
        for day, v in bad.items():
            gaps.append({"ticker": t, "date": day.date(), "yahoo_ret": round(ry[day], 4), "nse_ret": round(rnse[day], 4),
                         "diff": round(v, 4)})
        if len(bad) >= BROKEN_GAPS:
            patched[t] = n[n.index >= y.index[0]]
            replaced.append(t)
        ratio = j["y"] / j["n"]
        summ.append({"ticker": t, "days": len(j), "gaps_over_2pct": len(bad),
                     "yahoo_vs_nse_drift_pct_per_year": round((np.log(ratio.iloc[-1] / ratio.iloc[0]) /
                                                              (len(j) / 248)) * -100, 2)})
    G = pd.DataFrame(gaps).sort_values("diff", ascending=False)
    S = pd.DataFrame(summ)
    G.to_csv(data("yahoo_vs_nse_gaps.csv"), index=False)
    S.to_csv(data("yahoo_vs_nse_summary.csv"), index=False)
    print(f"compared {len(S)} companies, {S['days'].sum():,} stock-days; days with returns >2% apart: {len(G):,} "
          f"({len(G) / S['days'].sum():.3%}) in {S[S.gaps_over_2pct > 0].shape[0]} companies")
    print("median dividend drift (Yahoo back-adjustment), % a year:", S["yahoo_vs_nse_drift_pct_per_year"].median())
    print(f"Yahoo patch: {dropped:,} holiday filler bars dropped, {fixed_n:,} lost bars replaced by NSE's; "
          f"series replaced by NSE (>= {BROKEN_GAPS} disagreements): {replaced}")
    all_p = dict(patched)
    all_p.update(built)
    pickle.dump(all_p, open(data("prices_all_v2.pkl"), "wb"))
    print("prices_all_v2:", len(all_p), "companies")


if __name__ == "__main__":
    main()
