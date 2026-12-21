"""Pick lists and money multipliers for the portfolio tests (Phases 5 and 6)."""
import numpy as np
import pandas as pd

from research import harness as h
from research.pipeline.nse_prices import load_bhav, renames, symbol_chain


def raw_closes(rows):
    """That day's real (unadjusted) NSE close for each row, for the 'skip under ₹100' rule."""
    bh = load_bhav()
    rn = renames()
    sym2t = {}
    for t in rows["ticker"].unique():
        for s in symbol_chain(t[:-3], rn):
            sym2t.setdefault(s, t)
    b = bh[bh["symbol"].isin(sym2t) & bh["date"].isin(rows["date"].unique())][["date", "symbol", "close"]].copy()
    b["ticker"] = b["symbol"].map(sym2t)
    b = b.drop_duplicates(["date", "ticker"]).rename(columns={"close": "raw_close"})
    return rows.merge(b[["date", "ticker", "raw_close"]], on=["date", "ticker"], how="left")["raw_close"].to_numpy()


def add_rule_columns(rows, prices):
    rows = rows.copy()
    first = {t: df.index[0] for t, df in prices.items()}
    rows["recent"] = [(D - first[t]).days < 730 and first[t] > pd.Timestamp("2014-07-01")
                      for t, D in zip(rows["ticker"], rows["date"])]
    rows["raw_close"] = raw_closes(rows)
    rows["weak"] = rows["breadth200"] < h.WEAK_BREADTH
    return rows


def shortlist(rows, n=15):
    """The app's Shortlist rules (minus the -10 fundamentals points, not in the test table)."""
    g = rows[(rows["score"] >= 20) & ~rows["recent"] & ~(rows["raw_close"] < 100) & (rows["date"] >= h.START)]
    g = g.sort_values(["date", "score"], ascending=[True, False], kind="stable")
    g = g[g.groupby(["date", "sector"]).cumcount() < 3]
    return g.groupby("date").head(n)


def trees_top(trees, n=15):
    return h.top_n(trees, "t", n=n)


def with_mult(picks, mult):
    p = picks.copy()
    p["mult"] = mult(p) if callable(mult) else mult
    return p


def weak_split(list_normal, list_weak, weak_dates, m_normal=1.0, m_weak=2.0):
    """Normal weeks: list_normal at m_normal. Weak weeks: list_weak at m_weak."""
    a = list_normal[~list_normal["date"].isin(weak_dates)].assign(mult=m_normal)
    b = list_weak[list_weak["date"].isin(weak_dates)].assign(mult=m_weak)
    return pd.concat([a, b], ignore_index=True)


def week_quality(trees):
    """Average trees + surprise prediction across each date's whole dip pool."""
    return trees.groupby("date")["t"].mean()


def week_quality_mult(wq):
    """0.5x / 1x / 2x by thirds; each year's cut points from earlier years' week quality only (else 1x)."""
    out = pd.Series(1.0, index=wq.index)
    for yr in sorted(set(wq.index.year)):
        past = wq[wq.index.year < yr]
        if len(past) < 20:
            continue
        lo, hi = np.percentile(past, [100 / 3, 200 / 3])
        cur = wq[wq.index.year == yr]
        out[cur.index] = np.where(cur <= lo, 0.5, np.where(cur > hi, 2.0, 1.0))
    return out
