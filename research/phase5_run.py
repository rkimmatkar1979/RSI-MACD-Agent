"""Phase 5 (policies a-d) and Phase 6a (e, g, h) in the ₹10 lakh simulator.

    python -m research.phase5_run           # a-d + benchmarks
    python -m research.phase5_run --phase6  # adds e (week-quality sizing) and references g, h
"""
import sys

import pandas as pd

from research import harness as h
from research import policies as pol
from research.paths import data
from research.portfolio import benchmarks, load_prices, simulate


def yearly(eq):
    y = eq.groupby(eq.index.year).last()
    start = eq.iloc[0]
    prev = pd.concat([pd.Series([start], index=[y.index[0] - 1]), y]).shift(1).dropna()
    return ((y / prev.reindex(y.index)) - 1) * 100


def main(phase6=False):
    prices = load_prices()
    rows = pol.add_rule_columns(h.load_rows("rows_R_new.pkl"), prices)
    trees = pd.read_pickle(data("trees_D.pkl"))
    weak_dates = set(rows.loc[rows["weak"], "date"])
    sl15, sl10 = pol.shortlist(rows, 15), pol.shortlist(rows, 10)
    tr15, tr10 = pol.trees_top(trees, 15), pol.trees_top(trees, 10)
    P = {
        "a Shortlist 1x": pol.with_mult(sl15, 1.0),
        "b Shortlist, 2x weak weeks": pol.weak_split(sl15, sl15, weak_dates),
        "c trees top10 normal / top15 2x weak": pol.weak_split(tr10, tr15, weak_dates),
        "d Shortlist top10 normal / top15 2x weak": pol.weak_split(sl10, sl15, weak_dates),
    }
    if phase6:
        wq = pol.week_quality(trees)
        m = pol.week_quality_mult(wq)
        P["e trees top15, week-quality 0.5/1/2x"] = tr15.assign(mult=tr15["date"].map(m).fillna(1.0))
        P["g trees top15 1x"] = pol.with_mult(tr15, 1.0)
        P["h trees top15, 2x weak weeks"] = pol.weak_split(tr15, tr15, weak_dates)
        # ₹ per 100 trades by week-quality third (each year's own earlier-years cut points)
        t = tr15.assign(third=tr15["date"].map(m))
        print("trees top 15, ₹ per 100 trades by week quality (0.5 = bottom third, 2 = top third):")
        for k, g in t.groupby("third"):
            print(f"  {k}x weeks: {g['date'].nunique()} weeks, ₹{g['ret85'].mean() * 1e6:,.0f}, "
                  f"deep/100 {(g['ret85'] < h.DEEP).mean() * 100:.1f}")
    res, years = [], {}
    for name, picks in P.items():
        eq, st = simulate(picks, prices, name)
        res.append(st)
        years[name] = yearly(eq)
        print(f"{name}: XIRR {st['XIRR %']:.1f}%", flush=True)
    s, e = pd.Timestamp(res[0]["start"]), pd.Timestamp(res[0]["end"])
    for b in benchmarks(s, e):
        res.append(b)
    t = pd.DataFrame(res).set_index("policy")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.round(1).T.to_string())
    print("\nYear by year (%):")
    print(pd.DataFrame(years).round(1).to_string())
    tag = "phase6" if phase6 else "phase5"
    t.to_csv(data(f"{tag}_portfolio.csv"))
    pd.DataFrame(years).to_csv(data(f"{tag}_portfolio_years.csv"))


if __name__ == "__main__":
    main("--phase6" in sys.argv)
