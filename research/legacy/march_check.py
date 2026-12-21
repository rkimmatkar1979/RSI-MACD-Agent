"""Checks on the March result (decided after seeing it - checks, not new rules): is it just the weak-market weeks
(under 40% of stocks above their 200-day average, already 2x in the app)? Same on trees + surprise picks; luck check
on yearly differences; month-by-month on all dips."""
import os, sys
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
src = open(os.path.join(S, "five_ideas.py"), encoding="utf-8").read()
exec(src[:src.index('print(f"coverage')])
import numpy as np, pandas as pd
base = sl("base")
br = r.groupby("date")["breadth200"].first()
def show(nm, picks):
    d = picks.groupby("date")["ret8"].mean() * 1e6
    w = br.reindex(d.index) < 0.40
    m = d.index.month == 3
    print(f"\n{nm}")
    print(f"  March dates {m.sum()} ({(m & w).sum()} of them weak weeks) | weak weeks overall {w.sum()} of {len(d)}")
    for lab, mask in [("all dates", slice(None)), ("normal weeks only", ~w)]:
        dd, mm = d[mask], (d.index.month == 3)[mask] if not isinstance(mask, slice) else m
        y = pd.DataFrame({"r": dd, "mar": mm, "yr": dd.index.year})
        t = y.groupby(["yr", "mar"])["r"].mean().unstack()
        diff = (t[True] - t[False]).dropna()
        z = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        print(f"  {lab:18s}: March ₹{dd[mm].mean():,.0f} vs other ₹{dd[~mm].mean():,.0f} per 100 trades | March better in {int((diff>0).sum())} of {len(diff)} years | yearly z {z:.2f}")
        print(f"  {'':18s}  by year (March - other): {dict((int(k), int(round(v))) for k, v in diff.items())}")
    print("  month by month, normal weeks only:", {k: int(round(v)) for k, v in d[~w].groupby(d[~w].index.month).mean().items()})
show("Shortlist (current Score)", base)
tp = pd.read_pickle(S + r"\pool_trees_eps_wf.pkl")
tp = tp[tp.ticker.isin(set(pool.ticker))]
tp = tp.merge(pool[["date", "ticker"]], on=["date", "ticker"])        # same eligible stocks
tg = tp.sort_values(["date", "t"], ascending=[True, False], kind="stable")
tg = tg[tg.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(15)
show("Trees + surprise (2018+)", tg)
alld = r[r.off90 >= 0.08]
dm = alld.groupby("date")["ret8"].mean() * 1e6; w = br.reindex(dm.index) < 0.40
print("\nAll dips 8%+, normal weeks, by month:", {k: int(round(v)) for k, v in dm[~w].groupby(dm[~w].index.month).mean().items()})
