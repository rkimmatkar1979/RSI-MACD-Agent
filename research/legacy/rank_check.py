"""Same-day check (19 Dec 2026, information): on each date, do Shortlist ranks 1-5 beat 6-10 and 11-15? Current rules incl.
-10 bad-fundamentals points. Same for trees + surprise. Periods as usual."""
import os, sys
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
src = open(os.path.join(S, "five_ideas.py"), encoding="utf-8").read()
exec(src[:src.index('print(f"coverage')])
import numpy as np, pandas as pd
def ranks(g):
    g = g.copy(); g["rk"] = g.groupby("date").cumcount() + 1
    g["grp3"] = np.select([g.rk <= 5, g.rk <= 10], ["1-5", "6-10"], "11-15"); return g
b = ranks(sl("base")); b["weak"] = b.breadth200 < 0.40
tp = pd.read_pickle(S + r"\pool_trees_eps_wf.pkl").drop(columns=["breadth200"], errors="ignore").merge(pool[["date", "ticker", "breadth200"]], on=["date", "ticker"])
tg = tp.sort_values(["date", "t"], ascending=[True, False], kind="stable")
tg = ranks(tg[tg.groupby(["date", "sector"]).cumcount() < 3].groupby("date").head(15)); tg["weak"] = tg.breadth200 < 0.40
for nm, g in [("Shortlist (current Score)", b), ("Trees + surprise (2018+)", tg)]:
    print(f"\n{nm}: ₹ per 100 trades (winners, deep losers)")
    for lab, m in [("all weeks", slice(None)), ("normal weeks", ~g.weak), ("weak weeks", g.weak)]:
        x = g[m] if not isinstance(m, slice) else g
        print(f"  {lab:13s}", " | ".join(f"ranks {k}: ₹{x[x.grp3 == k].ret8.mean()*1e6:7,.0f} ({x[x.grp3 == k].hit8.mean()*100:.0f}, {(x[x.grp3 == k].ret8 < -.15).mean()*100:.1f})" for k in ["1-5", "6-10", "11-15"]))
    per = []
    for n, p, q in PER:
        y = g[(g.date >= p) & (g.date <= q)]
        if len(y): per.append(f"{n}: {y[y.grp3 == '1-5'].ret8.mean()*1e6 - y[y.grp3 == '11-15'].ret8.mean()*1e6:+,.0f}")
    print("  top 5 minus ranks 11-15 by period:", ", ".join(per))
