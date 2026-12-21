"""'What to expect' table (19 Dec 2026): how past Shortlist picks (today's rules incl. the -10 bad-fundamentals
points, Apr 2016 - Sep 2026) turned out, by Score band and market state (weak week = under 40% of stocks above
their 200-day average). Exit as always: +8% within 63 sessions, else day 63."""
import os, sys, json
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); sys.path.insert(0, S)
src = open(os.path.join(S, "five_ideas.py"), encoding="utf-8").read()
exec(src[:src.index('print(f"coverage')])
import numpy as np, pandas as pd
b = sl("base").copy()
b["weak"] = b["breadth200"] < 0.40
b["band"] = pd.cut(b["base"], [-100, 40, 50, 60, 70, 200], right=False, labels=["under 40", "40-49", "50-59", "60-69", "70+"])
def stats(g):
    if len(g) == 0:
        return {"n": 0}
    hit = g[g.hit8 == 1]
    return {"n": int(len(g)), "hit": round(float(g.hit8.mean()), 3), "median_days": int(hit.days8.median()) if len(hit) else None,
            "within_20": round(float(((g.hit8 == 1) & (g.days8 <= 20)).mean()), 3),
            "deep": round(float((g.ret8 < -0.15).mean()), 3), "avg_loss_if_missed": round(float(g.loc[g.hit8 != 1, "ret8"].mean()), 3),
            "rs100": int(round(g.ret8.mean() * 1e6))}
out = {"all": stats(b), "weak": stats(b[b.weak]), "normal": stats(b[~b.weak]), "bands": {}}
for band, g in b.groupby("band", observed=True):
    out["bands"][str(band)] = {"all": stats(g), "normal": stats(g[~g.weak]), "weak": stats(g[g.weak])}
print(json.dumps(out, indent=1))
json.dump({**out, "source": "Shortlist picks Apr 2016 - Sep 2026, today's rules (incl. -10 per bad fundamental); "
           "exit +8% within 63 sessions else day 63; 0.45% costs", "made": "2026-12-19"},
          open("expectations.json", "w"), indent=1)
