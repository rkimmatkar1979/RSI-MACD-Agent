"""Shared evaluation for the 10-year tests: picks, ₹ per 100 trades, block bootstrap, period splits."""
import numpy as np
import pandas as pd

S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
TOP, MIN = 15, 20
BLOCK = 13              # 13 test dates x 5 sessions = 65 sessions > 63-day trade length
Z_NEEDED = 2.9          # ~25 earlier ideas tried: one-sided 5% / 25 (Bonferroni)
PERIODS = [("2016-18", "2016-04-01", "2018-12-31"), ("2019-20", "2019-01-01", "2020-12-31"),
           ("2021-22", "2021-01-01", "2022-12-31"), ("2023-24", "2023-01-01", "2024-12-31"),
           ("2025-26", "2025-01-01", "2026-12-31")]


def load():
    r = pd.read_csv(S + r"\long_rows.csv", parse_dates=["date"])
    return r


def picks(r, col="score", top=TOP, min_score=MIN, mask=None):
    g = r if mask is None else r[mask]
    g = g[g["score"] >= min_score].sort_values(["date", col], ascending=[True, False])
    return g.groupby("date").head(top)


def rs100(g):
    """₹ made on 100 trades of ₹10,000."""
    return g["ret8"].mean() * 1_000_000


def summary(g):
    return {"trades": len(g), "winners /100": g["hit8"].mean() * 100, "fell -8% first /100": g["fell8_first"].mean() * 100,
            "₹ per 100 trades": rs100(g)}


def per_date(g):
    return g.groupby("date")["ret8"].mean()


def block_boot(diff, n=4000, seed=1):
    """diff: per-date series. Moving-block bootstrap of the mean (blocks of BLOCK dates)."""
    x = diff.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(x) / BLOCK))
    starts = np.arange(len(x) - BLOCK + 1)
    means = np.empty(n)
    for i in range(n):
        idx = np.concatenate([np.arange(s, s + BLOCK) for s in rng.choice(starts, k)])[:len(x)]
        means[i] = x[idx].mean()
    se = means.std()
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), (x.mean() / se if se else np.nan)


def compare(new, base, label="new vs live"):
    """new, base: pick tables. Returns ₹ difference per 100 trades, its 95% range, z, and per-period differences."""
    d = (per_date(new) - per_date(base)).dropna() * 1_000_000
    m, lo, hi, z = block_boot(d)
    per = {}
    for name, a, b in PERIODS:
        s = d[(d.index >= a) & (d.index <= b)]
        per[name] = round(s.mean()) if len(s) else None
    ok = (m >= 2000 and all(v is not None and v > 0 for v in per.values()) and z >= Z_NEEDED)
    return {"test": label, "₹ diff /100": round(m), "95% range": f"{lo:+,.0f} .. {hi:+,.0f}", "z": round(z, 2),
            **per, "PASS": ok}
