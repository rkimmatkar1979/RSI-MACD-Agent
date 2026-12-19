"""One standard benchmark for every ranking test.

Input: the test table (one row per test date x stock, with the trade's result) and a ranking column.
Output, per ranking (all per 100 trades of ₹10,000 unless noted):
  ₹ per 100 trades, winners /100, deep losers (< -15%) /100, median days to target,
  profit per ₹10k per 30 days held, results by period and in normal vs weak weeks,
  block-bootstrap z against the live score, per-date rank correlation (ranking vs result) in the dip pool,
  best tenth minus worst tenth (₹), and a deflated-Sharpe "chance it's real" using the ledger's count.

Trade rules (fixed, owner's rule): buy at the next session's open, sell when the High reaches the target
(+8% in the December tables; Phase 2 moves to +8.5%), else close after 63 sessions, 0.45% charges.

    python -m research.harness            # reproduces the two baselines (live ≈ ₹10,834, trees ≈ ₹18,470)
"""
import math
import platform
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.paths import data

START = "2018-01-01"                  # first year every tracked model is tested on unseen data
PERIODS = [("2018", "2018-01-01", "2018-12-31"), ("2019-20", "2019-01-01", "2020-12-31"),
           ("2021-22", "2021-01-01", "2022-12-31"), ("2023-24", "2023-01-01", "2024-12-31"),
           ("2025-26", "2025-01-01", "2026-12-31")]
WEAK_BREADTH = 0.40                   # weak week = under 40% of stocks above their 200-day average
POOL_OFF90 = 0.05                     # dip pool = at least 5% below the 90-day high
BLOCK = 13                            # 13 test dates x 5 sessions = 65 sessions > the 63-session trade
DEEP = -0.15
MAX_DAYS = 63
LEDGER_FLOOR = 52                     # ideas tried before the ledger (research/prereg/LEDGER.md)
PASS_BAR = dict(rs=2000, z=3.05)      # + every period better, no rise in deep losers


# ----------------------------------------------------------------------------- loading
def load_rows(name="rank_rows_live2.pkl"):
    r = pd.read_pickle(data(name))
    if "live" in r and "score" not in r:
        r = r.rename(columns={"live": "score"})
    return r


def ledger_count():
    """Running count from LEDGER.md ('**Running count: N**'); never below the pre-ledger floor."""
    from research.paths import PREREG
    import os
    import re
    try:
        txt = open(os.path.join(PREREG, "LEDGER.md"), encoding="utf-8").read()
        m = re.search(r"Running count:\s*(\d+)", txt)
        return max(LEDGER_FLOOR, int(m.group(1))) if m else LEDGER_FLOOR
    except OSError:
        return LEDGER_FLOOR


# ----------------------------------------------------------------------------- pick lists
def top_n(rows, col, n=15, min_score=None, sector_cap=None, pool_only=False, start=START):
    """Each date's top n by `col` (ties keep row order). min_score applies to the live 'score' column."""
    g = rows[rows["date"] >= start]
    if pool_only:
        g = g[g["off90"] >= POOL_OFF90]
    if min_score is not None:
        g = g[g["score"] >= min_score]
    g = g.sort_values(["date", col], ascending=[True, False], kind="stable")
    if sector_cap:
        g = g[g.groupby(["date", "sector"]).cumcount() < sector_cap]
    return g.groupby("date").head(n)


def live_picks(rows, n=15, start=START):
    """The December baseline: live score >= 20, top 15, no sector cap (APP_DOCUMENTATION 10D)."""
    return top_n(rows, "score", n=n, min_score=20, start=start)


# ----------------------------------------------------------------------------- statistics
def block_boot(x, n=4000, seed=1, block=BLOCK):
    """Moving-block bootstrap of the mean of a per-date series. Returns mean, 2.5%, 97.5%, z."""
    x = pd.Series(x).dropna().to_numpy()
    if len(x) < block + 2:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(x) / block))
    starts = np.arange(len(x) - block + 1)
    means = np.empty(n)
    for i in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[:len(x)]
        means[i] = x[idx].mean()
    se = means.std()
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), (x.mean() / se if se else np.nan)


def _norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _norm_ppf(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def deflated_sharpe(diff, n_trials, block=BLOCK):
    """Bailey & López de Prado's deflated Sharpe ratio on a per-date difference series.

    Overlapping trades make neighbouring dates alike, so the series is first cut into non-overlapping blocks
    of `block` dates (block means). The Sharpe of those block means is compared with the best Sharpe that
    `n_trials` useless ideas would reach by luck. Returns (chance it's real, Sharpe, the luck bar, blocks).
    With n_trials = 1 this is the plain probabilistic Sharpe ratio.
    """
    x = pd.Series(diff).dropna().to_numpy()
    nb = len(x) // block
    if nb < 5:
        return np.nan, np.nan, np.nan, nb
    b = x[: nb * block].reshape(nb, block).mean(axis=1)
    sd = b.std(ddof=1)
    if not sd:
        return np.nan, np.nan, np.nan, nb
    sr = b.mean() / sd
    c = b - b.mean()
    g3 = (c ** 3).mean() / sd ** 3
    g4 = (c ** 4).mean() / sd ** 4
    gamma = 0.5772156649
    if n_trials > 1:
        emax = (1 - gamma) * _norm_ppf(1 - 1 / n_trials) + gamma * _norm_ppf(1 - 1 / (n_trials * math.e))
    else:
        emax = 0.0
    sr0 = emax * math.sqrt(1 / (nb - 1))
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    dsr = _norm_cdf((sr - sr0) * math.sqrt(nb - 1) / math.sqrt(max(den, 1e-9)))
    return dsr, sr, sr0, nb


def per_date(g, col="ret"):
    return g.groupby("date")[col].mean()


def rank_link(pool, col, ret="ret"):
    """Per-date Spearman correlation between the ranking and the result, inside the dip pool.
    z uses every 13th date (non-overlapping trades)."""
    def sp(g):
        if g[col].nunique() < 3 or g[ret].nunique() < 3:
            return np.nan
        return g[col].rank().corr(g[ret].rank())
    ic = pool.groupby("date")[[col, ret]].apply(sp).dropna()
    no = ic.iloc[::BLOCK]
    z = no.mean() / no.std() * math.sqrt(len(no)) if len(no) > 2 and no.std() else np.nan
    return ic.mean(), z


def tenths(pool, col, ret="ret"):
    """₹ per 100 trades in the best and worst tenth of the dip pool on each date, by the ranking."""
    q = pool.groupby("date")[col].rank(pct=True, method="first")
    best = pool.loc[q > 0.9, ret].mean() * 1e6
    worst = pool.loc[q <= 0.1, ret].mean() * 1e6
    return best, worst


# ----------------------------------------------------------------------------- evaluation
@dataclass
class Outcome:
    """Which result columns to use (Phase 2 adds +8.5% columns next to the +8% ones)."""
    ret: str = "ret8"
    hit: str = "hit8"
    days: str = "days8"
    label: str = "+8%"


OUT_8 = Outcome()
OUT_85 = Outcome("ret85", "hit85", "days85", "+8.5%")


def _std(g, out):
    g = g.assign(ret=g[out.ret], hit=g[out.hit].astype(float), days=g[out.days])
    g["held"] = g["days"].where(g["hit"] == 1, MAX_DAYS)
    g["weak"] = g["breadth200"] < WEAK_BREADTH
    return g


def summary(g):
    """Plain numbers for one pick list (g already standardised)."""
    return {
        "trades": len(g),
        "₹/100": g["ret"].mean() * 1e6,
        "winners/100": g["hit"].mean() * 100,
        "deep/100": (g["ret"] < DEEP).mean() * 100,
        "median days": g.loc[g["hit"] == 1, "days"].median(),
        "₹ per 10k per 30d": g["ret"].sum() * 1e4 / g["held"].sum() * 30 if g["held"].sum() else np.nan,
    }


def evaluate(picks, label, base=None, rows=None, rank_col=None, out=OUT_8, n_trials=None):
    """Full benchmark for one pick list. base = the live-score pick list to compare with;
    rows + rank_col = the full test table and ranking column for the rank-link and tenths numbers."""
    g = _std(picks, out)
    res = {"ranking": label, **summary(g)}
    for name, a, b in PERIODS:
        s = g[(g["date"] >= a) & (g["date"] <= b)]
        res[f"₹ {name}"] = s["ret"].mean() * 1e6 if len(s) else np.nan
    for wk, nm in [(False, "normal"), (True, "weak")]:
        s = g[g["weak"] == wk]
        res[f"₹ {nm} weeks"] = s["ret"].mean() * 1e6 if len(s) else np.nan
        res[f"deep/100 {nm}"] = (s["ret"] < DEEP).mean() * 100 if len(s) else np.nan
    if base is not None:
        b = _std(base, out)
        d = (per_date(g) - per_date(b)).dropna() * 1e6
        m, lo, hi, z = block_boot(d)
        res["vs live ₹/100"] = res["₹/100"] - b["ret"].mean() * 1e6
        res["vs live 95%"] = f"{lo:+,.0f} .. {hi:+,.0f}"
        res["z vs live"] = z
        per = []
        for name, a, bb in PERIODS:
            s = d[(d.index >= a) & (d.index <= bb)]
            per.append(s.mean() if len(s) else np.nan)
            res[f"vs live {name}"] = per[-1]
        res["deep vs live"] = res["deep/100"] - (b["ret"] < DEEP).mean() * 100
        nt = n_trials or ledger_count()
        dsr, sr, sr0, nb = deflated_sharpe(d / 1e6, nt)
        res["chance real (DSR)"] = dsr
        res["n_trials"] = nt
        res["PASS"] = bool(res["vs live ₹/100"] >= PASS_BAR["rs"] and z >= PASS_BAR["z"]
                           and all(p > 0 for p in per if not np.isnan(p)) and res["deep vs live"] <= 0.05)
    if rows is not None and rank_col is not None:
        pool = _std(rows[(rows["date"] >= START) & (rows["off90"] >= POOL_OFF90)].dropna(subset=[rank_col]), out)
        ic, icz = rank_link(pool, rank_col)
        best, worst = tenths(pool, rank_col)
        res["rank link"] = ic
        res["rank link z"] = icz
        res["best tenth ₹"] = best
        res["worst tenth ₹"] = worst
        res["best − worst ₹"] = best - worst
    return res


def table(results):
    """Results as a transposed text table (one column per ranking)."""
    df = pd.DataFrame(results).set_index("ranking").T

    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.2f}"
    return df.apply(lambda c: c.map(fmt)).to_string()


def versions():
    import xgboost
    return (f"python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}, "
            f"xgboost {xgboost.__version__}")


# ----------------------------------------------------------------------------- baselines
def baselines(out=OUT_8, rows=None, trees=None):
    """The two December baselines through the harness."""
    rows = load_rows() if rows is None else rows
    trees = pd.read_pickle(data("pool_trees_eps_wf.pkl")) if trees is None else trees
    live = live_picks(rows)
    tp = top_n(trees, "t", n=15)
    tr_rows = rows.merge(trees[["date", "ticker", "t"]], on=["date", "ticker"], how="left")
    r_live = evaluate(live, "Live score", rows=rows, rank_col="score", out=out)
    r_trees = evaluate(tp, "Trees + surprise", base=live, rows=tr_rows, rank_col="t", out=out)
    return [r_live, r_trees]


if __name__ == "__main__":
    res = baselines()
    print(table(res))
    print("\n" + versions())
    live, trees = res[0]["₹/100"], res[1]["₹/100"]
    ok = abs(live - 10834) < 50 and abs(trees - 18470) < 50
    print(f"\nReproduces December baselines (≈ ₹10,834 / ≈ ₹18,470): {'YES' if ok else 'NO'} "
          f"(₹{live:,.0f} / ₹{trees:,.0f})")
    sys.exit(0 if ok else 1)
