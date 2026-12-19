"""Phase 4: how often does the March 2027 verdict rule pick the truly better list? (report only)

    python -m research.phase4_power [rows_R_new.pkl trees_D.pkl ret85]
Rules and method: research/prereg/phase4_verdict_power.yaml.
"""
import sys

import numpy as np
import pandas as pd

from research import harness as h
from research.paths import data

WINDOWS = [5, 10, 20, 40]
N_NULL = 2000


def weekly(picks, ret):
    g = picks.groupby("date")
    return pd.DataFrame({"rs": g[ret].mean(), "deep": g[ret].apply(lambda x: (x < h.DEEP).sum()),
                         "n": g[ret].size()})


def rule_outcomes(A, B, w, hist_q10=None):
    """A, B: weekly frames on the same dates. Returns {rule: share of consecutive w-week windows that pick A}."""
    n = len(A)
    out = {k: [] for k in ["R1", "R2", "R3", "R4"]}
    a_rs, b_rs = A["rs"].to_numpy(), B["rs"].to_numpy()
    a_dp, b_dp = A["deep"].to_numpy(), B["deep"].to_numpy()
    a_n, b_n = A["n"].to_numpy(), B["n"].to_numpy()
    for s in range(0, n - w + 1):
        sl = slice(s, s + w)
        ra = (a_rs[sl] * a_n[sl]).sum() / a_n[sl].sum()
        rb = (b_rs[sl] * b_n[sl]).sum() / b_n[sl].sum()
        da = a_dp[sl].sum() / a_n[sl].sum()
        db = b_dp[sl].sum() / b_n[sl].sum()
        d = a_rs[sl] - b_rs[sl]
        t = d.mean() / (d.std(ddof=1) / np.sqrt(w)) if d.std(ddof=1) > 0 else 0
        out["R1"].append(ra > rb and da < db)
        out["R2"].append(ra > rb and da <= db)
        out["R3"].append(d.mean() > 0 and t > 1.0)
        out["R4"].append(hist_q10 is None or d.mean() > hist_q10)
    return {k: float(np.mean(v)) for k, v in out.items()}


def main(rows_name="rows_R_new.pkl", trees_name="trees_D.pkl", ret="ret85"):
    rows = pd.read_pickle(data(rows_name)).rename(columns={"live": "score_live"})
    if "score" not in rows:
        rows["score"] = rows["score_live"]
    trees = pd.read_pickle(data(trees_name))
    A = weekly(h.top_n(trees, "t"), ret)
    B = weekly(h.live_picks(rows), ret)
    common = A.index.intersection(B.index)
    A, B = A.loc[common], B.loc[common]
    print(f"{len(common)} weeks; over all of them A (trees) ₹{(A.rs * A.n).sum() / A.n.sum() * 1e6:,.0f} vs "
          f"B (live) ₹{(B.rs * B.n).sum() / B.n.sum() * 1e6:,.0f} per 100 trades")
    rng = np.random.default_rng(11)
    res = []
    for w in WINDOWS:
        # history's own spread of w-week window differences: R4's bar is its bottom 10%
        d = (A["rs"] - B["rs"]).rolling(w).mean().dropna()
        q10 = float(np.percentile(d, 10))
        power = rule_outcomes(A, B, w, q10)
        fa = {k: [] for k in power}
        for _ in range(N_NULL // 20):
            swap = rng.random(len(A)) < 0.5
            m = np.repeat(swap[:, None], A.shape[1], axis=1)
            A0 = A.where(~m, B)
            B0 = B.where(~m, A)
            # null for R4: the "nothing broke" bar is fixed from history; a broken list has no edge (mean 0)
            r = rule_outcomes(A0, B0, w, q10)
            for k in r:
                fa[k].append(r[k])
        res.append({"weeks": w, "trades per list": w * 15, **{f"{k} picks trees": power[k] for k in power},
                    **{f"{k} false alarm": float(np.mean(fa[k])) for k in fa}, "R4 bar ₹/100": q10 * 1e6})
    t = pd.DataFrame(res)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    t.to_csv(data("phase4_power.csv"), index=False)
    return t


if __name__ == "__main__":
    main(*sys.argv[1:])
