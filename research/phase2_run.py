"""Phase 2: baselines before and after the data fixes (research/prereg/phase2_data_fixes.yaml).

    python -m research.phase2_run
Needs rows_R_old.pkl, rows_R_sect.pkl, rows_R_new.pkl (research.pipeline.build_rows) and prices_all_v2.pkl.
Writes trees_D.pkl (the new standard baseline's predictions) and phase2_table.csv.
"""
import numpy as np
import pandas as pd

from research import harness as h
from research.paths import data
from research.pipeline.nse_prices import adjusted, load_bhav, raw_series, renames, symbol_chain
from research.pipeline.walkforward import trees_wf


def scenario(name, rows, out, clip, gap):
    trees = trees_wf(rows, ret=out.ret, clip_hi=clip, gap_days=gap)
    live = h.live_picks(rows)
    tp = h.top_n(trees, "t")
    tr_rows = rows.merge(trees[["date", "ticker", "t"]], on=["date", "ticker"], how="left")
    a = h.evaluate(live, f"{name} live", rows=rows, rank_col="score", out=out)
    b = h.evaluate(tp, f"{name} trees", base=live, rows=tr_rows, rank_col="t", out=out)
    return a, b, trees, live, tp


def nse_rescore(picks, bh, rn, p=0.085, cost=0.0045):
    """Same picks, result recomputed on NSE prices (split/bonus adjusted, NOT dividend adjusted)."""
    cache, res = {}, []
    for r in picks.itertuples(index=False):
        t = r.ticker
        if t not in cache:
            cache[t] = adjusted(raw_series(bh, symbol_chain(t[:-3], rn)))[0]
        df = cache[t]
        if r.date not in df.index:
            res.append(np.nan)
            continue
        i = df.index.get_loc(r.date)
        if i + 64 >= len(df):
            res.append(np.nan)
            continue
        e = df["Open"].iloc[i + 1]
        H = df["High"].iloc[i + 1:i + 64].to_numpy()
        hit = (H >= e * (1 + p)).any()
        res.append((p if hit else df["Close"].iloc[i + 63] / e - 1) - cost)
    return np.array(res)


def main():
    R_old = h.load_rows("rows_R_old.pkl")
    R_sect = h.load_rows("rows_R_sect.pkl")
    R_new = h.load_rows("rows_R_new.pkl")
    out = []
    A = scenario("A old +8%", R_old, h.OUT_8, 0.08, 100)
    B = scenario("B old +8.5%", R_old, h.OUT_85, 0.085, 100)
    C = scenario("C +sectors", R_sect, h.OUT_85, 0.085, 100)
    D = scenario("D all fixes", R_new, h.OUT_85, 0.085, 110)
    for s in (A, B, C, D):
        out += [s[0], s[1]]
    D[2].to_pickle(data("trees_D.pkl"))
    print(h.table(out))
    keep = ["ranking", "trades", "₹/100", "winners/100", "deep/100", "median days", "₹ per 10k per 30d",
            "₹ 2018", "₹ 2019-20", "₹ 2021-22", "₹ 2023-24", "₹ 2025-26", "₹ normal weeks", "₹ weak weeks",
            "rank link", "best − worst ₹", "vs live ₹/100", "z vs live", "chance real (DSR)", "PASS"]
    pd.DataFrame(out)[keep].to_csv(data("phase2_table.csv"), index=False)
    print("\nA must equal December (₹10,834 / ₹18,470):", round(A[0]["₹/100"]), round(A[1]["₹/100"]))

    # robustness: D without the companies built from NSE data (their splits are detected from prices)
    built = set(pd.read_csv(data("nse_built.csv")).query("days >= 60")["company"] + ".NS")
    keep_r = R_new[~R_new["ticker"].isin(built)]
    keep_t = D[2][~D[2]["ticker"].isin(built)]
    lv, tt = h.live_picks(keep_r), h.top_n(keep_t, "t")
    x = h.evaluate(tt, "D trees, no NSE-built", base=lv, out=h.OUT_85)
    print(f"\nD without NSE-built companies: live ₹{h._std(lv, h.OUT_85)['ret'].mean() * 1e6:,.0f}, trees "
          f"₹{x['₹/100']:,.0f}, z {x['z vs live']:.2f} (NSE-built rows: {R_new['ticker'].isin(built).mean():.1%})")

    # rows added by the fixes
    print(f"\nrows: old {len(R_old):,}, new {len(R_new):,} (+{len(R_new) - len(R_old):,} from the rebuilt companies)")
    print("sector 'Other' share: old", f"{(R_old.sector == 'Other').mean():.1%}", "new", f"{(R_new.sector == 'Other').mean():.1%}")

    # dividend effect: D's picks on NSE prices (no dividend adjustment)
    bh, rn = load_bhav(), renames()
    for label, picks in [("live", D[3]), ("trees", D[4])]:
        p = picks[picks["date"] >= h.START].copy()
        p["ret_nse"] = nse_rescore(p, bh, rn)
        ok = p["ret_nse"].notna()
        print(f"dividend check, {label} picks: Yahoo prices ₹{p.loc[ok, 'ret85'].mean() * 1e6:,.0f} vs NSE prices "
              f"₹{p.loc[ok, 'ret_nse'].mean() * 1e6:,.0f} per 100 trades ({ok.mean():.1%} of picks matched)")


if __name__ == "__main__":
    main()
