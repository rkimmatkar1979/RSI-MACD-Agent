"""Phase 3: trees + surprise (learned on the 250 only) vs the live score on Nifty 500 stocks outside the 250.
Rules: research/prereg/phase3_holdout_nifty500.yaml.

    python -m research.phase3_run
Needs rows_extras.pkl (research.pipeline.build_rows --universe extras) and rows_R_new.pkl.
"""
import pandas as pd

from research import harness as h
from research.paths import data
from research.pipeline.walkforward import trees_holdout


def main():
    mine = h.load_rows("rows_R_new.pkl")
    ex = h.load_rows("rows_extras.pkl")
    mk = mine.groupby("date")[["mkt20", "mkt_vol20", "breadth200"]].first()
    ex = ex.drop(columns=["mkt20", "mkt_vol20", "breadth200"]).merge(mk, left_on="date", right_index=True, how="left")
    pred = trees_holdout(mine, ex)
    pred.to_pickle(data("phase3_extras_pool.pkl"))
    live = h.live_picks(ex)
    tp = h.top_n(pred, "t")
    ex_t = ex.merge(pred[["date", "ticker", "t"]], on=["date", "ticker"], how="left")
    a = h.evaluate(live, "Live score (extras)", rows=ex, rank_col="score", out=h.OUT_85)
    b = h.evaluate(tp, "Trees + surprise (extras)", base=live, rows=ex_t, rank_col="t", out=h.OUT_85)
    print(f"extras: {ex['ticker'].nunique()} companies, {len(ex):,} rows, dip pool 2018+ {len(pred):,}")
    print(h.table([a, b]))
    pd.DataFrame([a, b]).to_csv(data("phase3_table.csv"), index=False)


if __name__ == "__main__":
    main()
