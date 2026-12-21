"""Dip rows for the extra Nifty 500 stocks, built exactly like the 250 (live score code + ml.dip_rank.build_inputs),
but scored/ranked among the extras only. Market-wide inputs are copied from the 250 rows of the same date."""
import os, pickle, sys, warnings
warnings.filterwarnings("ignore")
PROJECT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, PROJECT); os.chdir(PROJECT)
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
sys.path.insert(0, S)
import logging; logging.getLogger("streamlit").setLevel(logging.ERROR)
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import long_backtest as lb

_E = None

def _init():
    global _E
    lb._P = pickle.load(open(S + r"\prices_500.pkl", "rb"))
    n = pd.read_csv(S + r"\pit_data\broad_intervals_NIFTY500.csv", parse_dates=["start", "end"])
    mine = pd.read_csv(S + r"\pit_long.csv", parse_dates=["start", "end"])
    n["grp"] = "EXTRA"; n["tk"] = n["current_symbol"] + ".NS"
    n["_mine"] = n["current_symbol"].isin(set(mine["current_symbol"]))
    lb._M = (n, mine)
    _E = pickle.load(open(S + r"\earn_dates_500.pkl", "rb"))

def one(d):
    from ml import dip_rank as dr
    n, mine = lb._M
    mine_now = set(mine[(mine.start <= d) & (mine.end.isna() | (mine.end > d))].current_symbol)
    ex = n[~n["current_symbol"].isin(mine_now)]
    lb._M = ex
    try:
        rows = pd.DataFrame(lb.run_date(d))
    finally:
        lb._M = (n, mine)
    if rows.empty:
        return rows
    frames = {t: lb._P[t].loc[:d].tail(252) for t in rows["ticker"]}
    out = dr.build_inputs(rows.rename(columns={"score": "live"}), frames, {t: _E.get(t) for t in rows["ticker"]})
    out["date"] = d
    return out

if __name__ == "__main__":
    base = pd.read_pickle(S + r"\rank_rows_live2.pkl")
    dates = sorted(base["date"].unique())
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        parts = list(ex.map(one, dates, chunksize=4))
    r = pd.concat(parts, ignore_index=True)
    mk = base.groupby("date")[["mkt20", "mkt_vol20", "breadth200"]].first()
    r = r.drop(columns=["mkt20", "mkt_vol20", "breadth200"]).merge(mk, left_on="date", right_index=True, how="left")
    r.to_pickle(S + r"\rank_rows_extra.pkl")
    print(r.shape, "dates", r["date"].nunique(), "| dips >=5%:", int((r["off90"] >= 0.05).sum()),
          "| 250 dips:", int((base["off90"] >= 0.05).sum()))
    print("missing inputs:", r[["off90", "rsi14", "sur_last", "res_react", "score"]].isna().mean().round(3).to_dict())
