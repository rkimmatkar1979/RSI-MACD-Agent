"""Training inputs rebuilt with the live code (ml/dip_rank.build_inputs): per date, members only, 1 year of bars."""
import os, pickle, sys
PROJECT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, PROJECT); os.chdir(PROJECT)
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
_P = _E = _R = None

def _init():
    global _P, _E, _R
    _P = pickle.load(open(S + r"\prices_long.pkl", "rb"))
    _E = pickle.load(open(S + r"\earn_dates.pkl", "rb"))
    _R = pd.read_csv(S + r"\long_rows.csv", parse_dates=["date"])

def one(D):
    from ml import dip_rank as dr
    rows = _R[_R["date"] == D]
    frames = {t: _P[t].loc[:D].tail(252) for t in rows["ticker"]}
    snap = rows.rename(columns={"score": "live"})
    out = dr.build_inputs(snap, frames, {t: _E.get(t) for t in rows["ticker"]})
    out["date"] = D
    return out

if __name__ == "__main__":
    _init()
    dates = sorted(_R["date"].unique())
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        parts = list(ex.map(one, dates, chunksize=4))
    r = pd.concat(parts, ignore_index=True)
    r.to_pickle(S + r"\rank_rows_live2.pkl")
    print(r.shape, r[["off90", "rsi14", "breadth200", "res_react"]].isna().mean().round(4).to_dict())
