"""
10-year point-in-time backtest of the LIVE score (unchanged code + config),
Apr 2016 - Sep 2026, every 5th trading day, real index members on each date.
Writes one row per (date, stock) with the score, its parts, dip depth and the
trade outcome (section 9 rules), for later tests (news / results).
"""
import pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")
PROJECT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, PROJECT)
import logging
logging.getLogger("streamlit").setLevel(logging.ERROR)
import numpy as np
import pandas as pd

S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
STEP, HIST, COST = 5, 252, 0.0045
_P = _M = None


def _init():
    global _P, _M
    _P = pickle.load(open(S + r"\prices_long.pkl", "rb"))
    _M = pd.read_csv(S + r"\pit_long.csv", parse_dates=["start", "end"])
    _M["tk"] = _M["current_symbol"] + ".NS"


def run_date(d):
    import config, strategy, ta_engine
    mem = _M[(_M["start"] <= d) & (_M["end"].isna() | (_M["end"] > d))]
    grp = dict(zip(mem["tk"], mem["grp"]))
    need = config.FIB_LOOKBACK_DAYS + config.MACD_SLOW
    sl = {}
    for t in grp:
        df = _P.get(t)
        if df is None:
            continue
        x = df.loc[:d]
        if len(x) >= need and x.index[-1] == d:
            sl[t] = x.tail(HIST)
    ta_engine.fetch_data = lambda t, *a, **k: sl.get(t)
    ta_engine.is_market_open = lambda: False
    an = [a for a in (ta_engine.analyze_ticker(t) for t in sl) if a is not None]
    sec = {}
    for a in an:
        sec.setdefault(a["sector"], []).append(a["return_nd"])
    sec = {k: sum(v) / len(v) for k, v in sec.items()}
    rows = []
    for a in an:
        t = a["ticker"]
        df = _P[t]
        i = df.index.get_loc(d)
        if i + 64 > len(df) - 1:
            continue
        O, H, L, C = (df[c].to_numpy(float) for c in ["Open", "High", "Low", "Close"])
        e = O[i + 1]
        if not e > 0:
            continue
        score, _, br = strategy.score_setup(a, sec[a["sector"]])
        w = slice(i + 1, i + 64)
        hit = np.nonzero(H[w] >= e * 1.08)[0]
        fell = np.nonzero(L[w] <= e * 0.92)[0]
        hi90 = H[max(0, i - 89):i + 1].max()
        row = {"date": d, "ticker": t, "grp": grp[t], "sector": a["sector"], "score": score,
               "close": C[i], "off90": 1 - C[i] / hi90, "day_ret": C[i] / C[i - 1] - 1,
               "ret5_back": C[i] / C[i - 5] - 1,
               "hit8": len(hit) > 0, "days8": hit[0] + 1 if len(hit) else np.nan,
               "fell8_first": len(fell) > 0 and (len(hit) == 0 or fell[0] <= hit[0]),
               "ret8": (0.08 if len(hit) else C[i + 63] / e - 1) - COST}
        for k, v in br.items():
            row["p_" + k] = v
        rows.append(row)
    return rows


def main():
    _init()
    ref = _P["RELIANCE.NS"].index
    days = [x for x in ref if pd.Timestamp("2016-04-01") <= x <= pd.Timestamp("2026-12-31")]
    dates = [x for x in days[::STEP] if ref.get_loc(x) + 64 < len(ref)]
    print(f"{len(dates)} dates {dates[0].date()} .. {dates[-1].date()}", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        for n, r in enumerate(ex.map(run_date, dates, chunksize=4), 1):
            out.extend(r)
            if n % 50 == 0:
                print(f"  {n}/{len(dates)}", flush=True)
    pd.DataFrame(out).to_csv(S + r"\long_rows.csv", index=False)
    print("rows", len(out))


if __name__ == "__main__":
    main()
