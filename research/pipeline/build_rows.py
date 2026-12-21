"""Build the test table: one row per test date x index member, with the live score (the app's own code),
the model inputs (ml/dip_rank.build_inputs, as live) and the trade's result at +8% and +8.5%.

Same method as the December tables (research/legacy/long_backtest.py + rank_rows_live2.py), in one pass:
every 5th session from Apr 2016, the real Nifty 100 + Midcap 150 members on that date, 1 year of bars.

    python -m research.pipeline.build_rows <out.pkl> [--prices prices_long.pkl] [--events earn_dates.pkl]
                                                     [--old-sectors] [--dates N] [--universe extras]

--universe extras: Nifty 500 members that are NOT in the Nifty 100 + Midcap 150 on that date (Phase 3 holdout),
scored among themselves (sector averages, model-input ranks); market-wide inputs are taken from the 250 later.
"""
import argparse
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.paths import PROJECT, data

STEP, HIST, COST, MAX_DAYS = 5, 252, 0.0045, 63
TARGETS = {"8": 0.08, "85": 0.085}
_P = _M = _E = _MINE = None


def _init(prices, events, old_sectors, universe="mine"):
    global _P, _M, _E, _MINE
    warnings.filterwarnings("ignore")
    sys.path.insert(0, PROJECT)
    os.chdir(PROJECT)
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    _P = pickle.load(open(data(prices), "rb"))
    _M = pd.read_csv(data("pit_long.csv"), parse_dates=["start", "end"])
    _M["tk"] = _M["current_symbol"] + ".NS"
    if universe == "extras":
        _MINE = _M
        _M = pd.read_csv(data("pit_data", "broad_intervals_NIFTY500.csv"), parse_dates=["start", "end"])
        _M["grp"] = "EXTRA"
        _M["tk"] = _M["current_symbol"] + ".NS"
    _E = pickle.load(open(data(events), "rb"))
    import config
    if not old_sectors:
        from research.pipeline.sectors import extended_map
        config.SECTOR_MAP = extended_map(config.SECTOR_MAP)


def outcome(O, H, L, C, i, p):
    """Buy at session i+1's open; sell when the High reaches +p; else close at session i+63; 0.45% charges."""
    e = O[i + 1]
    w = slice(i + 1, i + 1 + MAX_DAYS)
    hit = np.nonzero(H[w] >= e * (1 + p))[0]
    fell = np.nonzero(L[w] <= e * 0.92)[0]
    return {"hit": len(hit) > 0, "days": hit[0] + 1 if len(hit) else np.nan,
            "fell_first": len(fell) > 0 and (len(hit) == 0 or fell[0] <= hit[0]),
            "ret": (p if len(hit) else C[i + MAX_DAYS] / e - 1) - COST}


def run_date(d):
    import config
    import strategy
    import ta_engine
    from ml import dip_rank as dr

    mem = _M[(_M["start"] <= d) & (_M["end"].isna() | (_M["end"] > d))]
    if _MINE is not None:
        mine_now = _MINE[(_MINE["start"] <= d) & (_MINE["end"].isna() | (_MINE["end"] > d))]
        mem = mem[~mem["current_symbol"].isin(set(mine_now["current_symbol"]))]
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
        if i + MAX_DAYS + 1 > len(df) - 1:
            continue
        O, H, L, C = (df[c].to_numpy(float) for c in ["Open", "High", "Low", "Close"])
        if not O[i + 1] > 0:
            continue
        score, _, br = strategy.score_setup(a, sec[a["sector"]])
        hi90 = H[max(0, i - 89):i + 1].max()
        row = {"date": d, "ticker": t, "grp": grp[t], "sector": a["sector"], "live": score, "close": C[i],
               "off90": 1 - C[i] / hi90}
        for k, p in TARGETS.items():
            o = outcome(O, H, L, C, i, p)
            row.update({f"hit{k}": o["hit"], f"days{k}": o["days"], f"fell{k}_first": o["fell_first"],
                        f"ret{k}": o["ret"]})
        for k, v in br.items():
            row["p_" + k] = v
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    snap = pd.DataFrame(rows)
    frames = {t: _P[t].loc[:d].tail(HIST) for t in snap["ticker"]}
    out = dr.build_inputs(snap, frames, {t: _E.get(t) for t in snap["ticker"]})
    out["date"] = d
    return out


def test_dates(prices):
    ref = prices["RELIANCE.NS"].index
    days = [x for x in ref if pd.Timestamp("2016-04-01") <= x <= pd.Timestamp("2026-12-31")]
    return [x for x in days[::STEP] if ref.get_loc(x) + MAX_DAYS + 1 < len(ref)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--prices", default="prices_long.pkl")
    ap.add_argument("--events", default="earn_dates.pkl")
    ap.add_argument("--old-sectors", action="store_true")
    ap.add_argument("--dates", type=int, default=0, help="only every Nth test date (quick checks)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--universe", default="mine", choices=["mine", "extras"])
    a = ap.parse_args()
    _init(a.prices, a.events, a.old_sectors, a.universe)
    dates = test_dates(_P)
    if a.dates:
        dates = dates[::a.dates]
    print(f"{len(dates)} dates {dates[0].date()} .. {dates[-1].date()}", flush=True)
    parts = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(a.prices, a.events, a.old_sectors, a.universe)) as ex:
        for n, r in enumerate(ex.map(run_date, dates, chunksize=4), 1):
            parts.append(r)
            if n % 100 == 0:
                print(f"  {n}/{len(dates)}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_pickle(data(a.out))
    print("rows", len(out), "->", data(a.out), flush=True)


if __name__ == "__main__":
    main()
