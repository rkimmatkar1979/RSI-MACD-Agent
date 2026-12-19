"""Daily prices from NSE's own bhavcopy files, adjusted for splits and bonuses.

On the day a split or bonus takes effect, NSE's "previous close" column is already adjusted. So when
yesterday's close and today's previous close disagree by more than 2%, the ratio is the adjustment, and
every earlier price is multiplied by it. Ordinary dividends are below that and are not adjusted (Yahoo's
prices are also adjusted for dividends; NSE's here are not, so a trade's result is what you'd really see).
"""
import glob
import os

import numpy as np
import pandas as pd

from research.paths import data

ADJ_MIN = 0.02
SERIES_ORDER = {"EQ": 0, "BE": 1, "BZ": 2}


def load_bhav():
    path = data("bhav_all.pkl")
    files = sorted(glob.glob(data("bhav", "*.pkl")))
    if os.path.exists(path) and os.path.getmtime(path) >= max(os.path.getmtime(f) for f in files):
        return pd.read_pickle(path)
    b = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    for c in ["open", "high", "low", "close", "prevclose", "volume"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["date"] = pd.to_datetime(b["date"])
    b["_o"] = b["series"].map(SERIES_ORDER).fillna(9)
    b = b.sort_values(["symbol", "date", "_o"]).drop_duplicates(["symbol", "date"]).drop(columns="_o")
    b.to_pickle(path)
    return b


def symbol_chain(sym, renames):
    """All symbols the same company traded under (follows NSE symbol changes both ways)."""
    out, todo = {sym}, [sym]
    while todo:
        s = todo.pop()
        for col_a, col_b in [("old_symbol", "new_symbol"), ("new_symbol", "old_symbol")]:
            for x in renames.loc[renames[col_a] == s, col_b]:
                if x not in out:
                    out.add(x)
                    todo.append(x)
    return out


def raw_series(bhav, symbols):
    """One row per date across the given symbols (EQ preferred), sorted."""
    g = bhav[bhav["symbol"].isin(symbols)].copy()
    g["_o"] = g["series"].map(SERIES_ORDER).fillna(9)
    g = g.sort_values(["date", "_o"]).drop_duplicates("date").drop(columns="_o").set_index("date")
    return g


def adjusted(g):
    """Split/bonus-adjusted OHLCV (Yahoo-style column names). Returns (frame, list of adjustments)."""
    if g.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]), []
    c = g["close"].to_numpy(float)
    pc = g["prevclose"].to_numpy(float)
    f = np.ones(len(g))
    events = []
    for i in range(1, len(g)):
        if c[i - 1] > 0 and pc[i] > 0:
            r = pc[i] / c[i - 1]
            if abs(r - 1) > ADJ_MIN:
                f[:i] *= r
                events.append((g.index[i], round(r, 4)))
    out = pd.DataFrame({"Open": g["open"] * f, "High": g["high"] * f, "Low": g["low"] * f, "Close": g["close"] * f,
                        "Volume": g["volume"] / f}, index=g.index)
    return out.dropna(how="any"), events


def renames():
    return pd.read_csv(data("pit_data", "symbol_renames.csv"))
