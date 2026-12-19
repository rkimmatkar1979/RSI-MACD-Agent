"""Daily prices from NSE's own bhavcopy files, adjusted for splits and bonuses.

NSE's "previous close" column is usually NOT adjusted on the day a split or bonus takes effect (checked:
Tata Steel 1:10 on 28 Jul 2022, Nykaa bonus 5:1 on 10 Nov 2022). So a split is found from the price itself:
an overnight move (open vs yesterday's close) within 6% of a standard ratio (1/10, 1/6, 1/5, 1/4, 1/3, 0.4, 1/2,
0.6, 2/3, 3/4, or 2, 5, 10 for consolidations) that is far outside a normal day (below 0.78x or above 1.6x),
with trading volume afterwards up by at least 30% of the same factor. When "previous close" IS adjusted and
differs from yesterday's close by more than 2%, that ratio is used. Every earlier price is multiplied by the
ratio. Dividends are not adjusted (unlike Yahoo's prices).
"""
import glob
import os

import numpy as np
import pandas as pd

from research.paths import data

ADJ_MIN = 0.02
RATIOS = [0.1, 1 / 6, 0.2, 0.25, 1 / 3, 0.4, 0.5, 0.6, 2 / 3, 0.75, 2.0, 5.0, 10.0]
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
    o = g["open"].to_numpy(float)
    pc = g["prevclose"].to_numpy(float)
    v = g["volume"].to_numpy(float)
    f = np.ones(len(g))
    events = []
    for i in range(1, len(g)):
        if not (c[i - 1] > 0):
            continue
        r = None
        if pc[i] > 0 and abs(pc[i] / c[i - 1] - 1) > ADJ_MIN:
            r = pc[i] / c[i - 1]                      # NSE adjusted the previous close itself
        else:
            x = o[i] / c[i - 1] if o[i] > 0 else np.nan
            if x < 0.78 or x > 1.6:
                near = min(RATIOS, key=lambda q: abs(x / q - 1))
                if abs(x / near - 1) < 0.06:
                    before = np.nanmedian(v[max(0, i - 20):i]) if i >= 5 else np.nan
                    after = np.nanmedian(v[i:i + 10])
                    if before > 0 and after / before >= 0.3 / near:
                        r = near
        if r is not None:
            f[:i] *= r
            events.append((g.index[i], round(r, 4)))
    out = pd.DataFrame({"Open": g["open"] * f, "High": g["high"] * f, "Low": g["low"] * f, "Close": g["close"] * f,
                        "Volume": g["volume"] / f}, index=g.index)
    return out.dropna(how="any"), events


def renames():
    return pd.read_csv(data("pit_data", "symbol_renames.csv"))
