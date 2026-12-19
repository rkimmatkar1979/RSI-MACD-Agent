"""Results dates with the Phase 0 look-ahead fixed. Writes <DATA>/earn_dates_fixed.pkl (the 250's
and the Nifty 500's results dates together).

1. Yahoo entries with no time of day (stored as 05:30 IST = midnight UTC) are moved to 15:30, so they count
   from the next session: the results may have come after the close.
2. If BSE has a 'Result' filing within 10 days of Yahoo's date and it was public later, BSE's time is used.

    python -m research.pipeline.events
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

from research.paths import data


def known_from(ts):
    ts = pd.Timestamp(ts)
    return ts.normalize() + pd.Timedelta(days=int(ts.hour * 60 + ts.minute >= 15 * 60 + 30))


def bse_result_times():
    out = {}
    for f in glob.glob(data("bse", "ann_*.pkl")):
        a = pd.read_pickle(f)
        a = a[a["CATEGORYNAME"].astype(str).str.strip() == "Result"]
        t = pd.to_datetime(a["DissemDT"].fillna(a["NEWS_DT"]), errors="coerce").dropna().sort_values()
        if len(t):
            out[os.path.basename(f)[4:-4] + ".NS"] = t.to_numpy()
    return out


def fix(E, bse):
    out, moved_midnight, moved_bse = {}, 0, 0
    for t, e in E.items():
        e = e.copy()
        ts = pd.to_datetime(e["ts_ist"])
        midnight = (ts.dt.hour == 5) & (ts.dt.minute == 30)
        ts = ts.where(~midnight, ts.dt.normalize() + pd.Timedelta(hours=15, minutes=30))
        moved_midnight += int(midnight.sum())
        b = bse.get(t)
        if b is not None:
            new = []
            for x in ts:
                if pd.isna(x):
                    new.append(x)
                    continue
                near = b[(b >= np.datetime64(x - pd.Timedelta(days=10))) & (b <= np.datetime64(x + pd.Timedelta(days=10)))]
                if len(near):
                    bt = pd.Timestamp(near[np.argmin(np.abs(near - np.datetime64(x)))])
                    if known_from(bt) > known_from(x):
                        moved_bse += 1
                        x = bt
                new.append(x)
            ts = pd.Series(new, index=e.index)
        e["ts_ist"] = pd.to_datetime(ts)
        out[t] = e
    return out, moved_midnight, moved_bse


if __name__ == "__main__":
    bse = bse_result_times()
    E = pickle.load(open(data("earn_dates.pkl"), "rb"))
    E.update({k: v for k, v in pickle.load(open(data("earn_dates_500.pkl"), "rb")).items() if k not in E})
    out, a, b = fix(E, bse)
    pickle.dump(out, open(data("earn_dates_fixed.pkl"), "wb"))
    n = sum(len(e) for e in E.values())
    print(f"{len(E)} companies, events {n:,}: no-time entries moved to after the close {a:,}; "
          f"moved later to BSE's time {b:,}")
