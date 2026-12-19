"""Download NSE's daily equity bhavcopy (official end-of-day prices) for every trading day in a range.

Keeps EQ / BE / BZ rows for every symbol: open, high, low, close, previous close (adjusted by NSE for
splits / bonuses on the ex-date), volume, ISIN. One file per month in <DATA>/bhav/YYYY-MM.pkl, so a
stopped run resumes where it left off. Polite: 3 threads, retries with back-off, 404 = holiday.

    python -m research.data_tools.nse_bhavcopy 2014-06-01 2026-12-18
"""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from research.paths import data

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
     "Accept": "*/*"}
NEW_FORMAT_FROM = pd.Timestamp("2024-07-08")
SERIES = {"EQ", "BE", "BZ"}
OUT = data("bhav")


def _get(url, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=40)
            if r.status_code == 200 and len(r.content) > 1000:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return "FAIL"


def _urls(d):
    if d < NEW_FORMAT_FROM:
        mon = d.strftime("%b").upper()
        name = f"cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
        return [f"https://archives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/{name}",
                f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/{name}"]
    return [f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"]


def one_day(d):
    raw = None
    for u in _urls(d):
        raw = _get(u)
        if raw not in (None, "FAIL"):
            break
    if raw is None:
        return d, "holiday", None
    if raw == "FAIL":
        return d, "fail", None
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    df.columns = [c.strip() for c in df.columns]
    if "SYMBOL" in df:
        df = df.rename(columns={"SYMBOL": "symbol", "SERIES": "series", "OPEN": "open", "HIGH": "high", "LOW": "low",
                                "CLOSE": "close", "PREVCLOSE": "prevclose", "TOTTRDQTY": "volume", "ISIN": "isin"})
    else:
        df = df.rename(columns={"TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "open", "HghPric": "high",
                                "LwPric": "low", "ClsPric": "close", "PrvsClsgPric": "prevclose",
                                "TtlTradgVol": "volume", "ISIN": "isin"})
    df["series"] = df["series"].astype(str).str.strip()
    df = df[df["series"].isin(SERIES)][["symbol", "series", "open", "high", "low", "close", "prevclose", "volume",
                                        "isin"]].copy()
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df.insert(0, "date", d)
    return d, "ok", df


def main(start, end):
    os.makedirs(OUT, exist_ok=True)
    days = pd.bdate_range(start, end)
    months = sorted({(d.year, d.month) for d in days})
    fails = []
    for y, m in months:
        path = os.path.join(OUT, f"{y}-{m:02d}.pkl")
        if os.path.exists(path):
            continue
        md = [d for d in days if d.year == y and d.month == m]
        with ThreadPoolExecutor(max_workers=3) as ex:
            res = list(ex.map(one_day, md))
        bad = [d for d, s, _ in res if s == "fail"]
        if bad:
            fails += bad
            print(f"{y}-{m:02d}: {len(bad)} failed days, month not saved", flush=True)
            continue
        parts = [df for _, s, df in res if s == "ok"]
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        out.to_pickle(path)
        print(f"{y}-{m:02d}: {sum(s == 'ok' for _, s, _ in res)} trading days, {len(out)} rows", flush=True)
    print("DONE, failed days:", len(fails), [str(d.date()) for d in fails[:20]], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
