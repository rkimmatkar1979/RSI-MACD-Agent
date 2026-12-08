"""
One-off data & feature audit of the whole scan universe (Nifty 100 +
Midcap 150 + Gold/Silver). For every ticker it checks:

  1. Yahoo Finance download works (ta_engine.fetch_data, with its retries)
     and the last price bar is recent.
  2. The ticker has a sector in config.SECTOR_MAP (else it's scored as "Other").
  3. The full analysis runs and every ML-2 input feature is non-null
     (raw values, before the per-date ranking that turns NaN into 0.5).

Read-only: changes no scores, model or data. Writes a CSV next to this
file (audit_universe_<date>.csv) and prints a plain summary.

    python audit_universe.py
"""

import json
import os
from datetime import datetime

import pandas as pd

import config
import ta_engine
from ml import shadow_picks

STALE_DAYS = 5   # last bar older than this many calendar days = stale


def main():
    tickers = list(config.SCAN_UNIVERSE)
    feats = json.load(open(shadow_picks.META_PATH))["features"]
    today = pd.Timestamp(datetime.now().date())
    rows = []

    print(f"Checking downloads for {len(tickers)} tickers...")
    for i, t in enumerate(tickers, 1):
        df = ta_engine.fetch_data(t)
        rows.append({
            "ticker": t,
            "download_ok": df is not None,
            "bars": 0 if df is None else len(df),
            "last_bar": None if df is None else str(df.index[-1].date()),
            "stale": None if df is None else (today - pd.Timestamp(df.index[-1].date())).days > STALE_DAYS,
            "sector": config.SECTOR_MAP.get(t, ""),
        })
        if i % 50 == 0:
            print(f"  {i}/{len(tickers)}")
    audit = pd.DataFrame(rows)
    audit["sector_ok"] = audit["sector"] != ""

    print("Building the ML-2 feature snapshot (same code as live shadow tracking)...")
    snap = shadow_picks.build_snapshot(tickers)
    stocks = [t for t in tickers if t not in config.GOLD_SILVER_TICKERS]
    if snap.empty:
        audit["analysis_ok"] = False
        audit["null_features"] = ""
    else:
        snap = snap.set_index("ticker")
        audit["analysis_ok"] = audit["ticker"].isin(snap.index) | audit["ticker"].isin(config.GOLD_SILVER_TICKERS)
        null_map = {t: ",".join(f for f in feats if pd.isna(snap.at[t, f])) for t in snap.index}
        audit["null_features"] = audit["ticker"].map(null_map).fillna("")
        audit.loc[audit["ticker"].isin(config.GOLD_SILVER_TICKERS), "null_features"] = "n/a (not ML-ranked)"
        audit["in_dip_pool"] = audit["ticker"].map(
            (snap["off_high"] >= shadow_picks.DIP_MIN_OFF_HIGH).to_dict())

    problems = audit[~audit["download_ok"] | (audit["stale"] == True) | ~audit["sector_ok"]  # noqa: E712
                     | (audit["ticker"].isin(stocks) & ~audit["analysis_ok"])
                     | (audit["ticker"].isin(stocks) & (audit["null_features"] != ""))]

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"audit_universe_{today.date()}.csv")
    audit.to_csv(out, index=False)

    print()
    print(f"Tickers checked:          {len(audit)}")
    print(f"Downloaded OK:            {int(audit['download_ok'].sum())}")
    print(f"Stale last bar (>{STALE_DAYS}d):   {int((audit['stale'] == True).sum())}")  # noqa: E712
    print(f"Sector mapped:            {int(audit['sector_ok'].sum())}")
    print(f"Analysis OK (stocks):     {int(audit.loc[audit['ticker'].isin(stocks), 'analysis_ok'].sum())} / {len(stocks)}")
    print(f"Stocks with null ML-2 features: "
          f"{int((audit['ticker'].isin(stocks) & (audit['null_features'] != '')).sum())}")
    print(f"\nProblems: {len(problems)}")
    if len(problems):
        print(problems.to_string(index=False))
    print(f"\nFull results: {out}")


if __name__ == "__main__":
    main()
