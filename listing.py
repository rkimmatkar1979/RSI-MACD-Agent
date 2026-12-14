"""
First trading date of each stock, for the Shortlist's "skip recent listings" rule
(config.SHORTLIST_SKIP_LISTED_UNDER_DAYS). Dates come from listing_dates.json in
the repo; a stock missing from it (e.g. a new index member) is looked up once on
Yahoo and kept in memory. Demergers count as new listings, as in the backtest.
"""
import json
import os
import threading

import pandas as pd

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "listing_dates.json")
_lock = threading.Lock()
_cache = None


def _load():
    global _cache
    if _cache is None:
        try:
            with open(_PATH, encoding="utf-8") as f:
                _cache = {t: pd.Timestamp(d) for t, d in json.load(f).items()}
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _fetch(ticker):
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="max", interval="1mo", auto_adjust=True)
        return pd.Timestamp(pd.to_datetime(h.index[0]).date()) if len(h) else None
    except Exception:
        return None


def listing_dates(tickers):
    """{ticker: first trading date or None if unknown}. Never raises."""
    with _lock:
        cache = _load()
        for t in tickers:
            if t not in cache:
                cache[t] = _fetch(t)
        return {t: cache.get(t) for t in tickers}


def recently_listed(tickers, days, today=None):
    """Set of tickers first traded fewer than `days` days before `today`. Unknown dates are never flagged."""
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    return {t for t, d in listing_dates(tickers).items() if d is not None and (today - d).days < days}
