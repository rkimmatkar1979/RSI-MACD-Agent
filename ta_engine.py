"""
Technical analysis engine: data fetching + indicator math.

Provides:
  - fetch_data(): cached OHLCV download via yfinance
  - calculate_rsi(), calculate_macd(): indicators computed directly with
    pandas (Wilder's RSI, EMA-based MACD)
  - calculate_fibonacci_levels(): rolling peak/trough retracement levels
  - analyze_ticker(): full pipeline for a single ticker -> flat dict of
    the latest indicator values, used by strategy.py
"""

import time
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd
import pytz
import streamlit as st
import yfinance as yf

import config


def is_trading_day():
    """
    Returns True on weekdays (Mon-Fri, IST). Does NOT account for NSE
    market holidays (not tracked anywhere in this app) - a simple weekday
    check, used to decide whether an auto-scan should fire today (see
    scheduler.maybe_auto_scan) and by is_market_open() below.
    """
    tz = pytz.timezone(config.MARKET_TIMEZONE)
    return datetime.now(tz).weekday() < 5  # Saturday=5, Sunday=6


def is_market_open():
    """Returns True if it is currently within NSE trading hours on a weekday (IST)."""
    if not is_trading_day():
        return False

    tz = pytz.timezone(config.MARKET_TIMEZONE)
    now = datetime.now(tz)

    open_h, open_m = (int(x) for x in config.MARKET_OPEN_TIME.split(":"))
    close_h, close_m = (int(x) for x in config.MARKET_CLOSE_TIME.split(":"))
    open_t = dtime(open_h, open_m)
    close_t = dtime(close_h, close_m)

    return open_t <= now.time() <= close_t


FETCH_ATTEMPTS = 2           # one retry
FETCH_RETRY_BACKOFF_SEC = 1.5


class _FetchFailed(Exception):
    """Raised inside the cached fetch on a download failure, so the failure is NOT cached."""


def _download_once(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(1)
    return df.dropna(how="any")


@st.cache_data(ttl=config.PRICE_DATA_CACHE_TTL, show_spinner=False)
def _fetch_data_cached(ticker, period, interval):
    last_err = None
    for attempt in range(FETCH_ATTEMPTS):
        try:
            df = _download_once(ticker, period, interval)
            if df is not None and not df.empty:
                break
            last_err = "no data returned"
        except Exception as e:  # network blip, Yahoo throttling, parse error
            last_err = e
        if attempt + 1 < FETCH_ATTEMPTS:
            time.sleep(FETCH_RETRY_BACKOFF_SEC * (attempt + 1))
    else:
        raise _FetchFailed(f"{ticker}: {last_err} (after {FETCH_ATTEMPTS} attempts)")

    min_required = config.FIB_LOOKBACK_DAYS + config.MACD_SLOW
    if len(df) < min_required:
        print(f"[ta_engine] Insufficient history for {ticker} "
              f"({len(df)} rows, need >= {min_required})")
        return None  # a real (cacheable) answer, not a transient failure
    return df


def fetch_data(ticker, period=config.DATA_PERIOD, interval=config.DATA_INTERVAL):
    """
    Downloads OHLCV history for a ticker.

    yfinance's daily bar for the current session updates live while the
    market is open (not just yesterday's close) - cached for
    PRICE_DATA_CACHE_TTL seconds (short, not the old 1 hour) so RSI/MACD/
    etc. reflect genuinely current intraday price action rather than being
    stale for up to an hour.

    Each ticker is fetched in isolation with FETCH_ATTEMPTS tries and a
    short backoff; a failed download is never cached (the next call tries
    again) and never raises - one bad symbol can't break a scan.

    Returns a DataFrame indexed by date with Open/High/Low/Close/Volume
    columns, or None if the data could not be fetched or is insufficient
    for the configured indicator lookbacks.
    """
    try:
        return _fetch_data_cached(ticker, period, interval)
    except _FetchFailed as e:
        print(f"[ta_engine] Failed to fetch data for {e}")
        return None
    except Exception as e:
        print(f"[ta_engine] Failed to fetch data for {ticker}: {e}")
        return None


def calculate_rsi(df, period=config.RSI_PERIOD):
    """
    Adds an 'RSI' column to a copy of df using Wilder's smoothing method:

      RS  = (Wilder-smoothed average gain) / (Wilder-smoothed average loss)
      RSI = 100 - (100 / (1 + RS))
    """
    df = df.copy()
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing == an EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    # Where average loss is 0 (pure up-trend), RSI is defined as 100.
    df.loc[avg_loss == 0, "RSI"] = 100.0
    return df


def calculate_macd(df, fast=config.MACD_FAST, slow=config.MACD_SLOW, signal=config.MACD_SIGNAL):
    """
    Adds 'MACD', 'MACD_SIGNAL', 'MACD_HIST' columns to a copy of df:

      MACD line   = EMA(close, fast) - EMA(close, slow)
      Signal line = EMA(MACD line, signal)
      Histogram   = MACD line - Signal line
    """
    df = df.copy()
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()

    df["MACD"] = ema_fast - ema_slow
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]
    return df


def calculate_fibonacci_levels(df, lookback=config.FIB_LOOKBACK_DAYS):
    """
    Computes auto-Fibonacci retracement levels from the rolling peak high
    and trough low over the most recent `lookback` bars.

    Returns (levels_dict, peak_high, trough_low) where levels_dict maps
    a label like "61.8%" to the corresponding price level.
    """
    window = df.tail(lookback)
    peak = float(window["High"].max())
    trough = float(window["Low"].min())
    diff = peak - trough

    levels = {"0.0%": peak, "100.0%": trough}
    for lvl in config.FIB_LEVELS:
        levels[f"{lvl * 100:.1f}%"] = peak - lvl * diff

    return levels, peak, trough


@st.cache_data(ttl=config.PRICE_DATA_CACHE_TTL, show_spinner="📊 Fetching chart data...")
def get_chart_data(ticker):
    """
    Fetches OHLCV data and computes RSI/MACD/Fibonacci levels for a ticker
    in one cached call, keyed only by the ticker symbol - avoids
    re-running this on every Streamlit rerun (checkbox toggles, row
    selection, etc.) for the same ticker.

    Returns (df, levels, peak, trough), or (None, None, None, None) if the
    underlying price data could not be fetched.
    """
    df = fetch_data(ticker)
    if df is None:
        return None, None, None, None

    df = calculate_rsi(df)
    df = calculate_macd(df)
    levels, peak, trough = calculate_fibonacci_levels(df)
    return df, levels, peak, trough


def nearest_fib_level(price, levels):
    """Returns (level_name, level_price, distance_pct) for the level closest to price."""
    nearest_name, nearest_price = min(levels.items(), key=lambda kv: abs(price - kv[1]))
    distance_pct = abs(price - nearest_price) / price if price else np.nan
    return nearest_name, nearest_price, distance_pct


def detect_swing_legs(df, lookback_days=config.SWING_LOOKBACK_DAYS, reversal_pct=config.SWING_REVERSAL_PCT):
    """
    Zigzag pivot scan over the last `lookback_days` closes: a new pivot is
    confirmed whenever price reverses by at least `reversal_pct` from the
    running extreme since the last confirmed pivot. This turns raw daily
    noise into a small number of genuine up/down legs.

    Returns a list of (direction, magnitude_pct) tuples, e.g.
    [("up", 0.082), ("down", 0.045), ...], oldest first. The final leg (still
    forming as of the last close) is NOT included - only completed legs.
    """
    closes = df["Close"].tail(lookback_days)
    if len(closes) < 5:
        return []

    legs = []
    pivot_price = float(closes.iloc[0])
    direction = None  # "up" or "down" since the last confirmed pivot
    extreme_price = pivot_price

    for price in closes.iloc[1:]:
        price = float(price)
        if direction is None:
            if price >= pivot_price * (1 + reversal_pct):
                direction, extreme_price = "up", price
            elif price <= pivot_price * (1 - reversal_pct):
                direction, extreme_price = "down", price
            continue

        if direction == "up":
            if price > extreme_price:
                extreme_price = price
            elif price <= extreme_price * (1 - reversal_pct):
                legs.append(("up", (extreme_price - pivot_price) / pivot_price))
                pivot_price, direction, extreme_price = extreme_price, "down", price
        else:
            if price < extreme_price:
                extreme_price = price
            elif price >= extreme_price * (1 + reversal_pct):
                legs.append(("down", (pivot_price - extreme_price) / pivot_price))
                pivot_price, direction, extreme_price = extreme_price, "up", price

    return legs


def median_up_swing_pct(df, lookback_days=config.SWING_LOOKBACK_DAYS, reversal_pct=config.SWING_REVERSAL_PCT):
    """
    Median magnitude of this stock's completed up-legs (low-to-high zigzag
    moves) over the lookback window - a "track record" read on whether this
    stock, when it does swing up, typically moves far enough to be worth a
    swing trade. Returns 0.0 if no up-legs were detected in the window.
    """
    up_legs = [mag for direction, mag in detect_swing_legs(df, lookback_days, reversal_pct) if direction == "up"]
    if not up_legs:
        return 0.0
    return float(np.median(up_legs))


def macd_crossover_proximity(df):
    """
    Returns True if the MACD histogram is small relative to its recent
    magnitude AND still shrinking - i.e. the MACD and signal lines are
    converging toward a crossover. This is a PREDICTIVE signal (a crossover
    hasn't happened yet) - used for descriptive text only, not scoring; see
    macd_recent_bullish_crossover() for the confirmed version used to score.
    """
    hist = df["MACD_HIST"].dropna()
    if len(hist) < 10:
        return False

    latest = hist.iloc[-1]
    prev = hist.iloc[-2]
    recent_avg_abs = hist.tail(20).abs().mean()

    if recent_avg_abs == 0 or np.isnan(recent_avg_abs):
        return False

    is_small = abs(latest) < recent_avg_abs * config.MACD_CROSSOVER_PROXIMITY_FACTOR
    is_converging = abs(latest) < abs(prev)
    return bool(is_small and is_converging)


def macd_recent_bullish_crossover(df, lookback=config.MACD_CROSSOVER_LOOKBACK_DAYS):
    """
    Returns how many sessions ago MACD actually crossed ABOVE its Signal
    line (0 = today), scanning back up to `lookback` sessions, or None if no
    such crossover occurred in that window - i.e. a CONFIRMED reversal, not
    a "getting close" prediction. Used to score MACD (see strategy.py).
    """
    diff = (df["MACD"] - df["MACD_SIGNAL"]).dropna().tail(lookback + 1)
    for i in range(len(diff) - 1, 0, -1):
        prev_val, curr_val = diff.iloc[i - 1], diff.iloc[i]
        if prev_val == 0:
            continue
        if prev_val < 0 and curr_val > 0:
            return len(diff) - 1 - i
    return None


def macd_histogram_scale(df, window=20):
    """
    This stock's own typical MACD histogram magnitude (mean |histogram|
    over the last `window` sessions) - a scale-normalized reference for
    "how big a histogram/MACD-line reading is large FOR THIS STOCK", used to
    judge whether a bullish crossover happened while MACD was still near
    zero (a genuine reversal) or already well above zero (a mid-uptrend
    pullback-and-continue, where much of the move is already behind you).
    """
    hist = df["MACD_HIST"].dropna().tail(window)
    if hist.empty:
        return 0.0
    return float(hist.abs().mean())


def describe_macd_pattern(df, lookback=10):
    """
    Returns a multi-sentence, plain-English description of the MACD line's
    current behaviour: its position relative to the signal line and the
    zero line, recent histogram momentum, and any recent or imminent
    crossover. Used to give both the dashboard and the AI analyst richer
    context than the raw MACD numbers alone.
    """
    macd = df["MACD"].dropna()
    signal = df["MACD_SIGNAL"].dropna()
    hist = df["MACD_HIST"].dropna()

    if len(hist) < 6:
        return "Not enough price history to characterize the MACD pattern."

    latest_macd = float(macd.iloc[-1])
    latest_signal = float(signal.iloc[-1])
    latest_hist = float(hist.iloc[-1])

    sentences = []

    if latest_hist >= 0:
        sentences.append(
            f"MACD ({latest_macd:.2f}) is currently above its Signal line "
            f"({latest_signal:.2f}) by {latest_hist:.2f}, indicating bullish momentum."
        )
    else:
        sentences.append(
            f"MACD ({latest_macd:.2f}) is currently below its Signal line "
            f"({latest_signal:.2f}) by {abs(latest_hist):.2f}, indicating bearish momentum."
        )

    if latest_macd >= 0:
        sentences.append("Both lines sit above the zero line, consistent with a broader uptrend.")
    else:
        sentences.append("Both lines sit below the zero line, consistent with a broader downtrend.")

    recent = hist.tail(5)
    if recent.iloc[-1] > recent.iloc[0]:
        sentences.append(
            "The histogram has been rising over the last 5 sessions, suggesting "
            "momentum is strengthening in the current direction."
        )
    else:
        sentences.append(
            "The histogram has been falling over the last 5 sessions, suggesting "
            "momentum is weakening (or a reversal may be developing)."
        )

    diff = (macd - signal).tail(lookback + 1)
    crossover_found = False
    for i in range(len(diff) - 1, 0, -1):
        prev_val, curr_val = diff.iloc[i - 1], diff.iloc[i]
        if prev_val == 0:
            continue
        if (prev_val < 0) != (curr_val < 0):
            bars_ago = len(diff) - 1 - i
            when = "today" if bars_ago == 0 else f"{bars_ago} session(s) ago"
            direction = (
                "bullish (MACD crossed above Signal)" if curr_val > 0
                else "bearish (MACD crossed below Signal)"
            )
            sentences.append(f"A {direction} crossover occurred {when}.")
            crossover_found = True
            break

    if not crossover_found and macd_crossover_proximity(df):
        sentences.append(
            "The MACD and Signal lines are converging and appear close to a crossover."
        )

    return " ".join(sentences)


def calculate_volume_metrics(df, window=config.VOLUME_AVG_WINDOW):
    """
    Compares the latest session's volume to its rolling average.

    Returns (latest_volume, avg_volume, volume_ratio), where volume_ratio
    is latest_volume / avg_volume (e.g. 1.5 == 50% above the rolling
    average, confirming the move with above-average participation).
    """
    latest_volume = float(df["Volume"].iloc[-1])
    avg_volume = float(df["Volume"].tail(window).mean())
    volume_ratio = latest_volume / avg_volume if avg_volume else float("nan")
    return latest_volume, avg_volume, volume_ratio


def calculate_return(df, window=config.SECTOR_TREND_LOOKBACK_DAYS):
    """
    Returns the close-to-close percentage return (decimal fraction) over
    the last `window` trading sessions, e.g. 0.02 == +2%. Used as each
    stock's contribution to its sector's average "current trend".
    """
    if len(df) <= window:
        return 0.0
    latest_close = float(df["Close"].iloc[-1])
    past_close = float(df["Close"].iloc[-1 - window])
    return (latest_close - past_close) / past_close if past_close else 0.0


def get_index_return(window=config.SECTOR_TREND_WEEK_DAYS, ticker=config.MARKET_REGIME_INDEX_TICKER):
    """
    Returns the benchmark index's own close-to-close return over the last
    `window` sessions (decimal fraction), or None if the index data isn't
    available - used alongside sector breadth to derive the market regime
    shown in the persistent context bar (see strategy.compute_market_regime).
    """
    df = fetch_data(ticker)
    if df is None:
        return None
    return calculate_return(df, window=window)


def calculate_buy_sell_pressure(df, window=config.BUY_SELL_PRESSURE_WINDOW):
    """
    Proxy for buy/sell order-flow split, since NSE order-book depth isn't
    available via yfinance: over the last `window` sessions, the share of
    total volume that traded on "buy" days (close >= open) vs "sell" days
    (close < open).

    Returns (buy_pct, sell_pct), each 0-100, summing to 100.
    """
    recent = df.tail(window)
    buy_volume = float(recent.loc[recent["Close"] >= recent["Open"], "Volume"].sum())
    total_volume = float(recent["Volume"].sum())
    buy_pct = (buy_volume / total_volume * 100) if total_volume else 50.0
    sell_pct = 100 - buy_pct
    return buy_pct, sell_pct


def get_reference_session(df):
    """
    Returns (date_str, open, close) for the most recently *completed*
    trading session.

    While the market is open, the latest bar in `df` is today's still-live
    candle, so the reference session is yesterday's (df.iloc[-2]). Once the
    market has closed for the day, today's bar is final, so it becomes the
    reference session (df.iloc[-1]).
    """
    idx = -2 if (is_market_open() and len(df) >= 2) else -1
    row = df.iloc[idx]
    return df.index[idx].strftime("%Y-%m-%d"), float(row["Open"]), float(row["Close"])


def calculate_52week_range(df, close):
    """
    Computes the 52-week (i.e. full fetched history, ~1y) high/low and how
    far the current close is below the 52-week high.

    Returns (week52_high, week52_low, pct_from_52w_high), where
    pct_from_52w_high is a decimal fraction (e.g. 0.0532 == 5.32% below the
    52-week high; 0.0 == currently at the 52-week high).
    """
    week52_high = float(df["High"].max())
    week52_low = float(df["Low"].min())
    pct_from_52w_high = (week52_high - close) / week52_high if week52_high else float("nan")
    return week52_high, week52_low, pct_from_52w_high


_COMPANY_NAMES = None


def _company_name(ticker):
    """Company name from company_names.json (e.g. "Yes Bank"), else the bare symbol."""
    global _COMPANY_NAMES
    if _COMPANY_NAMES is None:
        import json
        import os
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "company_names.json"),
                      encoding="utf-8") as f:
                _COMPANY_NAMES = json.load(f)
        except (OSError, ValueError):
            _COMPANY_NAMES = {}
    return _COMPANY_NAMES.get(ticker) or ticker.split(".")[0]


def _yahoo_headlines(ticker, limit):
    headlines = []
    for item in yf.Ticker(ticker).news or []:
        if not isinstance(item, dict):
            continue
        # Newer yfinance versions nest article fields under "content".
        title = item.get("content", item).get("title")
        if title:
            headlines.append(title)
        if len(headlines) >= limit:
            break
    return headlines


def _google_news_headlines(ticker, limit, days=14):
    """Newest headlines naming the company from Google News' public RSS search
    (no key needed). Titles end in " - <publisher>", which is dropped. Only
    headlines that name the company (or its NSE symbol) are kept."""
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime

    import requests

    name = _company_name(ticker)
    symbol = ticker.split(".")[0].lower()
    # "Housing and Urban Development Corporation" is "HUDCO" in headlines: any
    # of the name's first two words also counts (unless very short or generic).
    words = [w for w in name.lower().split()[:2] if len(w) > 3 and w not in {"india", "bank", "tata", "adani"}]
    r = requests.get(
        "https://news.google.com/rss/search",
        params={"q": f'"{name}" share when:{days}d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=15,
    )
    r.raise_for_status()
    items = []
    for it in ET.fromstring(r.content).findall("./channel/item"):
        title = (it.findtext("title") or "").rsplit(" - ", 1)[0].strip()
        try:
            when = parsedate_to_datetime(it.findtext("pubDate") or "")
        except (TypeError, ValueError):
            continue
        low = title.lower()
        if title and (name.lower() in low or symbol in low.split() or any(w in low for w in words)):
            items.append((when, title))
    items.sort(reverse=True)
    return [t for _, t in items[:limit]]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_news(ticker, limit=config.NEWS_HEADLINE_COUNT):
    """
    Recent news headlines for a ticker (newest first, possibly empty): Yahoo
    Finance first, then Google News when Yahoo has none or refuses (Yahoo's
    news feed for NSE stocks has been down since Dec 2026).

    Never raises - news is best-effort context for the AI write-ups, not part
    of the mathematical screen.
    """
    try:
        headlines = _yahoo_headlines(ticker, limit)
        if headlines:
            return headlines
    except Exception:
        pass
    try:
        return _google_news_headlines(ticker, limit)
    except Exception as e:
        print(f"[ta_engine] No news for {ticker} (Yahoo and Google News both failed): {e}")
        return []


def analyze_ticker(ticker):
    """
    Runs the full TA pipeline for a single ticker.

    Returns a flat dict of the latest indicator values plus the Fibonacci
    levels dict, or None if data was unavailable / insufficient.
    """
    df = fetch_data(ticker)
    if df is None:
        return None

    try:
        df = calculate_rsi(df)
        df = calculate_macd(df)
        df = df.dropna(subset=["RSI", "MACD", "MACD_SIGNAL", "MACD_HIST"])
        if df.empty:
            return None

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        close = float(latest["Close"])
        levels, peak, trough = calculate_fibonacci_levels(df)
        level_name, level_price, distance_pct = nearest_fib_level(close, levels)
        # Retracement levels are pullback SUPPORT only when the range's low
        # came before its high (an up-leg now pulling back). If the high came
        # first, the stock fell from it and the same levels sit overhead as
        # resistance to any bounce - strategy.score_setup gives no Fib points then.
        fib_window = df.tail(config.FIB_LOOKBACK_DAYS)
        fib_low_before_high = bool(
            fib_window["Low"].to_numpy().argmin() < fib_window["High"].to_numpy().argmax()
        )
        macd_near_cross = macd_crossover_proximity(df)
        macd_bullish_crossover_bars_ago = macd_recent_bullish_crossover(df)
        macd_hist_scale = macd_histogram_scale(df)
        macd_pattern = describe_macd_pattern(df)
        median_up_swing = median_up_swing_pct(df)
        macd_hist_direction = "up" if float(latest["MACD_HIST"]) >= float(prev["MACD_HIST"]) else "down"
        macd_hist_5d = df["MACD_HIST"].dropna().tail(5)
        macd_hist_rising_5d = bool(len(macd_hist_5d) >= 2 and macd_hist_5d.iloc[-1] > macd_hist_5d.iloc[0])
        rsi_direction = "up" if float(latest["RSI"]) >= float(prev["RSI"]) else "down"
        week52_high, week52_low, pct_from_52w_high = calculate_52week_range(df, close)
        latest_volume, avg_volume_20, volume_ratio = calculate_volume_metrics(df)
        buy_pct, sell_pct = calculate_buy_sell_pressure(df)
        return_nd = calculate_return(df)
        return_week = calculate_return(df, window=config.SECTOR_TREND_WEEK_DAYS)
        return_month = calculate_return(df, window=config.SECTOR_TREND_MONTH_DAYS)
        prev_session_date, prev_session_open, prev_session_close = get_reference_session(df)

        return {
            "ticker": ticker,
            # Gold/Silver aren't in SECTOR_MAP; label them instead of "Other"
            # (same two tickers either way, so sector averages are unchanged).
            "sector": ("Gold & Silver" if ticker in config.GOLD_SILVER_TICKERS
                       else config.SECTOR_MAP.get(ticker, "Other")),
            "close": close,
            "rsi": float(latest["RSI"]),
            "rsi_direction": rsi_direction,
            "macd_line": float(latest["MACD"]),
            "macd_signal": float(latest["MACD_SIGNAL"]),
            "macd_hist": float(latest["MACD_HIST"]),
            "macd_hist_direction": macd_hist_direction,
            "macd_hist_rising_5d": macd_hist_rising_5d,
            "nearest_fib_level": level_name,
            "nearest_fib_price": float(level_price),
            "fib_distance_pct": float(distance_pct),
            "fib_high": peak,
            "fib_low": trough,
            "fib_low_before_high": fib_low_before_high,
            "median_up_swing_pct": median_up_swing,
            "week52_high": week52_high,
            "week52_low": week52_low,
            "pct_from_52w_high": pct_from_52w_high,
            "macd_crossover_proximity": macd_near_cross,
            "macd_bullish_crossover_bars_ago": macd_bullish_crossover_bars_ago,
            "macd_hist_scale": macd_hist_scale,
            "macd_pattern": macd_pattern,
            "latest_volume": latest_volume,
            "avg_volume_20": avg_volume_20,
            "volume_ratio": volume_ratio,
            "buy_pct": buy_pct,
            "sell_pct": sell_pct,
            "return_nd": return_nd,
            "return_week": return_week,
            "return_month": return_month,
            "prev_session_date": prev_session_date,
            "prev_session_open": prev_session_open,
            "prev_session_close": prev_session_close,
            "fib_levels": levels,
        }
    except Exception as e:
        print(f"[ta_engine] Failed to analyze {ticker}: {e}")
        return None
