"""
Mathematical scoring + shortlist generation.

Scans the configured universe (default: config.SCAN_UNIVERSE, i.e. the
Nifty 100 + Nifty Midcap 150 plus Gold/Silver) and scores every ticker. The
shortlist is the SHORTLIST_MAX_SIZE highest-scoring stocks PLUS Gold and
Silver (TATAGOLD.NS / TATSILV.NS), which are always included regardless of
score.

SCORE FORMULA (max 100, computed in score_setup()):

  1. Fibonacci proximity (max SCORE_FIB_KEY_LEVEL = 10):
       10 pts if price is within FIB_PROXIMITY_PCT of a KEY level (50%/61.8%)
       5 pts (SCORE_FIB_OTHER_LEVEL) if within FIB_PROXIMITY_PCT of any
            other level (0%/23.6%/38.2%/100%)
        0 pts otherwise (mutually exclusive - only the nearest level counts)
       Only scored when the 90-day low came BEFORE the 90-day high (a real
       pullback, so the levels are support). If the high came first the
       stock fell from it, the levels are overhead resistance, and it's 0.

  2. RSI recovering (max SCORE_RSI_EXTREME = 25):
       Scores ONLY when RSI(14) < 50 AND rising vs. the previous session -
       a low-but-still-falling RSI is not a confirmed reversal, so it earns
       nothing; the "rising" check is a gate, not its own graduated factor.
       Once gated in, the point value is driven by the RSI snapshot itself:
       full 25 pts at RSI <= RSI_OVERSOLD, tapering linearly to 0 pts as RSI
       approaches 50 - so the snapshot value (how oversold) carries most of
       the weight, and direction only confirms whether it counts at all.
        0 pts if RSI >= 50, or if RSI < 50 but still falling

  3. MACD bullish crossover (max SCORE_MACD_PROXIMITY = 30):
       Scores ONLY when MACD has ACTUALLY crossed above its Signal line
       within the last MACD_CROSSOVER_LOOKBACK_DAYS sessions - "converging
       toward" a crossover that hasn't happened yet is a prediction, not a
       confirmed reversal, so it earns nothing (same confirm-don't-predict
       principle as RSI above). Full 30 pts for a crossover today, tapering
       linearly to 0 pts the further back (up to the lookback window) it
       occurred - a fresher confirmation carries more weight.
        15 pts (SCORE_MACD_EARLY) instead if there is no crossover yet but
            MACD is below Signal and the histogram rose over 5 sessions
       0 pts otherwise

  4. Swing potential (max SCORE_SWING_POTENTIAL = 30):
       Independent of whether RSI/MACD are confirming a reversal right now -
       asks whether the stock is even CAPABLE of a worthwhile (7-8%+) swing
       move. Graduated (not gated), blending two things: room between
       current price and the recent swing high (SWING_POSSIBILITY_WEIGHT,
       primary) and this stock's own median historical up-leg size via a
       zigzag scan over SWING_LOOKBACK_DAYS (SWING_TRACK_RECORD_WEIGHT,
       secondary "track record" check). Full credit at/above SWING_TARGET_PCT,
       scaling down below that.

  5. Sector trend alignment (max SCORE_SECTOR_TREND = 5, small/secondary):
       5 pts if the stock's bullish bias (from an RSI-recovering or
            confirmed-MACD-crossover signal) is confirmed by its sector's
            average SECTOR_TREND_LOOKBACK_DAYS-day return also moving up by
            at least SECTOR_TREND_THRESHOLD
        0 pts otherwise (neutral bias, or sector trend too small/opposing)

  Maximum = 10 + 25 + 30 + 30 + 5 = 100. MACD crossover and swing potential
  are the two largest components - the primary drivers of the score.
  Fibonacci is deliberately small (see the SCORE_* comment in config.py for
  the backtest behind that). Volume is NOT scored (see score_setup) - it's shown as
  descriptive context only, since a volume spike with no RSI/MACD signal
  behind it was letting weak setups qualify for the shortlist on volume
  alone.

Every ticker also gets baseline descriptive context (volume vs. its 20-day
average, 52-week high proximity, sector trend, and a one-line MACD trend
summary) regardless of score, so the shortlist always reads as a complete
top-N list rather than a sparse one.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config
from ta_engine import analyze_ticker

SHORTLIST_COLUMNS = [
    "ticker", "sector", "close", "rsi", "macd_line", "macd_signal", "macd_hist",
    "macd_hist_direction", "nearest_fib_level", "nearest_fib_price", "fib_distance_pct",
    "fib_high", "fib_low", "week52_high", "week52_low", "pct_from_52w_high",
    "macd_pattern", "volume_ratio", "avg_volume_20", "buy_pct", "sell_pct",
    "sector_trend_pct", "prev_session_date", "prev_session_open", "prev_session_close",
    "score", "reasons", "score_breakdown",
]


def _format_shares(n):
    """
    Indian-style share-count formatting - Lakh (1,00,000) / Crore
    (1,00,00,000) notation instead of Western comma grouping, since this is
    an NSE-focused tool and volume figures read more naturally that way to
    Indian markets users (e.g. "12.3L" rather than "1,230,000").
    """
    if n >= 1e7:
        return f"{n / 1e7:.2f}Cr"
    if n >= 1e5:
        return f"{n / 1e5:.2f}L"
    return f"{n:,.0f}"


def score_setup(analysis, sector_trend_pct):
    """
    Computes a composite score (max 100) for a single ticker's analysis dict.
    See the module docstring for the full score formula.

    Returns (score, reasons, breakdown). reasons is a list of human-readable,
    swing-trading-oriented explanations, always including baseline
    52-week-high, MACD-trend, and sector-trend context, plus an entry for
    each scoring condition that fired. breakdown is {"fib", "rsi", "macd",
    "swing", "sector": <points awarded, same values already summed into
    score>} - purely a readout for the UI's score-breakdown display (see
    app.py), computed alongside score rather than changing how it's
    computed.

    `sector_trend_pct` is this ticker's sector's average return over
    config.SECTOR_TREND_LOOKBACK_DAYS, computed across the whole scan in
    generate_shortlist().
    """
    score = 0
    reasons = []
    bias = "neutral"  # set to "bullish"/"bearish" by RSI/MACD below
    fib_score = 0
    rsi_score = 0
    macd_score = 0
    sector_score = 0

    # --- Fibonacci proximity (max SCORE_FIB_KEY_LEVEL) -------------------------------------
    # Only a real pullback (90-day low before the 90-day high) makes these
    # levels support. If the high came first, the stock has been falling and
    # the same levels sit overhead as resistance to a bounce - no points.
    near_fib = analysis["fib_distance_pct"] <= config.FIB_PROXIMITY_PCT
    fib_is_support = analysis.get("fib_low_before_high", True)
    if near_fib and not fib_is_support:
        reasons.append(
            f"Price ({analysis['close']:.2f}) is near the {analysis['nearest_fib_level']} "
            f"Fibonacci level ({analysis['nearest_fib_price']:.2f}), but its "
            f"{config.FIB_LOOKBACK_DAYS}-day high came before its low - the stock has been "
            "falling, so this level is overhead resistance to a bounce rather than "
            "support, and it doesn't add to the score."
        )
    elif near_fib:
        level_name = analysis["nearest_fib_level"]
        level_pct = float(level_name.strip("%")) / 100
        is_key_level = any(abs(level_pct - k) < 1e-6 for k in config.FIB_KEY_LEVELS)

        if is_key_level:
            fib_score = config.SCORE_FIB_KEY_LEVEL
            score += fib_score
            reasons.append(
                f"Price ({analysis['close']:.2f}) is within "
                f"{analysis['fib_distance_pct'] * 100:.2f}% of the key {level_name} "
                f"Fibonacci retracement level ({analysis['nearest_fib_price']:.2f}) of "
                f"its {config.FIB_LOOKBACK_DAYS}-day range - 50%/61.8% retracements "
                "often act as support or resistance, making this a "
                "higher-probability reaction zone for a 3-month swing entry or exit."
            )
        else:
            fib_score = config.SCORE_FIB_OTHER_LEVEL
            score += fib_score
            reasons.append(
                f"Price ({analysis['close']:.2f}) is within "
                f"{analysis['fib_distance_pct'] * 100:.2f}% of the {level_name} "
                f"Fibonacci retracement level ({analysis['nearest_fib_price']:.2f}) of "
                f"its {config.FIB_LOOKBACK_DAYS}-day range - a secondary level worth "
                "watching for a price reaction."
            )

    # --- RSI (max SCORE_RSI_EXTREME) ---------------------------------------------
    # Scores ONLY when RSI is below neutral (50) AND rising vs the previous
    # session - a low-but-still-falling RSI isn't a confirmed reversal, just
    # momentum that hasn't bottomed yet, so it earns nothing. A low-and-rising
    # RSI confirms a recovery may be underway. That rising check is a gate,
    # not an independently graduated factor - once it's met, the point value
    # is driven primarily by the RSI snapshot itself (full credit at/below
    # RSI_OVERSOLD, tapering linearly to 0 as RSI approaches 50), so the
    # snapshot value carries most of the weight and the "swing" (direction)
    # only confirms whether the snapshot counts at all.
    rsi = analysis["rsi"]
    rsi_rising = analysis["rsi_direction"] == "up"
    if rsi < 50 and rsi_rising:
        if rsi <= config.RSI_OVERSOLD:
            rsi_score = config.SCORE_RSI_EXTREME
        else:
            rsi_score = config.SCORE_RSI_EXTREME * (50 - rsi) / (50 - config.RSI_OVERSOLD)
        score += rsi_score
        bias = "bullish"
        reasons.append(
            f"RSI(14) is at {rsi:.1f} and rising - below neutral (50) with "
            "upward momentum, suggesting a recovery off a low is underway, a "
            "common entry trigger for a swing long."
        )
    elif rsi < 50:
        reasons.append(
            f"RSI(14) is at {rsi:.1f} - below neutral but still falling, so "
            "this isn't a confirmed reversal yet and doesn't contribute to "
            "the score."
        )
    elif rsi >= config.RSI_OVERBOUGHT:
        reasons.append(
            f"RSI(14) is overbought at {rsi:.1f} (at or above the "
            f"{config.RSI_OVERBOUGHT} threshold) - no buy signal here, so this "
            "does not contribute to the score."
        )
    else:
        reasons.append(
            f"RSI(14) is at {rsi:.1f} - neutral-to-elevated territory, with no "
            "oversold-and-recovering setup currently in play."
        )

    # --- MACD (max SCORE_MACD_PROXIMITY) -----------------------------------------
    # Three states, not a single on/off check:
    #   1. Below Signal but converging (histogram shrinking toward zero) -
    #      an early, not-yet-confirmed setup worth watching. Smaller credit
    #      (SCORE_MACD_EARLY) since the reversal hasn't happened yet.
    #   2. Actually crossed above Signal within MACD_CROSSOVER_LOOKBACK_DAYS -
    #      a CONFIRMED reversal, not a prediction. Full weight for a crossover
    #      today, tapering off the further back it happened.
    #   3. Already crossed but MACD is well above the zero line - a
    #      mid-uptrend pullback-and-continue rather than a fresh reversal,
    #      much of the move may already be behind you, so state 2's credit
    #      gets discounted the further above zero it already is (relative to
    #      this stock's own typical histogram magnitude, macd_hist_scale -
    #      "how far above zero counts as too far" is per-stock, not fixed).
    bars_ago = analysis["macd_bullish_crossover_bars_ago"]
    if bars_ago is not None:
        hist_scale = analysis["macd_hist_scale"]
        if hist_scale > 0:
            extension_factor = max(0.0, 1 - max(0.0, analysis["macd_line"]) / hist_scale)
        else:
            extension_factor = 1.0 if analysis["macd_line"] <= 0 else 0.0
        macd_score = (
            config.SCORE_MACD_PROXIMITY
            * (1 - bars_ago / config.MACD_CROSSOVER_LOOKBACK_DAYS)
            * extension_factor
        )
        score += macd_score
        if bias == "neutral":
            bias = "bullish"
        when = "today" if bars_ago == 0 else f"{bars_ago} session(s) ago"
        if extension_factor < 0.5:
            extension_note = (
                " - though MACD is already well above zero, so this looks more like "
                "a mid-uptrend pullback-and-continue than a fresh reversal, discounted "
                "accordingly."
            )
        else:
            extension_note = ""
        reasons.append(
            f"MACD crossed above its Signal line (confirmed bullish crossover) "
            f"{when}, an actual reversal rather than an anticipated one{extension_note}"
        )
    elif analysis["macd_hist"] < 0 and analysis["macd_hist_rising_5d"]:
        macd_score = config.SCORE_MACD_EARLY
        score += macd_score
        if bias == "neutral":
            bias = "bullish"
        reasons.append(
            f"MACD is still below its Signal line but the histogram "
            f"({analysis['macd_hist']:.3f}) has been rising over the last 5 "
            "sessions - an early, not-yet-confirmed setup worth watching for "
            "a crossover, so it earns partial credit."
        )
    else:
        reasons.append(
            f"No confirmed or converging bullish MACD setup in the last "
            f"{config.MACD_CROSSOVER_LOOKBACK_DAYS} sessions - {analysis['macd_pattern'].split('. ')[0].strip()}."
        )

    # --- Swing potential (max SCORE_SWING_POTENTIAL) -----------------------------
    # Independent of whether RSI/MACD are confirming a reversal right now -
    # this asks whether the stock is even CAPABLE of a worthwhile swing-trade
    # move. Blends two things (graduated, not gated - no cliff to 0):
    #   - "possibility": room between current price and the recent swing high
    #     (the realistic near-term target), weighted primary
    #   - "track record": this stock's own median historical up-leg size
    #     (zigzag scan over SWING_LOOKBACK_DAYS), weighted secondary
    # Full credit at/above SWING_TARGET_PCT (the 7-8% target), scaling down
    # below that - not a hard requirement, just a smaller contribution.
    room_to_target_pct = (
        max(0.0, (analysis["fib_high"] - analysis["close"]) / analysis["close"])
        if analysis["close"] else 0.0
    )
    track_record_pct = analysis["median_up_swing_pct"]
    swing_potential_pct = (
        config.SWING_POSSIBILITY_WEIGHT * room_to_target_pct
        + config.SWING_TRACK_RECORD_WEIGHT * track_record_pct
    )
    swing_score = min(
        config.SCORE_SWING_POTENTIAL,
        config.SCORE_SWING_POTENTIAL * swing_potential_pct / config.SWING_TARGET_PCT,
    )
    score += swing_score
    verdict = (
        "clears the bar for a worthwhile swing" if swing_potential_pct >= config.SWING_TARGET_PCT
        else "below the bar, so even a confirmed reversal here may not deliver a full swing-trade move"
    )
    reasons.append(
        f"Swing potential: {room_to_target_pct * 100:.1f}% room to the recent swing high, "
        f"blended with a {track_record_pct * 100:.1f}% median historical up-leg over the last "
        f"{config.SWING_LOOKBACK_DAYS} sessions, against a {config.SWING_TARGET_PCT * 100:.1f}% "
        f"target - {verdict}."
    )

    # --- Volume (always included, informational only - not scored) --------------
    # Volume surges were previously worth SCORE_VOLUME points, but that let
    # a stock qualify for the shortlist on a volume spike alone even with no
    # real RSI/MACD signal (see strategy discussion) - now purely descriptive.
    volume_ratio = analysis["volume_ratio"]
    if volume_ratio >= config.VOLUME_SURGE_RATIO:
        reasons.append(
            f"Volume is running at {volume_ratio:.2f}x its "
            f"{config.VOLUME_AVG_WINDOW}-day average ({_format_shares(analysis['avg_volume_20'])} "
            "shares) - above-average participation, though volume alone doesn't "
            "score a setup."
        )
    else:
        reasons.append(
            f"Volume is {volume_ratio:.2f}x its {config.VOLUME_AVG_WINDOW}-day average "
            "- no unusual surge."
        )

    # --- Sector trend alignment (max SCORE_SECTOR_TREND, small/secondary factor) -----------------
    sector = analysis["sector"]
    lookback = config.SECTOR_TREND_LOOKBACK_DAYS
    if bias == "bullish" and sector_trend_pct >= config.SECTOR_TREND_THRESHOLD:
        sector_score = config.SCORE_SECTOR_TREND
        score += sector_score
        reasons.append(
            f"The {sector} sector is up {sector_trend_pct * 100:.1f}% over the last "
            f"{lookback} sessions, a tailwind that supports this stock's bullish setup."
        )
    else:
        direction_word = "up" if sector_trend_pct >= 0 else "down"
        reasons.append(
            f"The {sector} sector is {direction_word} {abs(sector_trend_pct) * 100:.1f}% "
            f"over the last {lookback} sessions - no additional sector-level "
            "confirmation for this setup currently."
        )

    # --- 52-week-high context (always included) ------------------------------
    pct_from_high = analysis["pct_from_52w_high"]
    if pct_from_high <= 0.03:
        proximity_note = "near its 52-week high - a potential breakout setup on a new high"
    elif pct_from_high >= 0.30:
        proximity_note = (
            "well off its 52-week high - a deep retracement, so confirm the "
            "downtrend has stabilized before entry"
        )
    else:
        proximity_note = "trading within its broader 52-week range"
    reasons.append(
        f"Price is {pct_from_high * 100:.1f}% below its 52-week high of "
        f"{analysis['week52_high']:.2f} ({proximity_note})."
    )

    # --- MACD trend summary (always included) ---------------------------------
    macd_summary = analysis["macd_pattern"].split(". ")[0].strip()
    if macd_summary and not macd_summary.endswith("."):
        macd_summary += "."
    reasons.append(macd_summary)

    breakdown = {
        "fib": round(fib_score, 2),
        "rsi": round(rsi_score, 2),
        "macd": round(macd_score, 2),
        "swing": round(swing_score, 2),
        "sector": round(sector_score, 2),
    }
    return score, reasons, breakdown


SECTOR_TREND_COLUMNS = ["sector", "trend_week_pct", "trend_month_pct"]


def price_data_issues(results, failed=()):
    """
    Data check after a scan (18 Dec 2026). Returns {"latest": newest price date, "stale": {ticker:
    its price date} for stocks whose newest price is older than the others' (Yahoo missed a day or
    stopped updating, e.g. after a corporate action), "jumps": {ticker: last day's move} for moves
    over DATA_JUMP_PCT (NSE limits most stocks to 20% a day, so these are worth checking), "failed":
    stocks that didn't load}. Information only.
    """
    dates = [a.get("last_bar_date") for a in results if a.get("last_bar_date")]
    latest = max(dates) if dates else None
    stale = {a["ticker"]: a["last_bar_date"] for a in results
             if latest and a.get("last_bar_date") and a["last_bar_date"] < latest}
    jumps = {a["ticker"]: round(a["last_move_pct"], 4) for a in results
             if a.get("last_move_pct") is not None and abs(a["last_move_pct"]) > config.DATA_JUMP_PCT}
    return {"latest": latest, "stale": stale, "jumps": jumps, "failed": sorted(failed)}


def fundamentals_penalty(stocks, ratios=None):
    """
    Owner's rule (18 Dec 2026): config.SCORE_FUND_PENALTY points off for each bad fundamental -
    debt/equity over FUND_MAX_DEBT_EQUITY (not banks / finance), P/E over FUND_MAX_PE_VS_SECTOR x
    the median P/E of its sector among `stocks`, loss-making. stocks: [(ticker, sector)].
    Returns {ticker: (points_off, [plain reasons])}; missing data counts as fine.
    """
    if not config.SCORE_FUND_PENALTY or not stocks:
        return {}
    if ratios is None:
        import fundamentals
        ratios = fundamentals.ratios_for([t for t, _ in stocks])
    pe_by_sector = {}
    for t, sec in stocks:
        pe = (ratios.get(t) or {}).get("pe")
        if isinstance(pe, (int, float)) and pe > 0:
            pe_by_sector.setdefault(sec, []).append(pe)
    median = {s: float(pd.Series(v).median()) for s, v in pe_by_sector.items() if len(v) >= 3}
    out = {}
    for t, sec in stocks:
        r = ratios.get(t) or {}
        why = []
        de, pe, profit = r.get("de"), r.get("pe"), r.get("profit")
        if (isinstance(de, (int, float)) and de > config.FUND_MAX_DEBT_EQUITY
                and sec not in config.FUND_NO_DEBT_RULE_SECTORS):
            why.append(f"high debt: {de:.1f}x its equity (over {config.FUND_MAX_DEBT_EQUITY})")
        if isinstance(profit, (int, float)) and profit < 0:
            why.append("loss-making over the last 12 months")
        elif isinstance(pe, (int, float)) and pe > 0 and sec in median and pe > config.FUND_MAX_PE_VS_SECTOR * median[sec]:
            why.append(f"expensive: P/E {pe:.0f}, over {config.FUND_MAX_PE_VS_SECTOR:g}x its sector's {median[sec]:.0f}")
        if why:
            pts = config.SCORE_FUND_PENALTY * len(why)
            out[t] = (pts, [f"Fundamentals -{pts}: " + "; ".join(why) + ". On 10 years of data such dips "
                            "lost more than 15% more often (10.4 vs 8.5 per 100 trades)."])
    return out


def compute_market_regime(index_return, pct_sectors_positive):
    """
    Derives a simple, transparent Risk-On/Risk-Off/Mixed call for the
    persistent context bar (see app.py) from two already-computed numbers:
    the benchmark index's own recent return (ta_engine.get_index_return)
    and the fraction of sectors with a positive week trend (from
    sector_trend_df, see generate_shortlist above).

    Requires BOTH signals to agree past config.MARKET_REGIME_INDEX_THRESHOLD
    - a big index move on narrow breadth (or flat index despite broad
    strength/weakness) reads as "Mixed" rather than forcing a call. Either
    input being unavailable (None) also returns "Mixed" rather than
    guessing. Returns (label, emoji).
    """
    if index_return is None or pct_sectors_positive is None:
        return "Mixed", "🟡"

    threshold = config.MARKET_REGIME_INDEX_THRESHOLD
    if index_return >= threshold and pct_sectors_positive >= 0.5:
        return "Risk-On", "🟢"
    if index_return <= -threshold and pct_sectors_positive < 0.5:
        return "Risk-Off", "🔴"
    return "Mixed", "🟡"


def scan_list_after_price_rule(closes):
    """
    Owner's price rule (config.SCAN_MIN_PRICE): which analysed tickers stay in today's scan
    list. closes: {ticker: last close} for everything analysed (the 250 + Gold/Silver +
    the Smallcap 50 reserve). Nifty 100 / Midcap 150 stocks under the line are removed and
    the same number of reserve stocks at or over the line (config.SMALLCAP_FILL_ORDER order)
    are added. Gold/Silver always stay. Returns a set of tickers.
    """
    core = [t for t in config.NIFTY_100_TICKERS + config.NIFTY_MIDCAP_150_TICKERS if t in closes]
    keep = {t for t in closes if t in config.GOLD_SILVER_TICKERS}
    if not config.SCAN_MIN_PRICE:
        return keep | set(core)
    ok = lambda t: closes.get(t) is not None and closes[t] == closes[t] and closes[t] >= config.SCAN_MIN_PRICE
    kept = [t for t in core if ok(t)]
    removed = len(core) - len(kept)
    fill = [t for t in config.SMALLCAP_FILL_ORDER if t in closes and t not in core and ok(t)][:removed]
    return keep | set(kept) | set(fill)


def generate_shortlist(tickers=None, progress_callback=None):
    """
    Scans `tickers` (defaults to config.SCAN_UNIVERSE, i.e. the Nifty 100
    + Midcap 150 plus Gold/Silver), scores every one, and returns
    (shortlist_df, sector_trend_df).

    shortlist_df is sorted by score (highest first). It's the top
    SHORTLIST_MAX_SIZE stocks by score, PLUS Gold (TATAGOLD.NS)
    and Silver (TATSILV.NS), which are always included regardless of
    score. Setups scoring below SHORTLIST_MIN_SCORE that are only included
    to fill out the stock portion of the list get an extra
    "weaker/exploratory setup" note; Gold/Silver get a "tracked
    permanently" note instead.

    sector_trend_df (columns: SECTOR_TREND_COLUMNS) has one row per sector
    present anywhere in `tickers` - not just the shortlist - with its
    average week/month return, for the informational sector-trend panel
    above the Shortlist tab's heatmap (see app.py).

    Tickers are fetched/analyzed concurrently (config.SCAN_MAX_WORKERS
    threads) since each `analyze_ticker` call is dominated by a network
    round-trip to Yahoo Finance - this cuts a full scan from minutes down to
    roughly total_time / SCAN_MAX_WORKERS.

    `progress_callback(i, total, ticker)` is invoked as each ticker
    finishes, if provided - used by the UI / CLI to show scan progress.
    Order of completion (and therefore of progress callbacks) is not
    guaranteed to match `tickers`.
    """
    if tickers is None:
        tickers = config.SCAN_UNIVERSE
    # A full scan also analyses the Smallcap 50 reserve so the price rule can swap
    # stocks in (see scan_list_after_price_rule / config.SCAN_MIN_PRICE).
    full_scan = list(tickers) == list(config.SCAN_UNIVERSE)
    if full_scan:
        tickers = list(config.SCAN_CANDIDATES)

    results = []
    failed = []
    total = len(tickers)
    completed = 0

    with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as executor:
        future_to_ticker = {executor.submit(analyze_ticker, t): t for t in tickers}

        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            completed += 1

            try:
                analysis = future.result()
            except Exception as e:
                print(f"[strategy] Failed to analyze {ticker}: {e}")
                analysis = None

            if analysis is not None:
                results.append(analysis)
            else:
                failed.append(ticker)

            if progress_callback:
                progress_callback(completed, total, ticker)

    # Back in scan-list order: threads finish in a random order, and stocks with equal
    # scores were ranked in that order, so a tie could flip between two identical scans.
    order = {t: i for i, t in enumerate(tickers)}
    results.sort(key=lambda a: order.get(a["ticker"], len(order)))

    if full_scan and results:
        keep = scan_list_after_price_rule({a["ticker"]: a.get("close") for a in results})
        results = [a for a in results if a["ticker"] in keep]

    if not results:
        return pd.DataFrame(columns=SHORTLIST_COLUMNS), pd.DataFrame(columns=SECTOR_TREND_COLUMNS)

    # --- Sector trend: average each sector's recent return across every
    # successfully-analyzed ticker in that sector (small/secondary signal,
    # see SCORE_SECTOR_TREND). -----------------------------------------------
    sector_returns = {}
    for r in results:
        sector_returns.setdefault(r["sector"], []).append(r["return_nd"])
    sector_trend = {sector: sum(vals) / len(vals) for sector, vals in sector_returns.items()}

    # --- Sector trend snapshot (week/month) - purely informational, not fed
    # into scoring (see SECTOR_TREND_WEEK_DAYS/MONTH_DAYS in config.py).
    # Averaged across every sector in `results` (the FULL scanned universe),
    # unlike the heatmap in app.py which only shows sectors present in that
    # day's shortlist - so a sector with zero qualifying setups still shows
    # up here. -----------------------------------------------------------
    sector_week_returns, sector_month_returns = {}, {}
    for r in results:
        sector_week_returns.setdefault(r["sector"], []).append(r["return_week"])
        sector_month_returns.setdefault(r["sector"], []).append(r["return_month"])
    sector_trend_df = pd.DataFrame([
        {
            "sector": sector,
            "trend_week_pct": sum(sector_week_returns[sector]) / len(sector_week_returns[sector]),
            "trend_month_pct": sum(sector_month_returns[sector]) / len(sector_month_returns[sector]),
        }
        for sector in sector_returns
    ]).sort_values("trend_week_pct", ascending=False).reset_index(drop=True)

    for r in results:
        sector_trend_pct = sector_trend[r["sector"]]
        score, reasons, breakdown = score_setup(r, sector_trend_pct)
        r["sector_trend_pct"] = sector_trend_pct
        r["score"] = score
        r["reasons"] = reasons
        r["score_breakdown"] = breakdown

    # --- Bad fundamentals: points off the Score (owner's rule, 18 Dec 2026) -----
    # (looked up after the prices, not alongside: running both at once broke Yahoo's
    # login token and most look-ups failed. ~12 s the first scan of the day, then cached.)
    pen = fundamentals_penalty([(r["ticker"], r["sector"]) for r in results
                                if r["ticker"] not in config.GOLD_SILVER_TICKERS])
    for r in results:
        pts, why = pen.get(r["ticker"], (0, []))
        r["score_breakdown"] = {**r["score_breakdown"], "fundamentals": -pts}
        if pts:
            r["score"] = round(r["score"] - pts, 2)
            r["reasons"] = list(r["reasons"]) + why

    df = pd.DataFrame(results)

    # --- Gold/Silver are permanently tracked, regardless of score -----------
    is_commodity = df["ticker"].isin(config.GOLD_SILVER_TICKERS)
    commodities_df = df[is_commodity]
    stocks_df = df[~is_commodity]

    # --- Score v2 (off by default, config.SCORE_V2_ENABLED): the Score becomes the
    # trees + surprise model's 0-100 place among today's dips. Falls back to the
    # normal Score by itself on any failure (see score_v2.py).
    score_version = "v1"
    if config.SCORE_V2_ENABLED and not stocks_df.empty:
        import score_v2
        stocks_df, note = score_v2.rescore(stocks_df)
        print(f"[strategy] {note}")
        if note.startswith("Score v2 used"):
            score_version = "v2"

    # Highest scores first, at most SHORTLIST_MAX_PER_SECTOR per sector (the next
    # best stock from another sector fills the gap). Scores are unchanged.
    ranked = stocks_df.sort_values("score", ascending=False, kind="stable")
    if config.SHORTLIST_SKIP_LISTED_UNDER_DAYS:
        import listing
        recent = listing.recently_listed(ranked["ticker"].tolist(), config.SHORTLIST_SKIP_LISTED_UNDER_DAYS)
        ranked = ranked[~ranked["ticker"].isin(recent)]
    in_sector = ranked.groupby("sector", dropna=False).cumcount() + 1
    top_stocks = ranked[in_sector <= config.SHORTLIST_MAX_PER_SECTOR].head(config.SHORTLIST_MAX_SIZE)
    shortlist_df = pd.concat([top_stocks, commodities_df], ignore_index=True)
    shortlist_df = shortlist_df.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)

    for idx, row in shortlist_df.iterrows():
        if row["ticker"] in config.GOLD_SILVER_TICKERS:
            shortlist_df.at[idx, "reasons"] = row["reasons"] + [
                "Note: tracked permanently as part of the watchlist (Gold/Silver), "
                "included in every scan regardless of score."
            ]
        elif row["score"] < config.SHORTLIST_MIN_SCORE:
            shortlist_df.at[idx, "reasons"] = row["reasons"] + [
                f"Note: composite score ({row['score']}/100) is below the "
                f"high-confidence threshold ({config.SHORTLIST_MIN_SCORE}/100) - "
                "included to complete the top setups list, so treat this as a "
                "weaker or exploratory setup."
            ]

    shortlist_df = shortlist_df[SHORTLIST_COLUMNS]
    # Display-only: how many tickers actually loaded (Shortlist health bar).
    shortlist_df.attrs["loaded_count"] = len(results)
    shortlist_df.attrs["data_issues"] = price_data_issues(results, failed)
    shortlist_df.attrs["score_version"] = score_version
    return shortlist_df, sector_trend_df
