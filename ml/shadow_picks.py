"""
Shadow tracking: records what alternative scoring versions WOULD have picked on
each scan date, next to the app's real top 15, so they can be compared on fresh
(never-backtested) data. Nothing here changes the live score or the Shortlist.

Variants logged every scan (top SHORTLIST_MAX_SIZE each):
  live        the app's real ranking (strategy.score_setup), exactly as shown
  blend_50    50% live score + 50% ML-2 rank, among stocks in a dip
  blend_70    70% live score + 30% ML-2 rank, among stocks in a dip
  percentile  same five parts/weights as live, each scored by its rank vs
              all other stocks that day instead of fixed cut-offs
  dip_weighted  new dip ranking (Dec 2026), weighted inputs - see ml/dip_rank.py
  dip_trees_eps new dip ranking (Dec 2026), shallow trees + earnings surprise - see ml/dip_rank.py
                (replaced the plain "dip_trees" version on 12 Dec 2026, before it had any finished trades)

ML-2 is a shallow XGBoost model (ml/models/shadow_ml2_trees.json) trained on
the Dec 2022 - Sep 2026 point-in-time backtest to predict each dip's money
result (+8% target / 63-session cut-off). "In a dip" = close at least 5% below
its 90-day high. Features are per-date percentile ranks within that dip pool,
computed exactly as in the backtest.

Triggered from scheduler.run_pipeline() on a background thread after each scan
(same pattern as ml/paper_trade.py). Results:
    python -m ml.shadow_picks            # log today's picks
    python -m ml.shadow_picks --report   # compare outcomes so far
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import config
import db_handler
import ta_engine
from strategy import score_setup

MODEL_PATH = os.path.join("ml", "models", "shadow_ml2_trees.json")
META_PATH = os.path.join("ml", "models", "shadow_ml2_trees_meta.json")
DIP_MIN_OFF_HIGH = 0.05
TARGET_PCT, MAX_DAYS, COST = 0.08, 63, 0.0045
VARIANTS = {
    "live": "Live score (app today)",
    "blend_70": "Live 70% + ML-2 30%",
    "blend_50": "Live 50% + ML-2 50%",
    "percentile": "Percentile scoring",
    "dip_weighted": "New dip ranking: weighted (10y)",
    "dip_trees_eps": "New dip ranking: trees + earnings surprise (10y)",
}
NEW_RANKINGS = ("dip_weighted", "dip_trees_eps")
_FRAMES = {}   # ticker -> daily OHLCV of the latest build_snapshot() (for the new dip rankings)


def _price_features(df):
    """Backtest-identical daily features from a ticker's OHLCV history (latest row)."""
    C, H, L, V = df["Close"], df["High"], df["Low"], df["Volume"].astype(float)
    ret = C.pct_change()
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()], axis=1).max(axis=1)
    atr14, atr5, atr20 = tr.rolling(14).mean(), tr.rolling(5).mean(), tr.rolling(20).mean()
    upv = (V * (ret > 0)).rolling(20).sum()
    dnv = (V * (ret < 0)).rolling(20).sum()
    clv = ((C - L) / (H - L).replace(0, np.nan)).fillna(0.5)
    h90 = H.tail(90).to_numpy()
    rsi = ta_engine.calculate_rsi(df.copy())["RSI"]
    return {
        "atr_pct": (atr14 / C).iloc[-1],
        "atr_ratio": (atr5 / atr20).iloc[-1],
        "worst10": ret.rolling(10).min().iloc[-1],
        "days_since_high": (len(h90) - 1 - int(np.argmax(h90))) / 90,
        "skew20": ret.rolling(20).skew().iloc[-1],
        "dist50_atr": ((C - C.rolling(50).mean()) / atr14).iloc[-1],
        "updown_vol20": float(np.log((upv.iloc[-1] + 1) / (dnv.iloc[-1] + 1))),
        "vol_today": (V / V.rolling(20).mean()).iloc[-1],
        "clv3": clv.rolling(3).mean().iloc[-1],
        "rsi_p1": rsi.iloc[-2],
    }


def _analyze(ticker):
    # Isolated per ticker: one bad symbol / failed download must not abort
    # the whole ex.map() in build_snapshot (an exception there would).
    try:
        a = ta_engine.analyze_ticker(ticker)
        if a is None:
            return None
        df = ta_engine.fetch_data(ticker)
        if df is None:
            return None
        a = dict(a)
        a.update(_price_features(df))
        a["scan_date"] = str(df.index[-1].date())
        a["_frame"] = df
        return a
    except Exception as e:
        print(f"[shadow_picks] skipped {ticker}: {e}")
        return None


def build_snapshot(tickers=None):
    """
    Analyze + score every ticker today; returns a DataFrame with live score and ML features.
    Each stock's price history is kept in _FRAMES for the new dip rankings
    (one run at a time - see _run_lock).
    """
    full_scan = not tickers or list(tickers) == list(config.SCAN_UNIVERSE)
    tickers = list(config.SCAN_CANDIDATES) if full_scan else tickers
    with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as ex:
        results = [a for a in ex.map(_analyze, tickers) if a is not None]
    if full_scan and results:   # same scan list as the Shortlist (owner's under-Rs 100 rule)
        from strategy import scan_list_after_price_rule
        keep = scan_list_after_price_rule({a["ticker"]: a.get("close") for a in results})
        results = [a for a in results if a["ticker"] in keep]
    if not results:
        return pd.DataFrame()
    sec = {}
    for a in results:
        sec.setdefault(a["sector"], []).append(a["return_nd"])
    sec = {k: sum(v) / len(v) for k, v in sec.items()}
    rows = []
    frames = {}
    for a in results:
        frames[a["ticker"]] = a.pop("_frame")
        score, _, br = score_setup(a, sec[a["sector"]])
        rows.append({**a, "live": score, "sector10": sec[a["sector"]],
                     "rsi_pts": br["rsi"], "macd_pts": br["macd"], "fib_pts": br["fib"],
                     "sector_pts": br["sector"],
                     **{f"p_{k}": v for k, v in br.items()}})
    d = pd.DataFrame(rows)
    d = d[~d["ticker"].isin(config.GOLD_SILVER_TICKERS)].reset_index(drop=True)
    # The Shortlist's bad-fundamentals points (18 Dec 2026), for the "live" list only; the ML
    # blends and new rankings keep the plain score they were built on.
    try:
        from strategy import fundamentals_penalty
        pen = fundamentals_penalty(list(zip(d["ticker"], d["sector"])))
    except Exception as e:
        print(f"[shadow_picks] fundamentals points skipped: {e}")
        pen = {}
    d["live_shortlist"] = d["live"] - d["ticker"].map(lambda t: pen.get(t, (0, []))[0])
    hs = d["macd_hist_scale"].replace(0, np.nan)
    d["rsi_chg"] = d["rsi"] - d["rsi_p1"]
    d["macd_fresh"] = 1 - d["macd_bullish_crossover_bars_ago"].astype(float).fillna(10).clip(0, 10) / 10
    d["macd_ext"] = (d["macd_line"] / hs).clip(-5, 5)
    d["macd_hist_n"] = (d["macd_hist"] / hs).clip(-5, 5)
    d["off_high"] = 1 - d["close"] / d["fib_high"]
    d["track"] = d["median_up_swing_pct"]
    d["fib_support"] = ((d["fib_distance_pct"] <= config.FIB_PROXIMITY_PCT) & d["fib_low_before_high"]).astype(float)
    _FRAMES.clear()
    _FRAMES.update({t: f for t, f in frames.items() if t not in config.GOLD_SILVER_TICKERS})
    return d


def _new_rankings(d):
    """
    Top N of the two new dip rankings (ml/dip_rank.py). Failures here never
    stop the other lists being logged: they just return nothing.
    """
    try:
        from ml import dip_rank
        frames = {t: _FRAMES[t] for t in d["ticker"] if t in _FRAMES}
        dates = dip_rank.fetch_results_dates(list(frames))
        x = dip_rank.predict(dip_rank.build_inputs(d[["ticker", "sector", "live", "close", "p_fib", "p_rsi",
                                                        "p_macd", "p_swing", "p_sector"]], frames, dates))
        n = config.SHORTLIST_MAX_SIZE
        variants = list(NEW_RANKINGS)
        # Yahoo sometimes refuses the earnings requests (HTTP 401/429). Without them the
        # surprise inputs are empty and the trees + surprise list would be logged
        # degraded - skip it for the day instead (it is about 85-90% covered normally).
        coverage = len(dates) / max(len(frames), 1)
        if coverage < 0.5 and "dip_trees_eps" in variants:
            variants.remove("dip_trees_eps")
            print(f"[shadow_picks] earnings data for only {coverage:.0%} of stocks - trees + surprise list skipped today")
        return {v: x.dropna(subset=[v]).assign(shadow_score=lambda t, v=v: t[v]).nlargest(n, "shadow_score")
                for v in variants}
    except Exception as e:
        import traceback
        print(f"[shadow_picks] new dip rankings skipped: {e}")
        traceback.print_exc()
        return {}


def _ml_rank(d):
    """ML-2 predicted money result -> 0..100 rank within today's dip pool (NaN outside the pool)."""
    import xgboost as xgb
    meta = json.load(open(META_PATH))
    feats = meta["features"]
    pool = d[d["off_high"] >= DIP_MIN_OFF_HIGH].copy()
    X = pd.DataFrame({f + "_rk": pool[f].rank(pct=True).fillna(0.5) for f in feats})
    m = xgb.XGBRegressor()
    m.load_model(MODEL_PATH)
    pool["ml_pred"] = m.predict(X)
    d = d.copy()
    d["ml_rank"] = (pool["ml_pred"].rank(pct=True) * 100).reindex(d.index)
    return d


def _percentile_score(d):
    rsi_ok = d["rsi_pts"] > 0
    crossed = d["macd_bullish_crossover_bars_ago"].notna()
    bullish = rsi_ok | crossed | (d["macd_pts"] > 0)
    swing_num = (config.SWING_POSSIBILITY_WEIGHT * (d["fib_high"] - d["close"]).clip(lower=0) / d["close"]
                 + config.SWING_TRACK_RECORD_WEIGHT * d["track"])

    def rk(values, mask):
        return values.where(mask).rank(pct=True).fillna(0)

    return (config.SCORE_RSI_EXTREME * rk(-d["rsi"], rsi_ok)
            + config.SCORE_MACD_PROXIMITY * rk(d["macd_pts"], d["macd_pts"] > 0)
            + config.SCORE_SWING_POTENTIAL * swing_num.rank(pct=True)
            + d["fib_pts"]
            + config.SCORE_SECTOR_TREND * rk(d["sector10"], bullish))


def pick_variants(d, return_ranked=False):
    """
    Returns {variant: DataFrame of top-N rows with a 'shadow_score' column}.
    With return_ranked=True also returns the ML-ranked frame (for the full
    70/30 ranking saved to shadow_ranks - display only).
    """
    n = config.SHORTLIST_MAX_SIZE
    d = _ml_rank(d)
    pool = d[d["ml_rank"].notna()]
    # "live" mirrors the Shortlist, including its per-sector cap, the skip of
    # recent listings (both from 14 Dec 2026). The under-Rs 100 price rule is applied to the
    # scan list itself in build_snapshot (16 Dec 2026).
    lv = d.assign(shadow_score=d.get("live_shortlist", d["live"])).sort_values("shadow_score", ascending=False, kind="stable")
    if config.SHORTLIST_SKIP_LISTED_UNDER_DAYS:
        import listing
        lv = lv[~lv["ticker"].isin(listing.recently_listed(lv["ticker"].tolist(), config.SHORTLIST_SKIP_LISTED_UNDER_DAYS))]
    lv = lv[lv.groupby("sector", dropna=False).cumcount() < config.SHORTLIST_MAX_PER_SECTOR]
    out = {"live": lv.head(n),
           "blend_70": pool.assign(shadow_score=0.7 * pool["live"] + 0.3 * pool["ml_rank"]).nlargest(n, "shadow_score"),
           "blend_50": pool.assign(shadow_score=0.5 * pool["live"] + 0.5 * pool["ml_rank"]).nlargest(n, "shadow_score"),
           "percentile": d.assign(shadow_score=_percentile_score(d)).nlargest(n, "shadow_score")}
    out.update(_new_rankings(d))
    return (out, d) if return_ranked else out


def _full_ranks(d, scan_date):
    """Every dip-pool stock's 70/30 combined score and rank (same formula/tie-break as blend_70's top N)."""
    pool = d[d["ml_rank"].notna()].copy()
    pool["blend70_score"] = 0.7 * pool["live"] + 0.3 * pool["ml_rank"]
    pool = pool.sort_values("blend70_score", ascending=False, kind="stable")
    return [{"scan_date": scan_date, "ticker": r["ticker"], "live_score": r["live"], "ml_rank": r["ml_rank"],
             "blend70_score": r["blend70_score"], "blend70_rank": i, "pool_size": len(pool)}
            for i, (_, r) in enumerate(pool.iterrows(), start=1)]


WEAK_BREADTH = 0.40   # below this share of stocks over their 200-day average = "weak market" (backtest Dec 2026)


def _save_breadth(d, scan_date):
    """Market breadth for the Shortlist's weak-market banner. Never stops the picks being logged."""
    try:
        from ml import dip_rank
        b, n = dip_rank.market_breadth({t: _FRAMES[t] for t in d["ticker"] if t in _FRAMES})
        if b is not None:
            db_handler.save_market_state(scan_date, b, n)
            print(f"[shadow_picks] market breadth {scan_date}: {b:.1%} of {n} stocks above 200-day average")
    except Exception as e:
        print(f"[shadow_picks] market breadth skipped: {e}")


def log_todays_picks(tickers=None, run_key=None):
    """
    Logs today's four shadow top-15 lists plus the full 70/30 ranking.
    run_key (the app's scan_date) records running/done/failed in
    shadow_runs so the Shortlist knows when ML results are ready.
    """
    db_handler.init_db()
    if run_key:
        db_handler.set_shadow_run(run_key, "running")
    d = build_snapshot(tickers)
    if d.empty:
        print("[shadow_picks] no data, nothing logged")
        if run_key:
            db_handler.set_shadow_run(run_key, "failed", message="no price data loaded")
        return 0
    scan_date = d["scan_date"].max()
    _save_breadth(d, scan_date)
    if db_handler.has_shadow_picks_for(scan_date):
        print(f"[shadow_picks] {scan_date} already logged")
        if run_key:
            db_handler.set_shadow_run(run_key, "done", shadow_scan_date=scan_date)
        return 0
    now = datetime.now().isoformat(timespec="seconds")
    rows = []
    variants, ranked = pick_variants(d, return_ranked=True)
    # Ranks first: the picks rows are what has_shadow_picks_for() checks, so
    # if ranks fail the whole date can simply be re-logged later.
    db_handler.save_shadow_ranks(_full_ranks(ranked, scan_date))
    for variant, t in variants.items():
        for rank, (_, r) in enumerate(t.iterrows(), start=1):
            rows.append({"scan_date": scan_date, "variant": variant, "rank": rank, "ticker": r["ticker"],
                         "score": r["shadow_score"], "live_score": r["live"], "close": r["close"],
                         "created_at": now})
    db_handler.save_shadow_picks(rows)
    if run_key:
        db_handler.set_shadow_run(run_key, "done", shadow_scan_date=scan_date)
    print(f"[shadow_picks] logged {len(rows)} picks for {scan_date}")
    return len(rows)


# --------------------------------------------------------------------------- report
def _download(tickers, start):
    import yfinance as yf
    raw = yf.download(sorted(set(tickers)), start=start, interval="1d", progress=False,
                      auto_adjust=True, group_by="ticker", threads=True)
    out = {}
    for t in set(tickers):
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            out[t] = df.dropna(how="any")
        except KeyError:
            continue
    return out


def evaluate(picks=None):
    """
    Outcome of every logged pick, same rules as the backtest: buy at the next
    session's open, sold at +8% (net +7.55%), else closed at session 63 (net).
    One scan per week (the first of each week) to match the backtest's spacing.
    Returns (summary_df, detail_df).
    """
    picks = db_handler.get_shadow_picks() if picks is None else picks
    if picks.empty:
        return pd.DataFrame(), pd.DataFrame()
    picks = picks.copy()
    picks["scan_date"] = pd.to_datetime(picks["scan_date"])
    week = picks["scan_date"].dt.to_period("W")
    first_per_week = picks.groupby(week)["scan_date"].transform("min")
    picks = picks[picks["scan_date"] == first_per_week]
    prices = _download(picks["ticker"].unique(), start=(picks["scan_date"].min() - pd.Timedelta(days=5)).date())
    rows = []
    for _, p in picks.iterrows():
        df = prices.get(p["ticker"])
        if df is None or df.empty:
            continue
        after = df[df.index > p["scan_date"]]
        if after.empty:
            rows.append({**p, "status": "waiting for entry"})
            continue
        entry = float(after["Open"].iloc[0])
        win = after.iloc[:MAX_DAYS]
        hit_idx = np.flatnonzero(win["High"].to_numpy() >= entry * (1 + TARGET_PCT))
        stop_idx = np.flatnonzero(win["Low"].to_numpy() <= entry * (1 - TARGET_PCT))
        hit = len(hit_idx) > 0
        fell_first = len(stop_idx) > 0 and (not hit or stop_idx[0] <= hit_idx[0])
        matured = hit or len(win) >= MAX_DAYS
        if hit:
            ret, status = TARGET_PCT - COST, "hit +8%"
        elif len(win) >= MAX_DAYS:
            ret, status = float(win["Close"].iloc[-1]) / entry - 1 - COST, "closed at day 63"
        else:
            ret, status = float(win["Close"].iloc[-1]) / entry - 1 - COST, "open"
        rows.append({**p, "entry": entry, "hit": hit, "fell_first": fell_first, "matured": matured,
                     "fully_known": len(win) >= MAX_DAYS or hit, "window_done": len(win) >= MAX_DAYS,
                     "net_ret": ret, "status": status, "sessions": len(win),
                     "days_to_hit": int(hit_idx[0]) + 1 if hit else None})
    det = pd.DataFrame(rows)
    if det.empty or "entry" not in det:
        return pd.DataFrame(), det
    det = det.dropna(subset=["entry"])
    summ = []
    for v, label in VARIANTS.items():
        g = det[det["variant"] == v]
        done = g[g["window_done"]]  # full 63 sessions passed: every outcome final, no early-winner bias
        summ.append({
            "Version": label,
            "Weeks logged": g["scan_date"].nunique(),
            "Trades": len(g),
            "Fully finished trades": len(done),
            "Winners /100 (finished)": round(done["hit"].mean() * 100, 1) if len(done) else None,
            "Fell -8% first /100 (finished)": round(done["fell_first"].mean() * 100, 1) if len(done) else None,
            "Rs on 100 trades of Rs10k (finished)": round(done["net_ret"].mean() * 1e6) if len(done) else None,
            "Hit +8% so far /100 (all)": round(g["hit"].mean() * 100, 1),
            "Avg result so far (all, incl. open)": f"{g['net_ret'].mean() * 100:+.2f}%",
        })
    return pd.DataFrame(summ), det


# One shadow run at a time per process: a second scan finishing while the
# first run is still going just skips (rows are also INSERT OR IGNORE, so a
# race could never write duplicates anyway).
_run_lock = threading.Lock()


# ---------------------------------------------------------------- verdict (rule set 20 Dec 2026)
# The decision between the live score and trees + surprise rests on the 9-year backtest (about 430
# weeks). research/reports/phase4_verdict_power.md showed a few months of live trades can't settle it
# (the old "75 trades, more money and no more deep losers" rule picked the better list only 44% of the
# time). Live tracking is now a SAFETY CHECK with two parts:
#   1. Match check (weekly, `daily_job.py parity`): the tracked trees + surprise list is rebuilt from
#      price history the way the backtest does it; at least PARITY_MIN_SAME of the 15 picks must match.
#   2. Disaster stop (monthly issue + ML tab card): over the last STOP_WEEKS finished weeks, trees +
#      surprise must not trail the live score by more than STOP_GAP_RS per 100 trades, or have
#      STOP_DEEP_PER_100 more deep losers per 100. Both limits are what happened in only 1 in 10
#      20-week spells of 2018 - Sep 2026 (+8% exit, like the tracking).
VERDICT_NAMES = {"live": "Live score", "blend_70": "Live 70 / ML 30", "blend_50": "Live 50 / ML 50",
                 "dip_weighted": "New: weighted", "dip_trees_eps": "New: trees + surprise"}
CHECKED = "dip_trees_eps"
DEEP_LOSS = -0.15           # a finished trade down more than 15% (after charges)
STOP_WEEKS = 20
STOP_GAP_RS = -4900         # Rs per 100 trades of Rs 10,000, trees + surprise minus live
STOP_DEEP_PER_100 = 3.0     # extra deep losers per 100 trades
PARITY_MIN_SAME = 12        # of the 15 picks


def verdict_numbers(detail):
    """Per-list finished-trade stats, plus the disaster-stop numbers over the last STOP_WEEKS weeks."""
    out = {}
    if detail is None or detail.empty or not {"variant", "window_done", "net_ret", "scan_date"} <= set(detail.columns):
        detail = pd.DataFrame(columns=["variant", "window_done", "net_ret", "scan_date"])
    done = detail[detail["window_done"] == True]  # noqa: E712 (NaN-safe)
    for v in VERDICT_NAMES:
        g = done[done["variant"] == v]
        n = len(g)
        deep = int((g["net_ret"] < DEEP_LOSS).sum()) if n else 0
        out[v] = {"n": n, "weeks": int(g["scan_date"].nunique()),
                  "rs_per_100": float(g["net_ret"].mean() * 1e6) if n else None,
                  "deep": deep, "deep_per_100": deep / n * 100 if n else None}
    # weeks where both lists have finished trades; the most recent STOP_WEEKS of them
    wk = {v: done[done["variant"] == v].groupby("scan_date")["net_ret"].agg(
        m="mean", deep=lambda x: (x < DEEP_LOSS).mean()) for v in ("live", CHECKED)}
    both = wk["live"].join(wk[CHECKED], lsuffix="_l", rsuffix="_t", how="inner").sort_index().tail(STOP_WEEKS)
    out["stop"] = {"weeks": len(both),
                   "gap_rs": float((both["m_t"] - both["m_l"]).mean() * 1e6) if len(both) else None,
                   "deep_diff": float((both["deep_t"] - both["deep_l"]).mean() * 100) if len(both) else None}
    return out


def verdict_text(nums):
    """(finished weeks counted, plain-language verdict) for verdict_numbers() output."""
    st = nums["stop"]
    if st["weeks"] < STOP_WEEKS:
        return st["weeks"], (f"⏳ Safety check starts after {STOP_WEEKS} finished weeks of trees + surprise "
                             f"({st['weeks']} so far). A week's trades finish 63 trading days (about 3 months) "
                             "after its scan. The choice of list rests on the 9-year backtest, not on these weeks.")
    bad = []
    if st["gap_rs"] < STOP_GAP_RS:
        bad.append(f"it trailed the live score by ₹{-st['gap_rs']:,.0f} per 100 trades "
                   f"(limit ₹{-STOP_GAP_RS:,})")
    if st["deep_diff"] > STOP_DEEP_PER_100:
        bad.append(f"it had {st['deep_diff']:.1f} more deep losers per 100 trades (limit {STOP_DEEP_PER_100:g})")
    if bad:
        return st["weeks"], ("🛑 Disaster stop: over the last 20 finished weeks " + " and ".join(bad) +
                             ". Results this bad came in fewer than 1 in 10 such spells in 9 years. Something may be broken: "
                             "use the live score (SCORE_V2_ENABLED = False) until it is checked.")
    return st["weeks"], (f"✅ Within its normal range over the last {STOP_WEEKS} finished weeks "
                         f"(₹{st['gap_rs']:+,.0f} per 100 trades vs the live score, "
                         f"{st['deep_diff']:+.1f} deep losers per 100). No action needed.")


def parity_check(weeks=4):
    """
    Match check: rebuild the trees + surprise list for the last `weeks` logged weeks (first scan of
    each week) the way the backtest does it - every stock's prices cut at the scan date, the same
    code - and count how many of the logged 15 picks come out again. Returns a list of dicts.
    Uses the day's final prices, so a scan run while the market was open can differ a little.
    """
    p = db_handler.get_shadow_picks()
    if p.empty:
        return []
    p = p[p["variant"] == CHECKED].copy()
    if p.empty:
        return []
    p["scan_date"] = pd.to_datetime(p["scan_date"])
    first = p.groupby(p["scan_date"].dt.to_period("W"))["scan_date"].min()
    dates = sorted(first)[-weeks:]
    tickers = [t for t in config.SCAN_CANDIDATES if t not in config.GOLD_SILVER_TICKERS]
    with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as ex:
        full = {t: f for t, f in zip(tickers, ex.map(lambda t: ta_engine.fetch_data(t, period="2y"), tickers))
                if f is not None}
    orig = ta_engine.fetch_data, ta_engine.is_market_open
    out = []
    try:
        for d in dates:
            cut = {}
            for t, f in full.items():
                x = f[f.index.normalize() <= d]
                if len(x) and x.index[-1].normalize() == d:
                    cut[t] = x
            ta_engine.fetch_data = lambda t, *a, **k: cut.get(t)
            ta_engine.is_market_open = lambda: False
            snap = build_snapshot()   # the full scan list, so the under-Rs 100 rule applies as live
            got = _new_rankings(snap).get(CHECKED) if not snap.empty else None
            logged = set(p.loc[p["scan_date"] == d, "ticker"])
            same = len(logged & set(got["ticker"])) if got is not None else 0
            out.append({"scan_date": str(d.date()), "logged": len(logged), "same": same,
                        "ok": same >= min(PARITY_MIN_SAME, len(logged))})
    finally:
        ta_engine.fetch_data, ta_engine.is_market_open = orig
    return out


def _safe_log(**kwargs):
    if not _run_lock.acquire(blocking=False):
        print("[shadow_picks] a run is already in progress - skipped")
        return
    try:
        log_todays_picks(**kwargs)
    except Exception as e:
        import traceback
        print("[shadow_picks] background run failed:")
        traceback.print_exc()
        if kwargs.get("run_key"):
            db_handler.set_shadow_run(kwargs["run_key"], "failed", message=str(e))
    finally:
        _run_lock.release()


def run_in_background(**kwargs):
    """Fire-and-forget on a daemon thread so scheduler.run_pipeline never blocks or fails because of this."""
    threading.Thread(target=_safe_log, kwargs=kwargs, daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="store_true", help="Print the outcome comparison so far.")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N tickers (quick test).")
    args = ap.parse_args()
    if args.report:
        s, _ = evaluate()
        print(s.to_string(index=False) if not s.empty else "Nothing logged yet.")
    else:
        log_todays_picks(config.SCAN_UNIVERSE[: args.limit] if args.limit else None)
