"""
On-demand pipeline runner.

This agent does NOT run on any OS-level/cron schedule (no such
infrastructure exists for this deployment). The full pipeline
(scan -> score -> AI commentary -> persist) is triggered by one of:

  - the Streamlit dashboard's "Run Full Scan Now" button (blocking, full-page
    progress view - see app.py's scan_in_progress flow),
  - should_auto_scan() below, checked once per app.py page load - a
    lightweight "whoever loads the page first each trading day triggers that
    day's scan, visibly, on their own screen" substitute for real
    scheduling (see app.py: a True result sets scan_in_progress and reruns
    into the exact same full-page progress view as the button above), or
  - directly from the command line: `python scheduler.py`

`is_market_open()` is kept as an informational helper so the dashboard can
indicate whether the data reflects a live session or the last closed
session.
"""

import os
import threading
import time
from datetime import datetime

import config
import db_handler
from ai_analyst import get_ai_recommendations, get_sector_outlook
from strategy import generate_shortlist
from ta_engine import is_market_open, is_trading_day  # re-exported for callers (e.g. app.py)


def run_pipeline(tickers=None, progress_callback=None, background=True):
    """
    Executes the full pipeline once: scan -> score -> AI commentary
    (per-stock + sector-wide) -> persist.

    background=False runs the ML paper-trade and shadow loggers in this
    thread instead of daemon threads - needed by the scheduled daily job
    (daily_job.py), whose process would otherwise exit and kill them.

    Returns (shortlist_df, ai_commentary, scan_date).
    """
    # One pipeline at a time per process: a manual "Run Full Scan Now"
    # click while the automatic scan is still running would otherwise run
    # a second full scan and re-fire the background ML loggers.
    if not _pipeline_lock.acquire(blocking=False):
        raise RuntimeError("Another scan is already running - wait a couple of minutes and refresh.")
    try:
        return _run_pipeline_locked(tickers, progress_callback, background)
    finally:
        _pipeline_lock.release()


_pipeline_lock = threading.Lock()


def _run_pipeline_locked(tickers, progress_callback, background=True):
    db_handler.init_db()

    if tickers is None:
        tickers = config.SCAN_UNIVERSE

    shortlist, sector_trend_df = generate_shortlist(tickers=tickers, progress_callback=progress_callback)
    loaded_count = shortlist.attrs.get("loaded_count")
    # The two AI calls don't depend on each other: run them side by side (saves ~5 s).
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        _comm = ex.submit(get_ai_recommendations, shortlist)
        _outlook = ex.submit(get_sector_outlook, sector_trend_df)
        ai_commentary, sector_outlook = _comm.result(), _outlook.result()
    scan_date = db_handler.save_scan_results(
        shortlist, ai_commentary, universe_size=len(tickers),
        sector_trend_df=sector_trend_df, sector_outlook=sector_outlook,
        loaded_count=loaded_count, data_issues=shortlist.attrs.get("data_issues"),
    )

    # Fire-and-forget: logs/resolves the experimental ML model's paper-trade
    # picks on a background thread, riding this same manual trigger instead
    # of needing separate scheduling infrastructure. Never blocks or can
    # fail this function - see ml/paper_trade.py's own internal try/except.
    #
    # Scoped to just today's rule-based shortlist (not config.SCAN_UNIVERSE)
    # and top_pct=1.0 (log every one of them, not just the model's own
    # top-10%) - this deliberately makes it track the SAME stocks the ML
    # tab already shows confidence for, rather than independently scoring
    # the full universe.
    # Imported here, not at the top: ml.paper_trade pulls in scikit-learn (~2-4 s),
    # which the page itself doesn't need on every cold start.
    from ml import paper_trade as _paper_trade
    from ml import shadow_picks as _shadow_picks

    if not shortlist.empty:
        if background:
            _paper_trade.run_in_background(tickers=shortlist["ticker"].tolist(), top_pct=1.0)
        else:
            _paper_trade._safe_run(tickers=shortlist["ticker"].tolist(), top_pct=1.0)

    # Fire-and-forget shadow tracking (ml/shadow_picks.py): logs what the
    # live score and the live+ML-2 blends / percentile version WOULD pick
    # today, for comparison on fresh data. Full-universe scans only; never
    # touches the shortlist above.
    if list(tickers) == list(config.SCAN_UNIVERSE):
        if background:
            _shadow_picks.run_in_background(run_key=scan_date)
        else:
            _shadow_picks._safe_log(run_key=scan_date)

    return shortlist, ai_commentary, scan_date


# In-process guard for should_auto_scan() below: an in-memory dict (not the
# DB) because the DB check alone isn't enough - the triggering visitor's
# scan takes a couple of minutes to run, and every other visitor loading the
# page during that window would still see "no scan for today yet" and would
# each separately decide to trigger their own without this. Streamlit apps
# this size run as a single process, so a plain module-level dict is a
# valid process-wide lock; it resets (and a fresh auto-scan can fire again)
# if the process restarts, which is fine - worst case is one extra scan.
_auto_scan_state = {"triggered_date": None, "lock": threading.Lock()}

# File-based scan lock with a short TTL, on top of the in-memory guard
# above: it also covers a process restart (Streamlit Cloud waking up, a
# redeploy) or a second worker process, where the in-memory dict starts
# empty. A lock older than SCAN_LOCK_TTL_SECONDS is treated as stale (a
# crashed scan must not block the next day's / next attempt's scan).
SCAN_LOCK_TTL_SECONDS = 120
SCAN_LOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".auto_scan.lock")


def _acquire_scan_lock(ttl=SCAN_LOCK_TTL_SECONDS, path=SCAN_LOCK_PATH):
    """True if this caller now holds the lock; False if another holder took it less than `ttl` seconds ago."""
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(str(time.time()))
            return True
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(path)
            except OSError:
                continue  # vanished in between - retry the create
            if age < ttl:
                return False
            try:
                os.remove(path)  # stale - clear it and retry once
            except OSError:
                pass
        except OSError as e:
            # Read-only / unwritable filesystem: fall back to the in-memory guard only.
            print(f"[scheduler] scan lock unavailable ({e}) - using in-memory guard only")
            return True
    return False


AUTO_SCAN_FALLBACK_AFTER = "18:00"   # IST - the daily job runs ~16:30


def _past_fallback_time(now=None):
    import pytz
    tz = pytz.timezone(config.MARKET_TIMEZONE)
    now = now or datetime.now(tz)
    h, m = (int(x) for x in AUTO_SCAN_FALLBACK_AFTER.split(":"))
    return (now.hour, now.minute) >= (h, m)


def should_auto_scan():
    """
    True the first time this is called on a trading day with no scan yet
    recorded for that date - a "no scheduling infra" substitute for a real
    daily cron: whichever visitor happens to load the page first each day
    triggers that day's scan for everyone, instead of requiring someone to
    remember to click "Run Full Scan Now".

    Deliberately does NOT run the scan itself or use a background thread -
    the caller (app.py) should respond to a True result by setting
    scan_in_progress=True and rerunning, so the triggering visitor sees the
    SAME full-page progress view as clicking the button themselves, not a
    scan running silently out of sight. Guarded by an in-process lock + date
    check so concurrent visitors during that visible scan's run time don't
    each also decide to trigger - only the first caller per day gets True.
    """
    if not config.DAILY_AUTO_SCAN:
        return False  # automatic scans switched off in config.py - scan by hand
    if not is_trading_day():
        return False

    # The scheduled daily job (daily_job.py via GitHub Actions) scans after
    # the close. The page-load scan is only a fallback for an evening when
    # that job didn't run - and never during the day, so a morning visit
    # can't record an intraday scan for the date in place of the closing one.
    if not _past_fallback_time():
        return False

    today = datetime.now().strftime("%Y-%m-%d")
    with _auto_scan_state["lock"]:
        if _auto_scan_state["triggered_date"] == today:
            return False
        if today in db_handler.get_available_scan_dates():
            _auto_scan_state["triggered_date"] = today
            return False
        if not _acquire_scan_lock():
            # Another process / session started the scan under two minutes
            # ago - don't start a duplicate, and don't mark today as done
            # here either (that scan may still fail).
            return False
        _auto_scan_state["triggered_date"] = today
    return True


if __name__ == "__main__":
    print(f"Market open (IST): {is_market_open()}")
    print(f"Scanning {len(config.SCAN_UNIVERSE)} tickers... this can take a few minutes.\n")

    def _progress(i, total, ticker):
        print(f"[{i:3d}/{total}] {ticker}")

    shortlist_df, commentary, scan_date = run_pipeline(progress_callback=_progress)

    print(f"\nScan complete for {scan_date}. {len(shortlist_df)} setup(s) found.\n")
    if not shortlist_df.empty:
        print(shortlist_df[
            ["ticker", "close", "rsi", "macd_hist", "nearest_fib_level", "score"]
        ].to_string(index=False))

    print("\n--- AI Commentary ---\n")
    print(commentary)
