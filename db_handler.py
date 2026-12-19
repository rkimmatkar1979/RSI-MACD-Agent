"""
SQLite persistence layer for the Nifty 100 Swing Trading Agent.

Schema:
  - scans:   one row per calendar date a scan was run. Re-running the
             pipeline on the same date OVERWRITES the previous row, which
             is how duplicate same-day alerts are avoided.
  - signals: the shortlisted stocks belonging to a given scan_date.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import libsql_client
import pandas as pd
import streamlit as st

import config

# Raised by either backend on a query/connection failure.
_DB_ERRORS = (sqlite3.Error, libsql_client.LibsqlError)


class _Row:
    """Wraps a libsql_client row + its column names so it behaves like a
    sqlite3.Row - supports row["col"], row[0], and dict(row)."""

    __slots__ = ("_columns", "_values")

    def __init__(self, columns, values):
        self._columns = columns
        self._values = values

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._values[self._columns.index(key)]
        return self._values[key]

    def keys(self):
        return self._columns


class _CursorResult:
    """Mimics the subset of sqlite3's cursor interface used in this module."""

    def __init__(self, result_set):
        self._columns = list(result_set.columns)
        self._rows = result_set.rows

    def __iter__(self):
        return (_Row(self._columns, r) for r in self._rows)

    def fetchone(self):
        if not self._rows:
            return None
        return _Row(self._columns, self._rows[0])

    def fetchall(self):
        return [_Row(self._columns, r) for r in self._rows]


_turso_client = None


def _get_turso_client(url, auth_token):
    """Returns a process-wide libsql_client, created once and reused for
    every get_connection() call - creating a new client per query spins up
    a new thread, event loop and HTTP session each time, which made every
    page interaction noticeably slower once the app moved to Turso."""
    global _turso_client
    if _turso_client is None:
        if url.startswith("libsql://"):
            url = "https://" + url[len("libsql://"):]
        _turso_client = libsql_client.create_client_sync(url, auth_token=auth_token)
    return _turso_client


class _TursoConnection:
    """Adapts the shared libsql_client HTTP client to the connection methods
    (execute/commit/rollback/close) used by get_connection()'s callers.

    Uses the HTTP-based Hrana protocol (https://) rather than the
    WebSocket-based one (libsql:// / wss://): Streamlit Community Cloud's
    network breaks the WebSocket upgrade, causing a WSServerHandshakeError.
    The HTTP client has no transactions, so each statement commits
    immediately and commit()/rollback() are no-ops. The underlying client is
    a process-wide singleton (see _get_turso_client), so close() is a no-op.
    """

    def __init__(self, url, auth_token):
        self._client = _get_turso_client(url, auth_token)

    def execute(self, sql, params=()):
        return _CursorResult(self._client.execute(sql, list(params)))

    def execute_batch(self, stmts):
        """Executes a list of (sql, params) statements as a single
        all-or-nothing unit via Hrana's batch API. Unlike execute(), which
        commits each statement immediately (see class docstring), the batch
        endpoint wraps every step in a server-side BEGIN/COMMIT with an
        automatic ROLLBACK if any step fails - real atomicity, still over
        plain HTTP. Use for any multi-statement write where a partial
        failure would leave the DB in an inconsistent state (e.g. deleting
        old rows before inserting their replacements)."""
        self._client.batch([(sql, list(params)) for sql, params in stmts])

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


@contextmanager
def get_connection():
    """Yields a connection, committing on success and rolling back on error.

    Uses a hosted Turso (libSQL) database when TURSO_DATABASE_URL /
    TURSO_AUTH_TOKEN are configured - so data survives Streamlit Cloud
    restarts/redeploys - otherwise falls back to the local SQLite file.
    """
    if config.TURSO_DATABASE_URL:
        conn = _TursoConnection(config.TURSO_DATABASE_URL, config.TURSO_AUTH_TOKEN)
    else:
        conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Creates the database tables/indexes if they do not already exist."""
    try:
        with get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scans (
                    scan_date TEXT PRIMARY KEY,
                    scan_timestamp TEXT NOT NULL,
                    ai_commentary TEXT,
                    universe_size INTEGER,
                    shortlist_size INTEGER,
                    sector_outlook TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    sector TEXT,
                    close_price REAL,
                    rsi REAL,
                    macd_line REAL,
                    macd_signal REAL,
                    macd_hist REAL,
                    macd_hist_direction TEXT,
                    nearest_fib_level TEXT,
                    nearest_fib_price REAL,
                    fib_distance_pct REAL,
                    fib_high REAL,
                    fib_low REAL,
                    week52_high REAL,
                    week52_low REAL,
                    pct_from_52w_high REAL,
                    macd_pattern TEXT,
                    volume_ratio REAL,
                    avg_volume_20 REAL,
                    buy_pct REAL,
                    sell_pct REAL,
                    sector_trend_pct REAL,
                    prev_session_date TEXT,
                    prev_session_open REAL,
                    prev_session_close REAL,
                    score INTEGER,
                    reasons TEXT,
                    score_breakdown TEXT,
                    FOREIGN KEY (scan_date) REFERENCES scans(scan_date)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_signals_scan_date
                ON signals(scan_date)
            """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_signals_unique
                ON signals(scan_date, ticker)
            """)
            # Full-universe sector trend snapshot (see
            # strategy.generate_shortlist's sector_trend_df) - one row per
            # sector present in that scan's tickers, regardless of whether
            # any of that sector's stocks made the shortlist. Powers the
            # week/month sector trend panel above the heatmap (app.py).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sector_trends (
                    scan_date TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    trend_week_pct REAL,
                    trend_month_pct REAL,
                    PRIMARY KEY (scan_date, sector)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_commentary_cache (
                    prompt_hash TEXT PRIMARY KEY,
                    commentary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS authorized_users (
                    email TEXT PRIMARY KEY,
                    name TEXT,
                    first_login TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                )
            """)
            # Pinned/starred tickers, kept at the top of the Shortlist table
            # regardless of score. Keyed by user_email - the empty string
            # when AUTH_ENABLED is off (see app.py's user_email resolution),
            # so a single-user/no-auth deployment gets one shared watchlist.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS watchlist (
                    user_email TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (user_email, ticker)
                )
            """)
            # Portfolio Analyzer tab: one saved mutual fund portfolio per
            # user (holdings + settings as JSON). Same user_email keying as
            # the watchlist. Not in the public backup (holds user emails).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mf_portfolios (
                    user_email TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            # My Trades tab (19 Dec 2026): stocks the user actually bought, to track them to the
            # fixed +8.5% exit. sell_* stay NULL while the trade is open. Not in the public backup
            # (holds user emails).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS my_trades (
                    id TEXT PRIMARY KEY,
                    user_email TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    buy_date TEXT NOT NULL,
                    buy_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    sell_date TEXT,
                    sell_price REAL,
                    note TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            # Mutual Funds / Portfolio Analyzer tabs: the last downloaded
            # table for each fund category (JSON), so the tabs open
            # instantly. fetched_at = Unix time of the download.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mf_category_data (
                    category TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS custom_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_timestamp TEXT NOT NULL,
                    tickers TEXT NOT NULL,
                    ai_commentary TEXT,
                    signals_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    user_email TEXT,
                    event TEXT NOT NULL,
                    props TEXT
                )
            """)
            # Durable ML paper-trading log - unlike scans/signals, rows here
            # are NEVER purged by SCAN_HISTORY_RETENTION_DAYS, since a
            # prediction's outcome may not be known for up to max_days after
            # it was logged. See ml/paper_trade.py.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ml_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    label_kind TEXT NOT NULL,
                    ml_confidence REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_index_price REAL,
                    tp_pct REAL NOT NULL,
                    sl_pct REAL NOT NULL,
                    max_days INTEGER NOT NULL,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    outcome INTEGER,
                    resolved_date TEXT,
                    created_at TEXT NOT NULL,
                    sector TEXT,
                    xgb_score REAL,
                    logistic_score REAL,
                    calibrated_probability REAL,
                    lift_vs_baseline REAL,
                    rank_all INTEGER,
                    universe_size INTEGER,
                    rank_shortlist INTEGER,
                    atr_pct REAL,
                    volatility_20d REAL,
                    momentum_5d REAL,
                    momentum_20d REAL,
                    momentum_60d REAL,
                    avg_traded_value_20d REAL,
                    market_regime_json TEXT,
                    realized_return REAL,
                    days_held REAL,
                    mfe_pct REAL,
                    mae_pct REAL
                )
            """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_ml_predictions_unique
                ON ml_predictions(prediction_date, ticker, model_path)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ml_predictions_resolved
                ON ml_predictions(resolved)
            """)

            # Shadow tracking (see ml/shadow_picks.py): what alternative
            # scoring versions WOULD have picked on each scan date, next to
            # the app's real top 15, so they can be compared on fresh data.
            # Never purged, never shown on the Shortlist - read-only research.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_picks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_date TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    ticker TEXT NOT NULL,
                    score REAL,
                    live_score REAL,
                    close REAL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_shadow_picks_unique
                ON shadow_picks(scan_date, variant, ticker)
            """)

            # Full ML-2 / 70-30 ranking of every stock in the dip pool for a
            # shadow scan date (shadow_picks above only keeps each top 15),
            # so the Shortlist can show "#23" for a stock outside the
            # combined top 15. Display only - never fed back into scoring.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_ranks (
                    scan_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    live_score REAL,
                    ml_rank REAL,
                    blend70_score REAL,
                    blend70_rank INTEGER,
                    pool_size INTEGER,
                    PRIMARY KEY (scan_date, ticker)
                )
            """)

            # Market breadth per shadow scan date (ml/shadow_picks.py): share of
            # the scan universe above its 200-day average. Drives the Shortlist's
            # "weak market" banner (backtest: dips bought in weak weeks did far better).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_state (
                    scan_date TEXT PRIMARY KEY,
                    breadth200 REAL,
                    stocks INTEGER,
                    created_at TEXT NOT NULL
                )
            """)

            # One row per app scan (keyed by the app's scan_date): whether
            # the background ML-2 shadow run is still running, done or
            # failed - drives the Shortlist health bar and auto-refresh.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_runs (
                    run_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    shadow_scan_date TEXT,
                    message TEXT,
                    updated_at TEXT NOT NULL
                )
            """)

            # Migration: add sector_outlook to a scans table created before
            # the sector-trend panel existed.
            existing_scan_cols = {row["name"] for row in conn.execute("PRAGMA table_info(scans)")}
            if "sector_outlook" not in existing_scan_cols:
                conn.execute("ALTER TABLE scans ADD COLUMN sector_outlook TEXT")
            # Migration: how many tickers actually loaded in the scan (for
            # the Shortlist health bar). NULL on scans saved before this.
            if "loaded_count" not in existing_scan_cols:
                conn.execute("ALTER TABLE scans ADD COLUMN loaded_count INTEGER")
            # Migration (18 Dec 2026): the scan's data check (stale prices, odd jumps, failed
            # stocks) as JSON, for the health bar. NULL on older scans.
            if "data_issues" not in existing_scan_cols:
                conn.execute("ALTER TABLE scans ADD COLUMN data_issues TEXT")

            # Migration: add status to a table created by an older version.
            existing_user_cols = {row["name"] for row in conn.execute("PRAGMA table_info(authorized_users)")}
            if "status" not in existing_user_cols:
                conn.execute("ALTER TABLE authorized_users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")

            # Migration: add new columns to a signals table created by an
            # older version of this app, which won't have them yet.
            existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(signals)")}
            for col, col_type in (
                ("week52_high", "REAL"),
                ("week52_low", "REAL"),
                ("pct_from_52w_high", "REAL"),
                ("macd_pattern", "TEXT"),
                ("volume_ratio", "REAL"),
                ("avg_volume_20", "REAL"),
                ("sector", "TEXT"),
                ("macd_hist_direction", "TEXT"),
                ("buy_pct", "REAL"),
                ("sell_pct", "REAL"),
                ("sector_trend_pct", "REAL"),
                ("prev_session_date", "TEXT"),
                ("prev_session_open", "REAL"),
                ("prev_session_close", "REAL"),
                ("score_breakdown", "TEXT"),
            ):
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {col_type}")

            # Migration: add Phase 3 forward-validation columns to an
            # ml_predictions table created before they existed.
            existing_ml_cols = {row["name"] for row in conn.execute("PRAGMA table_info(ml_predictions)")}
            for col, col_type in (
                ("sector", "TEXT"),
                ("xgb_score", "REAL"),
                ("logistic_score", "REAL"),
                ("calibrated_probability", "REAL"),
                ("lift_vs_baseline", "REAL"),
                ("rank_all", "INTEGER"),
                ("universe_size", "INTEGER"),
                ("rank_shortlist", "INTEGER"),
                ("atr_pct", "REAL"),
                ("volatility_20d", "REAL"),
                ("momentum_5d", "REAL"),
                ("momentum_20d", "REAL"),
                ("momentum_60d", "REAL"),
                ("avg_traded_value_20d", "REAL"),
                ("market_regime_json", "TEXT"),
                ("realized_return", "REAL"),
                ("days_held", "REAL"),
                ("mfe_pct", "REAL"),
                ("mae_pct", "REAL"),
            ):
                if col not in existing_ml_cols:
                    conn.execute(f"ALTER TABLE ml_predictions ADD COLUMN {col} {col_type}")
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to initialize database: {e}")
        raise


def _run_atomic(conn, stmts):
    """Executes a list of (sql, params) statements as a single all-or-nothing
    unit. On Turso this goes through _TursoConnection.execute_batch (the
    Hrana batch API - real atomicity over HTTP, since individual execute()
    calls there commit immediately and can't be rolled back, see
    _TursoConnection's docstring). On local SQLite, get_connection()'s own
    commit()/rollback() already makes the surrounding `with` block atomic,
    so this just runs the statements in order."""
    if isinstance(conn, _TursoConnection):
        conn.execute_batch(stmts)
    else:
        for sql, params in stmts:
            conn.execute(sql, params)


def save_scan_results(shortlist_df, ai_commentary, universe_size, sector_trend_df=None, sector_outlook=None,
                      loaded_count=None, data_issues=None):
    """
    Persists a scan's shortlist + AI commentary + sector trend/outlook under
    today's date.

    Re-running the pipeline on the same calendar date deletes the previous
    signals/sector_trends for that date and overwrites the scan row, so the
    user never accumulates duplicate alerts for the same day.

    sector_trend_df (columns: strategy.SECTOR_TREND_COLUMNS) and
    sector_outlook (str, the LLM's sector-rotation commentary) are optional
    so older/simpler callers (e.g. a bare shortlist save) still work -
    sector_outlook stays NULL and no sector_trends rows are written.

    All statements (today's delete+inserts, plus pruning old scans past
    SCAN_HISTORY_RETENTION_DAYS) are built up front and only then executed
    as one atomic batch (see _run_atomic) - so a bad value in one shortlist
    row raises before anything touches the DB, and a mid-write failure
    (e.g. a network blip) can't leave today's signals deleted but only
    partially replaced.

    Returns the scan_date (YYYY-MM-DD) the results were saved under.
    """
    scan_date = datetime.now().strftime("%Y-%m-%d")
    scan_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    stmts = [
        ("DELETE FROM signals WHERE scan_date = ?", (scan_date,)),
        ("DELETE FROM sector_trends WHERE scan_date = ?", (scan_date,)),
        (
            """
            INSERT OR REPLACE INTO scans
                (scan_date, scan_timestamp, ai_commentary, universe_size, shortlist_size, sector_outlook,
                 loaded_count, data_issues)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (scan_date, scan_timestamp, ai_commentary, universe_size, len(shortlist_df), sector_outlook,
             None if loaded_count is None else int(loaded_count),
             None if data_issues is None else json.dumps(data_issues)),
        ),
    ]

    if sector_trend_df is not None:
        for _, row in sector_trend_df.iterrows():
            stmts.append((
                """
                INSERT INTO sector_trends (scan_date, sector, trend_week_pct, trend_month_pct)
                VALUES (?, ?, ?, ?)
                """,
                (scan_date, row["sector"], float(row["trend_week_pct"]), float(row["trend_month_pct"])),
            ))

    for _, row in shortlist_df.iterrows():
        stmts.append((
            """
            INSERT INTO signals (
                scan_date, ticker, sector, close_price, rsi, macd_line, macd_signal,
                macd_hist, macd_hist_direction, nearest_fib_level, nearest_fib_price,
                fib_distance_pct, fib_high, fib_low, week52_high, week52_low,
                pct_from_52w_high, macd_pattern, volume_ratio, avg_volume_20,
                buy_pct, sell_pct, sector_trend_pct, prev_session_date,
                prev_session_open, prev_session_close, score, reasons, score_breakdown
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_date,
                row["ticker"],
                row["sector"],
                float(row["close"]),
                float(row["rsi"]),
                float(row["macd_line"]),
                float(row["macd_signal"]),
                float(row["macd_hist"]),
                row["macd_hist_direction"],
                row["nearest_fib_level"],
                float(row["nearest_fib_price"]),
                float(row["fib_distance_pct"]),
                float(row["fib_high"]),
                float(row["fib_low"]),
                float(row["week52_high"]),
                float(row["week52_low"]),
                float(row["pct_from_52w_high"]),
                row["macd_pattern"],
                float(row["volume_ratio"]),
                float(row["avg_volume_20"]),
                float(row["buy_pct"]),
                float(row["sell_pct"]),
                float(row["sector_trend_pct"]),
                row["prev_session_date"],
                float(row["prev_session_open"]),
                float(row["prev_session_close"]),
                int(row["score"]),
                json.dumps(row["reasons"]),
                json.dumps(row["score_breakdown"]),
            ),
        ))

    try:
        with get_connection() as conn:
            # Keep only the SCAN_HISTORY_RETENTION_DAYS most recent scan
            # dates - older scans (and their signals) are deleted so the
            # day-over-day diff and score-history sparkline always have a
            # bounded amount of data to read. Computed from the pre-write
            # state (today's date excluded, in case this is a same-day
            # re-run) since today's own INSERT hasn't happened yet - today
            # always occupies one slot of the retention budget.
            existing_dates = [
                r["scan_date"] for r in conn.execute(
                    "SELECT scan_date FROM scans ORDER BY scan_date DESC"
                ).fetchall()
            ]
            other_dates = [d for d in existing_dates if d != scan_date]
            old_dates = other_dates[max(0, config.SCAN_HISTORY_RETENTION_DAYS - 1):]
            for old_date in old_dates:
                stmts.append(("DELETE FROM signals WHERE scan_date = ?", (old_date,)))
                stmts.append(("DELETE FROM sector_trends WHERE scan_date = ?", (old_date,)))
                stmts.append(("DELETE FROM scans WHERE scan_date = ?", (old_date,)))

            _run_atomic(conn, stmts)
        return scan_date
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save scan results: {e}")
        raise


def get_cached_ai_commentary(prompt_hash):
    """
    Returns a previously-generated AI commentary for this exact prompt, but
    only if it was generated earlier TODAY - entries from a previous day are
    treated as stale (a new trading session has started, so even an
    identical-looking prompt should get a fresh take) and are ignored here.
    Returns None on a cache miss (no entry, or entry is from a prior day).
    """
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT commentary FROM ai_commentary_cache "
                "WHERE prompt_hash = ? AND created_at LIKE ?",
                (prompt_hash, f"{today}%"),
            ).fetchone()
        return row["commentary"] if row else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to read AI commentary cache: {e}")
        return None


def save_ai_commentary_cache(prompt_hash, commentary):
    """
    Stores an AI commentary result so an identical prompt later today can
    reuse it, and deletes any entries left over from previous days (they're
    stale - see get_cached_ai_commentary).
    """
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ai_commentary_cache (prompt_hash, commentary, created_at)
                VALUES (?, ?, ?)
                """,
                (prompt_hash, commentary, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.execute(
                "DELETE FROM ai_commentary_cache WHERE created_at NOT LIKE ?",
                (f"{today}%",),
            )
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to write AI commentary cache: {e}")


def _rows_to_signals_df(signal_rows):
    records = []
    for r in signal_rows:
        rec = dict(r)
        try:
            rec["reasons"] = json.loads(rec["reasons"]) if rec["reasons"] else []
        except (TypeError, json.JSONDecodeError):
            rec["reasons"] = []
        try:
            rec["score_breakdown"] = json.loads(rec["score_breakdown"]) if rec.get("score_breakdown") else {}
        except (TypeError, json.JSONDecodeError):
            rec["score_breakdown"] = {}
        # Stored as close_price in SQLite; rename to match strategy.py's "close"
        # so callers can treat live and DB-loaded shortlists identically.
        rec["close"] = rec.pop("close_price")
        records.append(rec)
    return pd.DataFrame(records)


@st.cache_data(ttl=300, show_spinner="Loading latest scan...")
def get_latest_scan():
    """Returns (scan_date, ai_commentary, signals_df) for the most recent scan, or None."""
    try:
        with get_connection() as conn:
            scan_row = conn.execute(
                "SELECT * FROM scans ORDER BY scan_date DESC LIMIT 1"
            ).fetchone()
            if scan_row is None:
                return None

            signal_rows = conn.execute(
                "SELECT * FROM signals WHERE scan_date = ? ORDER BY score DESC",
                (scan_row["scan_date"],),
            ).fetchall()

        return scan_row["scan_date"], scan_row["ai_commentary"], _rows_to_signals_df(signal_rows)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch latest scan: {e}")
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_available_scan_dates():
    """Returns all scan dates (YYYY-MM-DD), most recent first."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT scan_date FROM scans ORDER BY scan_date DESC"
            ).fetchall()
        return [r["scan_date"] for r in rows]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch scan dates: {e}")
        return []


@st.cache_data(ttl=300, show_spinner=False)
def get_scan_timestamps():
    """Returns {scan_date: scan_timestamp} for display labels in the date selector."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT scan_date, scan_timestamp FROM scans ORDER BY scan_date DESC"
            ).fetchall()
        return {r["scan_date"]: r["scan_timestamp"] for r in rows}
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch scan timestamps: {e}")
        return {}


@st.cache_data(ttl=300, show_spinner=False)
def get_score_history(tickers, as_of_date):
    """
    Returns {ticker: [score, ...]} for each of `tickers`, oldest-first, over
    every retained scan up to and including `as_of_date` (see
    SCAN_HISTORY_RETENTION_DAYS) - used for the Shortlist tab's score-history
    sparkline. Tickers with no history return an empty list.
    """
    if not tickers:
        return {}
    placeholders = ",".join("?" * len(tickers))
    try:
        with get_connection() as conn:
            rows = conn.execute(
                f"SELECT scan_date, ticker, score FROM signals "
                f"WHERE ticker IN ({placeholders}) AND scan_date <= ? "
                f"ORDER BY scan_date ASC",
                (*tickers, as_of_date),
            ).fetchall()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch score history: {e}")
        return {ticker: [] for ticker in tickers}

    history = {ticker: [] for ticker in tickers}
    for r in rows:
        history[r["ticker"]].append(r["score"])
    return history


@st.cache_data(ttl=300, show_spinner="Loading scan...")
def get_scan_by_date(scan_date):
    """Returns (scan_date, ai_commentary, signals_df) for a specific date, or None."""
    try:
        with get_connection() as conn:
            scan_row = conn.execute(
                "SELECT * FROM scans WHERE scan_date = ?", (scan_date,)
            ).fetchone()
            if scan_row is None:
                return None

            signal_rows = conn.execute(
                "SELECT * FROM signals WHERE scan_date = ? ORDER BY score DESC",
                (scan_date,),
            ).fetchall()

        return scan_row["scan_date"], scan_row["ai_commentary"], _rows_to_signals_df(signal_rows)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch scan for {scan_date}: {e}")
        return None


SECTOR_TRENDS_COLUMNS = ["sector", "trend_week_pct", "trend_month_pct"]


@st.cache_data(ttl=300, show_spinner=False)
def get_sector_trends(scan_date):
    """
    Returns a DataFrame (columns: SECTOR_TRENDS_COLUMNS) of every sector's
    average week/month return for this scan date, sorted strongest week
    first - covers every sector in the full scan universe, not just the
    ones present in that date's shortlist (see
    strategy.generate_shortlist's sector_trend_df). Empty DataFrame (with
    columns) on error or no rows.
    """
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT sector, trend_week_pct, trend_month_pct FROM sector_trends "
                "WHERE scan_date = ? ORDER BY trend_week_pct DESC",
                (scan_date,),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=SECTOR_TRENDS_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch sector trends for {scan_date}: {e}")
        return pd.DataFrame(columns=SECTOR_TRENDS_COLUMNS)


@st.cache_data(ttl=300, show_spinner=False)
def get_sector_outlook(scan_date):
    """Returns the cached AI sector-rotation commentary for this scan date, or None."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT sector_outlook FROM scans WHERE scan_date = ?", (scan_date,)
            ).fetchone()
        return row["sector_outlook"] if row else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch sector outlook for {scan_date}: {e}")
        return None


def is_user_authorized(email):
    """Returns True if this email currently has active access."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM authorized_users WHERE email = ? AND status = 'active'", (email,)
            ).fetchone()
        return row is not None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to check authorized user {email}: {e}")
        return False


def get_user_status(email):
    """Returns 'active', 'revoked', or None if this email has never registered."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status FROM authorized_users WHERE email = ?", (email,)
            ).fetchone()
        return row["status"] if row else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to get status for {email}: {e}")
        return None


def get_authorized_user_count():
    """Returns the number of emails with currently-active access (toward AUTH_MAX_USERS)."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM authorized_users WHERE status = 'active'"
            ).fetchone()
        return row["n"]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to count authorized users: {e}")
        return 0


def register_user(email, name):
    """
    Grants a new email active access (counts toward AUTH_MAX_USERS). Safe to
    call even if the email is already registered - existing rows (including
    previously-revoked ones) are left as-is.
    """
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO authorized_users (email, name, first_login, status) "
                "VALUES (?, ?, ?, 'active')",
                (email, name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to register user {email}: {e}")
        raise


@st.cache_data(ttl=60, show_spinner=False)
def get_all_authorized_users():
    """Returns all registered users (active and revoked) as a list of dicts, oldest first."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT email, name, first_login, status FROM authorized_users ORDER BY first_login ASC"
            ).fetchall()
        return [dict(r) for r in rows]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch authorized users: {e}")
        return []


def revoke_user(email):
    """Revokes a user's access - they'll be signed out on their next interaction
    and their slot frees up for someone else."""
    try:
        with get_connection() as conn:
            conn.execute("UPDATE authorized_users SET status = 'revoked' WHERE email = ?", (email,))
        get_all_authorized_users.clear()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to revoke user {email}: {e}")
        raise


def restore_user(email):
    """Restores a previously-revoked user's access."""
    try:
        with get_connection() as conn:
            conn.execute("UPDATE authorized_users SET status = 'active' WHERE email = ?", (email,))
        get_all_authorized_users.clear()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to restore user {email}: {e}")
        raise


@st.cache_data(ttl=60, show_spinner=False)
def get_watchlist(user_email):
    """Returns the set of tickers this user has pinned, most-recently-added last."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT ticker FROM watchlist WHERE user_email = ? ORDER BY added_at ASC",
                (user_email,),
            ).fetchall()
        return [r["ticker"] for r in rows]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch watchlist for {user_email}: {e}")
        return []


def add_to_watchlist(user_email, ticker):
    """Pins a ticker for this user. Safe to call if already pinned (no-op)."""
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO watchlist (user_email, ticker, added_at) VALUES (?, ?, ?)",
                (user_email, ticker, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
        get_watchlist.clear()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to add {ticker} to watchlist for {user_email}: {e}")
        raise


def remove_from_watchlist(user_email, ticker):
    """Unpins a ticker for this user. Safe to call if not pinned (no-op)."""
    try:
        with get_connection() as conn:
            conn.execute(
                "DELETE FROM watchlist WHERE user_email = ? AND ticker = ?",
                (user_email, ticker),
            )
        get_watchlist.clear()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to remove {ticker} from watchlist for {user_email}: {e}")
        raise


def get_mf_category(category):
    """(data_json, fetched_at) for a saved fund category, or None."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT data_json, fetched_at FROM mf_category_data WHERE category = ?",
                               (category,)).fetchone()
        return (row["data_json"], row["fetched_at"]) if row else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to read saved fund data for {category}: {e}")
        return None


def save_mf_category(category, data_json, fetched_at):
    with get_connection() as conn:
        conn.execute("INSERT OR REPLACE INTO mf_category_data (category, data_json, fetched_at) VALUES (?, ?, ?)",
                     (category, data_json, fetched_at))


def get_mf_portfolio(user_email):
    """This user's saved portfolio ({"holdings": [...], "settings": {...}}), or None."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT data_json FROM mf_portfolios WHERE user_email = ?",
                               (user_email,)).fetchone()
        return json.loads(row["data_json"]) if row else None
    except (*_DB_ERRORS, ValueError) as e:
        print(f"[db_handler] Failed to load MF portfolio for {user_email}: {e}")
        return None


def save_mf_portfolio(user_email, data):
    """Saves (replaces) this user's portfolio. Returns the saved time, or raises on DB failure."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO mf_portfolios (user_email, data_json, updated_at) VALUES (?, ?, ?)",
            (user_email, json.dumps({**data, "saved_at": now}), now),
        )
    return now


MY_TRADES_COLUMNS = ["id", "ticker", "buy_date", "buy_price", "qty", "sell_date", "sell_price", "note", "created_at"]


def get_my_trades(user_email):
    """This user's trades (open and sold), oldest buy first, as a DataFrame (MY_TRADES_COLUMNS)."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT " + ", ".join(MY_TRADES_COLUMNS) + " FROM my_trades WHERE user_email = ? "
                "ORDER BY buy_date ASC, created_at ASC", (user_email,)).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=MY_TRADES_COLUMNS)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to load trades for {user_email}: {e}")
        return pd.DataFrame(columns=MY_TRADES_COLUMNS)


def add_my_trade(user_email, ticker, buy_date, buy_price, qty, note=""):
    """Records a buy. Returns its id; raises on DB failure."""
    import uuid
    trade_id = uuid.uuid4().hex
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO my_trades (id, user_email, ticker, buy_date, buy_price, qty, note, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (trade_id, user_email, ticker, str(buy_date), float(buy_price), float(qty), note or "",
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    return trade_id


def sell_my_trade(user_email, trade_id, sell_date, sell_price):
    """Marks a trade sold (or, with sell_date None, open again). Raises on DB failure."""
    with get_connection() as conn:
        conn.execute("UPDATE my_trades SET sell_date = ?, sell_price = ? WHERE id = ? AND user_email = ?",
                     (None if sell_date is None else str(sell_date),
                      None if sell_price is None else float(sell_price), trade_id, user_email))


def delete_my_trade(user_email, trade_id):
    """Removes a trade entered by mistake. Raises on DB failure."""
    with get_connection() as conn:
        conn.execute("DELETE FROM my_trades WHERE id = ? AND user_email = ?", (trade_id, user_email))


def save_custom_analysis(tickers, signals_df, ai_commentary):
    """Persists a custom analysis run. Keeps the most recent SCAN_HISTORY_RETENTION_DAYS entries."""
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tickers_json = json.dumps(tickers)
    signals_json = json.dumps(
        signals_df.to_dict(orient="records") if not signals_df.empty else []
    )
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO custom_analyses (run_timestamp, tickers, ai_commentary, signals_json) "
                "VALUES (?, ?, ?, ?)",
                (run_timestamp, tickers_json, ai_commentary, signals_json),
            )
            old_ids = [
                r["id"] for r in conn.execute(
                    "SELECT id FROM custom_analyses ORDER BY id DESC"
                ).fetchall()
            ][config.SCAN_HISTORY_RETENTION_DAYS:]
            for old_id in old_ids:
                conn.execute("DELETE FROM custom_analyses WHERE id = ?", (old_id,))
        return run_timestamp
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save custom analysis: {e}")
        raise


@st.cache_data(ttl=300, show_spinner=False)
def get_available_custom_analyses():
    """Returns [(id, run_timestamp, tickers_list), ...] most recent first."""
    try:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, run_timestamp, tickers FROM custom_analyses ORDER BY id DESC"
            ).fetchall()
        return [(r["id"], r["run_timestamp"], json.loads(r["tickers"])) for r in rows]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch custom analyses: {e}")
        return []


@st.cache_data(ttl=300, show_spinner=False)
def get_custom_analysis_by_id(analysis_id):
    """Returns (tickers, signals_df, ai_commentary) for a saved custom analysis, or None."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM custom_analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            return None
        tickers = json.loads(row["tickers"])
        records = json.loads(row["signals_json"])
        signals_df = pd.DataFrame(records) if records else pd.DataFrame()
        return tickers, signals_df, row["ai_commentary"]
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch custom analysis {analysis_id}: {e}")
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_event_summary():
    """Returns (counts_by_event, recent_events) for the Admin analytics panel.

    counts_by_event — {event_name: total_count}
    recent_events   — list of dicts [{ts, user_email, event, props}], newest first, limit 30
    """
    try:
        with get_connection() as conn:
            count_rows = conn.execute(
                "SELECT event, COUNT(*) AS cnt FROM events GROUP BY event ORDER BY cnt DESC"
            ).fetchall()
            recent_rows = conn.execute(
                "SELECT ts, user_email, event, props FROM events ORDER BY ts DESC LIMIT 30"
            ).fetchall()
        counts = {r["event"]: r["cnt"] for r in count_rows}
        recent = [
            {
                "Time": r["ts"][:19].replace("T", " "),
                "User": r["user_email"] or "—",
                "Event": r["event"],
                "Props": r["props"],
            }
            for r in recent_rows
        ]
        return counts, recent
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch event summary: {e}")
        return {}, []


def log_event(user_email, event, props=None):
    """Fire-and-forget analytics event. Never raises — analytics must never crash the app."""
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO events (ts, user_email, event, props) VALUES (?,?,?,?)",
                (datetime.now().isoformat(), user_email or "", event, json.dumps(props or {})),
            )
    except Exception as e:
        print(f"[db_handler] log_event failed silently: {e}")


def delete_custom_analysis(analysis_id):
    """Permanently deletes a custom analysis by id."""
    try:
        with get_connection() as conn:
            conn.execute("DELETE FROM custom_analyses WHERE id = ?", (analysis_id,))
        get_available_custom_analyses.clear()
        get_custom_analysis_by_id.clear()
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to delete custom analysis {analysis_id}: {e}")
        raise


def has_predictions_for(prediction_date, model_path):
    """True if ml_predictions already has at least one row for this (prediction_date, model_path) - lets ml/paper_trade.py skip the expensive feature-build+inference work on a same-day re-run."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM ml_predictions WHERE prediction_date = ? AND model_path = ? LIMIT 1",
                (prediction_date, model_path),
            ).fetchone()
        return row is not None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to check ml_predictions for {prediction_date}: {e}")
        return False


def save_ml_predictions(rows):
    """
    Persists a batch of ML paper-trade picks. Each row is a dict with keys
    matching the ml_predictions columns (prediction_date, ticker, model_path,
    label_kind, ml_confidence, entry_price, entry_index_price, tp_pct,
    sl_pct, max_days, created_at, plus the Phase 3 forward-validation
    fields: sector, xgb_score, logistic_score, calibrated_probability,
    lift_vs_baseline, rank_all, universe_size, rank_shortlist, atr_pct,
    volatility_20d, momentum_5d, momentum_20d, momentum_60d,
    avg_traded_value_20d, market_regime_json - all optional/None-able, so
    older callers or single-model bundles without a logistic component
    still work). INSERT OR IGNORE against the (prediction_date, ticker,
    model_path) unique index, so re-saving the same day's picks (e.g. a
    second "Run Full Scan Now" click) is a safe no-op rather than a
    duplicate or an overwrite.

    Returns the number of rows attempted (not the number actually inserted -
    the underlying libsql/sqlite3 cursor types used by get_connection()
    don't expose a portable rowcount across both backends).
    """
    if not rows:
        return 0

    def _f(r, key):
        v = r.get(key)
        return None if v is None else float(v)

    def _i(r, key):
        v = r.get(key)
        return None if v is None else int(v)

    try:
        with get_connection() as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ml_predictions (
                        prediction_date, ticker, model_path, label_kind, ml_confidence,
                        entry_price, entry_index_price, tp_pct, sl_pct, max_days,
                        resolved, created_at, sector, xgb_score, logistic_score,
                        calibrated_probability, lift_vs_baseline, rank_all, universe_size,
                        rank_shortlist, atr_pct, volatility_20d, momentum_5d, momentum_20d,
                        momentum_60d, avg_traded_value_20d, market_regime_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["prediction_date"], r["ticker"], r["model_path"], r["label_kind"],
                        float(r["ml_confidence"]), float(r["entry_price"]),
                        _f(r, "entry_index_price"),
                        float(r["tp_pct"]), float(r["sl_pct"]), int(r["max_days"]),
                        r["created_at"], r.get("sector"),
                        _f(r, "xgb_score"), _f(r, "logistic_score"),
                        _f(r, "calibrated_probability"), _f(r, "lift_vs_baseline"),
                        _i(r, "rank_all"), _i(r, "universe_size"), _i(r, "rank_shortlist"),
                        _f(r, "atr_pct"), _f(r, "volatility_20d"),
                        _f(r, "momentum_5d"), _f(r, "momentum_20d"), _f(r, "momentum_60d"),
                        _f(r, "avg_traded_value_20d"), r.get("market_regime_json"),
                    ),
                )
        return len(rows)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save ml_predictions: {e}")
        raise


def get_pending_ml_predictions():
    """Returns all unresolved ml_predictions rows as a DataFrame (empty DataFrame on error or none pending)."""
    try:
        with get_connection() as conn:
            rows = conn.execute("SELECT * FROM ml_predictions WHERE resolved = 0").fetchall()
        return pd.DataFrame([dict(r) for r in rows])
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch pending ml_predictions: {e}")
        return pd.DataFrame()


ML_PREDICTIONS_COLUMNS = [
    "id", "prediction_date", "ticker", "model_path", "label_kind", "ml_confidence",
    "entry_price", "entry_index_price", "tp_pct", "sl_pct", "max_days", "resolved",
    "outcome", "resolved_date", "created_at", "sector", "xgb_score", "logistic_score",
    "calibrated_probability", "lift_vs_baseline", "rank_all", "universe_size",
    "rank_shortlist", "atr_pct", "volatility_20d", "momentum_5d", "momentum_20d",
    "momentum_60d", "avg_traded_value_20d", "market_regime_json", "realized_return",
    "days_held", "mfe_pct", "mae_pct",
]


def get_all_ml_predictions(model_path=None):
    """
    Returns every ml_predictions row (resolved and pending) as a DataFrame,
    for forward-validation analysis (see ml.forward_validation) rather than
    the resolver's own working set. Optionally filtered to one model_path -
    the frozen model's live results shouldn't be silently pooled with an
    older model's (e.g. v7's) history. Always carries the full column set
    (see ML_PREDICTIONS_COLUMNS) even with zero matching rows - a bare
    `pd.DataFrame([])` has no columns at all, which breaks any caller doing
    `df["resolved"]` on a brand-new model with nothing logged yet. Empty
    DataFrame (with columns) on error or no rows.

    model_path is normalized (os.path.normpath) before the lookup:
    ml.paper_trade stores it via os.path.join (backslashes on Windows), but
    app.py's model picker builds its path from glob.glob("ml/models/...")
    (forward slashes even on Windows) - a plain string-equality WHERE would
    silently match zero rows for every model on Windows without this.
    """
    try:
        with get_connection() as conn:
            if model_path is None:
                rows = conn.execute("SELECT * FROM ml_predictions").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ml_predictions WHERE model_path = ?", (os.path.normpath(model_path),)
                ).fetchall()
        if not rows:
            return pd.DataFrame(columns=ML_PREDICTIONS_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch ml_predictions: {e}")
        return pd.DataFrame(columns=ML_PREDICTIONS_COLUMNS)


def mark_ml_predictions_resolved(updates):
    """
    updates: list of {"id": int, "outcome": 0 or 1, "resolved_date": "YYYY-MM-DD",
    "realized_return": float|None, "days_held": float|None, "mfe_pct": float|None,
    "mae_pct": float|None} - the last four are optional (older/absolute-label
    predictions resolved without the detailed excursion data stay NULL).
    Batched in one connection block (all-or-nothing per call, matching this
    module's other multi-row writers like save_scan_results()).
    """
    if not updates:
        return
    try:
        with get_connection() as conn:
            for u in updates:
                conn.execute(
                    """
                    UPDATE ml_predictions
                    SET resolved = 1, outcome = ?, resolved_date = ?,
                        realized_return = ?, days_held = ?, mfe_pct = ?, mae_pct = ?
                    WHERE id = ?
                    """,
                    (
                        int(u["outcome"]), u["resolved_date"],
                        None if u.get("realized_return") is None else float(u["realized_return"]),
                        None if u.get("days_held") is None else float(u["days_held"]),
                        None if u.get("mfe_pct") is None else float(u["mfe_pct"]),
                        None if u.get("mae_pct") is None else float(u["mae_pct"]),
                        int(u["id"]),
                    ),
                )
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to mark ml_predictions resolved: {e}")
        raise


SHADOW_PICKS_COLUMNS = ["id", "scan_date", "variant", "rank", "ticker", "score", "live_score", "close", "created_at"]


def has_shadow_picks_for(scan_date):
    """True if shadow_picks already has rows for this scan_date (lets ml/shadow_picks.py skip a same-day re-run)."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT 1 FROM shadow_picks WHERE scan_date = ? LIMIT 1", (scan_date,)).fetchone()
        return row is not None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to check shadow_picks for {scan_date}: {e}")
        return False


def save_shadow_picks(rows):
    """
    Persists one scan date's shadow top-N lists. Each row: scan_date, variant,
    rank, ticker, score, live_score, close, created_at. INSERT OR IGNORE
    against (scan_date, variant, ticker), so a re-run is a safe no-op.
    """
    if not rows:
        return 0

    def _f(v):
        return None if v is None or (isinstance(v, float) and v != v) else float(v)

    try:
        with get_connection() as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO shadow_picks
                        (scan_date, variant, rank, ticker, score, live_score, close, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (r["scan_date"], r["variant"], int(r["rank"]), r["ticker"],
                     _f(r.get("score")), _f(r.get("live_score")), _f(r.get("close")), r["created_at"]),
                )
        return len(rows)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save shadow_picks: {e}")
        raise


def get_shadow_picks():
    """Every shadow_picks row as a DataFrame (empty DataFrame with columns on error / none)."""
    try:
        with get_connection() as conn:
            rows = conn.execute("SELECT * FROM shadow_picks").fetchall()
        if not rows:
            return pd.DataFrame(columns=SHADOW_PICKS_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch shadow_picks: {e}")
        return pd.DataFrame(columns=SHADOW_PICKS_COLUMNS)


def get_shadow_picks_near(scan_date, max_days_back=4):
    """
    Shadow picks recorded for the latest shadow scan_date on or before
    `scan_date` (YYYY-MM-DD) and at most `max_days_back` calendar days
    earlier - the shadow log is keyed by the price data's last bar date,
    which can trail the app's scan date (e.g. a weekend scan). Empty
    DataFrame (with columns) if none.
    """
    try:
        lo = (pd.Timestamp(scan_date) - pd.Timedelta(days=max_days_back)).strftime("%Y-%m-%d")
        with get_connection() as conn:
            d = conn.execute(
                "SELECT MAX(scan_date) AS d FROM shadow_picks WHERE scan_date <= ? AND scan_date >= ?",
                (str(scan_date), lo),
            ).fetchone()
            if d is None or d["d"] is None:
                return pd.DataFrame(columns=SHADOW_PICKS_COLUMNS)
            rows = conn.execute("SELECT * FROM shadow_picks WHERE scan_date = ?", (d["d"],)).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame(columns=SHADOW_PICKS_COLUMNS)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch shadow_picks near {scan_date}: {e}")
        return pd.DataFrame(columns=SHADOW_PICKS_COLUMNS)


def get_scan_meta(scan_date):
    """
    {scan_timestamp, universe_size, loaded_count} for one scan date (uncached
    - a single tiny row, read by the Shortlist health bar). Empty dict if the
    scan isn't found. loaded_count is None for scans saved before it existed.
    """
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM scans WHERE scan_date = ?", (scan_date,)).fetchone()
        if row is None:
            return {}
        row = dict(row)
        out = {k: row.get(k) for k in ("scan_timestamp", "universe_size", "loaded_count")}
        try:
            out["data_issues"] = json.loads(row["data_issues"]) if row.get("data_issues") else None
        except (TypeError, ValueError):
            out["data_issues"] = None
        return out
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch scan meta for {scan_date}: {e}")
        return {}


SHADOW_RANKS_COLUMNS = ["scan_date", "ticker", "live_score", "ml_rank", "blend70_score", "blend70_rank", "pool_size"]


def save_shadow_ranks(rows):
    """Full 70/30 ranking of one shadow scan date (see ml/shadow_picks.py). INSERT OR IGNORE, so a re-run is a no-op."""
    if not rows:
        return 0

    def _f(v):
        return None if v is None or (isinstance(v, float) and v != v) else float(v)

    try:
        with get_connection() as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO shadow_ranks
                        (scan_date, ticker, live_score, ml_rank, blend70_score, blend70_rank, pool_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (r["scan_date"], r["ticker"], _f(r.get("live_score")), _f(r.get("ml_rank")),
                     _f(r.get("blend70_score")),
                     None if r.get("blend70_rank") is None else int(r["blend70_rank"]),
                     None if r.get("pool_size") is None else int(r["pool_size"])),
                )
        return len(rows)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save shadow_ranks: {e}")
        raise


def get_shadow_ranks(shadow_scan_date):
    """Every shadow_ranks row for one shadow scan date (empty DataFrame with columns if none / on error)."""
    try:
        with get_connection() as conn:
            rows = conn.execute("SELECT * FROM shadow_ranks WHERE scan_date = ?", (shadow_scan_date,)).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame(columns=SHADOW_RANKS_COLUMNS)
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch shadow_ranks for {shadow_scan_date}: {e}")
        return pd.DataFrame(columns=SHADOW_RANKS_COLUMNS)


def save_market_state(scan_date, breadth200, stocks):
    """Market breadth for one scan date (INSERT OR REPLACE). Never raises: the banner is optional."""
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO market_state (scan_date, breadth200, stocks, created_at) VALUES (?, ?, ?, ?)",
                (str(scan_date), None if breadth200 is None else float(breadth200), int(stocks),
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to save market_state {scan_date}: {e}")


def get_latest_market_state():
    """The newest market_state row as a dict, or None."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM market_state ORDER BY scan_date DESC LIMIT 1").fetchone()
        return dict(row) if row is not None else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch market_state: {e}")
        return None


def set_shadow_run(run_key, status, shadow_scan_date=None, message=None):
    """Records the background ML-2 shadow run's state ('running' / 'done' / 'failed') for one app scan date."""
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO shadow_runs (run_key, status, shadow_scan_date, message, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(run_key), status, shadow_scan_date, (message or "")[:500],
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to record shadow run {run_key}: {e}")


def get_shadow_run(run_key):
    """The shadow_runs row for one app scan date as a dict, or None."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM shadow_runs WHERE run_key = ?", (str(run_key),)).fetchone()
        return dict(row) if row is not None else None
    except _DB_ERRORS as e:
        print(f"[db_handler] Failed to fetch shadow run {run_key}: {e}")
        return None
