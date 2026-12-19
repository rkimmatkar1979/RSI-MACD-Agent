"""
Streamlit dashboard for SwingEdge (Nifty 100 + Midcap 150 dip-buying screen).

Run with:  streamlit run app.py
"""

import glob
import html
import io
import json
import os
import re
import time

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
import db_handler
import fundamentals
from ai_analyst import get_ai_recommendations
from scheduler import is_market_open, run_pipeline, should_auto_scan
from strategy import compute_market_regime, generate_shortlist
from ta_engine import (
    calculate_buy_sell_pressure,
    calculate_volume_metrics,
    describe_macd_pattern,
    fetch_data,
    get_chart_data,
    get_index_return,
    get_reference_session,
    nearest_fib_level,
)

def _progress_text(verb, i, total, ticker, start_time):
    """'<Verb> TICKER (i/total) — Ns elapsed, ~Ms remaining', for a progress
    bar's text= - ETA is a simple average-rate projection from elapsed time,
    not tracked per-ticker (scan time is dominated by network latency,
    which varies too much ticker-to-ticker for a fancier estimate to be
    worth it)."""
    elapsed = time.time() - start_time
    remaining = (elapsed / i) * (total - i) if i else 0
    return f"{verb} {ticker} ({i}/{total}) — {elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining"


# Shared style objects (not re-created per cell - see _write_excel_sheet)
# for the app's black-cell/white-text Excel export look.
_EXCEL_FILL = PatternFill(start_color="000000", end_color="000000", fill_type="solid")
_EXCEL_HEADER_FONT = Font(color="FFFFFF", bold=True)
_EXCEL_BODY_FONT = Font(color="FFFFFF")
_EXCEL_HEADER_ALIGN = Alignment(horizontal="center")


def _write_excel_sheet(ws, df):
    """Writes `df` into worksheet `ws`: black cells, white text, bold
    centered header row. list/dict cell values are stringified first -
    openpyxl can't store them directly (e.g. the Shortlist sheet's
    `reasons` column)."""
    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=str(col_name))
        cell.fill = _EXCEL_FILL
        cell.font = _EXCEL_HEADER_FONT
        cell.alignment = _EXCEL_HEADER_ALIGN
    for row_idx, row in enumerate(df.itertuples(index=False), 2):
        for col_idx, value in enumerate(row, 1):
            if isinstance(value, (list, dict)):
                value = str(value)
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.fill = _EXCEL_FILL
            cell.font = _EXCEL_BODY_FONT


def _text_to_df(text, column_name="Text"):
    """Splits freeform text (AI commentary/outlook markdown) into one row
    per line - a plain readable dump, not a markdown parse, for a text-only
    Excel sheet."""
    lines = (text or "Not available for this date.").split("\n")
    return pd.DataFrame({column_name: lines})


@st.cache_data(show_spinner=False)
def _build_consolidated_excel(shortlist_df, sector_trend_df, sector_outlook_text, ai_commentary_text):
    """
    One workbook, one sheet per Shortlist-tab dataset: Shortlist (every
    scanned/shortlisted stock, all computed fields), Sector Trends
    (week/month, full scan universe), AI Sector Outlook, and AI Commentary
    (per-stock write-ups) - a single "download everything" button instead
    of a separate export per section. Cached on the exact data passed in,
    so re-rendering without new data doesn't rebuild the file.
    """
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    sheets = {
        "Shortlist": shortlist_df,
        "Sector Trends": sector_trend_df,
        "AI Sector Outlook": _text_to_df(sector_outlook_text),
        "AI Commentary": _text_to_df(ai_commentary_text),
    }
    for name, df in sheets.items():
        _write_excel_sheet(wb.create_sheet(title=name[:31]), df)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


st.set_page_config(
    page_title=config.APP_TITLE,
    layout="wide",
    page_icon=config.APP_PAGE_ICON,
    # "auto" lets Streamlit decide based on viewport width - expanded on
    # desktop, collapsed on phones so the sidebar doesn't cover the whole
    # screen on first load.
    initial_sidebar_state="auto",
)

# Dark mode toggle - the widget itself lives in the sidebar (below). Its
# preference is mirrored into the plain "dark_mode_pref" key (via the
# toggle's on_change callback) rather than read directly from the widget's
# own "dark_mode" key, because the sidebar - and therefore the toggle - is
# never rendered during the "scan/analysis in progress" minimal pages below.
# A widget's session_state entry is dropped if the widget isn't instantiated
# on a run, which was silently resetting dark mode back to light once those
# pages finished. "dark_mode_pref" isn't tied to any widget, so it survives.
dark_mode = config.DARK_MODE_ENABLED and st.session_state.get("dark_mode_pref", False)

# Colour tokens shared by the CSS below, the Shortlist/Custom Analysis tables
# (pandas Styler), and the Plotly chart layouts - keeping a single
# light/dark palette here means every themed element stays in sync.
if dark_mode:
    COLOR_APP_BG = "#0E1117"
    COLOR_SECONDARY_BG = "#1C1F26"
    COLOR_TEXT = "#FAFAFA"
    COLOR_BORDER = "#FFFFFF"
    COLOR_TABLE_BG = "#FFFFFF"
    COLOR_TABLE_TEXT = "#000000"
    COLOR_TABLE_GRID = "#000000"
    PLOTLY_PAPER_BG = "#0E1117"
    PLOTLY_PLOT_BG = "#1C1F26"
    PLOTLY_FONT_COLOR = "#FAFAFA"
    PLOTLY_GRID_COLOR = "#3A3F4B"
    PLOTLY_ZERO_COLOR = "#6E7681"
    PLOTLY_ANNOTATION_BG = "rgb(30, 33, 40)"
else:
    COLOR_APP_BG = "#FAF6EC"
    COLOR_SECONDARY_BG = "#F2ECDD"
    COLOR_TEXT = "#000000"
    # A white border here would be nearly invisible against the cream/white
    # backgrounds this app uses in light mode (was #FFFFFF - looked like
    # "no border" on cards, alerts, tables, inputs). A dark, high-contrast
    # value actually delivers the flat/sharp look the CSS below intends.
    COLOR_BORDER = "#33302A"
    COLOR_TABLE_BG = "#FFFFFF"
    COLOR_TABLE_TEXT = "#000000"
    COLOR_TABLE_GRID = "#000000"
    PLOTLY_PAPER_BG = "#FAF6EC"
    PLOTLY_PLOT_BG = "#FFFDF6"
    PLOTLY_FONT_COLOR = "#000000"
    PLOTLY_GRID_COLOR = "#D0D0D0"
    PLOTLY_ZERO_COLOR = "#A0A0A0"
    PLOTLY_ANNOTATION_BG = "rgba(255, 255, 255, 0.7)"

# Pull the title up to sit ~12px below Streamlit's top header bar (default
# header height ~3.75rem), and give every "boxed" UI element (tables, alerts,
# buttons, expanders, dropdowns, inputs) a flat border with square corners
# for a consistent look across the app.
_dark_mode_css = ""
if dark_mode:
    _dark_mode_css = f"""
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    [data-testid="stHeader"], [data-testid="stBottomBlockContainer"] {{
        background-color: {COLOR_APP_BG} !important;
    }}
    [data-testid="stSidebar"] {{
        background-color: {COLOR_SECONDARY_BG} !important;
    }}
    .stApp p, .stApp span, .stApp label, .stApp div, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stMetricDelta"] {{
        color: {COLOR_TEXT} !important;
    }}
    [data-testid="stExpander"], [data-testid="stExpander"] summary,
    .stButton > button,
    [data-testid="stSegmentedControl"] label,
    div[data-baseweb="select"] > div,
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stDataFrame"] {{
        background-color: {COLOR_SECONDARY_BG} !important;
    }}
    hr {{
        border-color: {COLOR_BORDER} !important;
        border-top-width: 2px !important;
        margin-top: 0.25rem !important;
        margin-bottom: 0.25rem !important;
    }}
    /* select/multiselect dropdown popovers render in a portal outside .stApp */
    [data-baseweb="popover"], [data-baseweb="menu"] {{
        background-color: {COLOR_SECONDARY_BG} !important;
    }}
    [data-baseweb="menu"] li, [data-baseweb="menu"] * {{
        color: {COLOR_TEXT} !important;
    }}
    /* Checkbox widget border/background in dark mode */
    [data-testid="stCheckbox"] span,
    [data-testid="stCheckbox"] input + div {{
        border-color: #FFFFFF !important;
        background-color: #000000 !important;
    }}
    [data-testid="stCheckbox"] label span {{
        color: {COLOR_TEXT} !important;
    }}
    /* Scrollbar visibility in dark mode */
    ::-webkit-scrollbar {{
        width: 8px;
        height: 8px;
    }}
    ::-webkit-scrollbar-track {{
        background: #1C1F26;
    }}
    ::-webkit-scrollbar-thumb {{
        background: #555555;
        border-radius: 4px;
    }}
    ::-webkit-scrollbar-thumb:hover {{
        background: #888888;
    }}
    """

st.markdown(
    f"""
    <style>
    *, html {{ scroll-behavior: smooth; }}
    .block-container {{ padding-top: calc(3.75rem + 12px); }}
    @keyframes shimmer {{
        0% {{ background-position: -1000px 0; }}
        100% {{ background-position: 1000px 0; }}
    }}
    .shimmer-line {{
        background: linear-gradient(90deg, {COLOR_SECONDARY_BG} 25%, {COLOR_TABLE_GRID} 50%, {COLOR_SECONDARY_BG} 75%);
        background-size: 1000px 100%;
        animation: shimmer 1.5s infinite linear;
        border-radius: 3px;
        margin-bottom: 10px;
    }}

    [data-testid="stDataFrame"],
    [data-testid="stAlert"],
    [data-testid="stExpander"],
    .stButton > button,
    [data-testid="stButtonGroup"] button,
    div[data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input {{
        border-radius: 0 !important;
        border: 1px solid {COLOR_BORDER} !important;
    }}

    /* st.info/warning/error/success render their actual visible box (colour
       tint + rounded corners) in a nested stAlertContainer child, not the
       stAlert wrapper above - that wrapper is transparent with zero
       padding, so a border on it alone is invisible. Square + border the
       real box too, keeping its semantic tint (blue/red/green/yellow). */
    [data-testid="stAlertContainer"] {{
        border-radius: 0 !important;
        border: 1px solid {COLOR_BORDER} !important;
    }}

    /* Segmented control (tabs) - the "Segmented Control" testid doesn't
       actually exist in the rendered DOM (it's stButtonGroup under the
       hood), so target that directly for both the unselected and selected
       segment backgrounds/text. */
    [data-testid="stButtonGroup"] button {{
        background-color: {COLOR_SECONDARY_BG} !important;
    }}
    [data-testid="stButtonGroup"] button,
    [data-testid="stButtonGroup"] button * {{
        color: {COLOR_TEXT} !important;
    }}
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primary"] * {{
        color: white !important;
    }}
    [data-testid="stDownloadButton"] button {{
        background-color: #1565C0 !important;
        color: white !important;
        border: none !important;
    }}
    [data-testid="stDownloadButton"] button * {{
        color: white !important;
    }}
    [data-testid="stDownloadButton"] button:hover {{
        background-color: #3E1A00 !important;
        color: white !important;
    }}

    /* ---- Mobile / narrow screens (≤ 768px) ---------------------------- */
    @media (max-width: 768px) {{
        /* Tighten page padding on small screens */
        .block-container {{
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
        }}
        /* Stack every st.columns() layout vertically */
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: unset !important;
        }}
        /* Tab bar: scroll horizontally so all tabs stay on one line */
        [data-testid="stButtonGroup"] {{
            display: flex !important;
            flex-wrap: nowrap !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch;
        }}
        /* Tables: horizontal scroll rather than overflow clip */
        [data-testid="stDataFrame"] > div {{
            overflow-x: auto !important;
        }}
        /* Heatmap: allow horizontal scroll on very narrow screens */
        .stPlotlyChart > div {{
            overflow-x: auto !important;
        }}
        /* Download button stretches to full width when column stacks */
        [data-testid="stDownloadButton"] {{
            width: 100% !important;
        }}
        [data-testid="stDownloadButton"] button {{
            width: 100% !important;
        }}
    }}
    {_dark_mode_css}
    </style>
    """,
    unsafe_allow_html=True,
)

# init_db() runs idempotent CREATE TABLE/ALTER checks - with a remote Turso
# database each check is a network round-trip, so this is cached process-wide
# (st.cache_resource) to run once per app deployment rather than once per
# browser session.
@st.cache_resource(show_spinner="Initializing database...")
def _ensure_db_initialized():
    db_handler.init_db()
    return True


_ensure_db_initialized()

# ---------------------------------------------------------------------------
# Authentication - Google sign-in via Streamlit's built-in auth (requires
# Authlib + a [auth]/[auth.google] section in .streamlit/secrets.toml, see
# .streamlit/secrets.toml.example). Toggle with config.AUTH_ENABLED.
# ---------------------------------------------------------------------------
if config.AUTH_ENABLED:
    if not getattr(st.user, "is_logged_in", False):
        st.write("Please sign in with your Google account to continue.")
        if st.button("🔐 Log in with Google", type="primary"):
            try:
                st.login("google")
            except Exception as e:
                st.error(
                    "Google sign-in isn't configured yet. Copy "
                    ".streamlit/secrets.toml.example to .streamlit/secrets.toml "
                    f"and fill in your Google OAuth credentials. ({e})"
                )
        st.stop()

    user_email = (st.user.email or "").lower()
    is_admin = user_email in config.AUTH_ADMIN_EMAILS

    # First-come-first-served access, capped at AUTH_MAX_USERS - admins are
    # exempt and can free up slots from the Admin tab below.
    if not is_admin:
        user_status = db_handler.get_user_status(user_email)

        if user_status == "revoked":
            st.error("Your access to this app has been revoked by the administrator.")
            if st.button("OK, sign me out"):
                st.logout()
            st.stop()

        if user_status != "active":
            if db_handler.get_authorized_user_count() >= config.AUTH_MAX_USERS:
                st.error(
                    f"This app is limited to {config.AUTH_MAX_USERS} users and that limit "
                    "has already been reached. Contact the administrator for access."
                )
                if st.button("Log out"):
                    st.logout()
                st.stop()
            db_handler.register_user(user_email, st.user.name or user_email)
else:
    user_email = ""
    is_admin = False

st.session_state["_user_email"] = user_email

# The Custom Analysis tab (below) is gated on this rather than is_admin alone
# - with auth disabled there's no concept of "other users" yet, so the tool
# is available to whoever is running the app; once AUTH_ENABLED is turned on
# it automatically locks down to AUTH_ADMIN_EMAILS only.
can_use_admin_tools = is_admin or not config.AUTH_ENABLED

# "No scheduling infra" workaround - whoever loads the app first each
# trading day with no scan yet recorded triggers that day's scan right on
# screen (the same full-page progress view as clicking "Run Full Scan Now"
# below), not silently in the background - see scheduler.should_auto_scan.
if should_auto_scan():
    st.session_state["_pending_active_tab"] = st.session_state.get("active_tab")
    st.session_state["scan_in_progress"] = True
    st.session_state["_auto_triggered_scan"] = True
    st.rerun()

# ---------------------------------------------------------------------------
# Run a fresh scan on demand - rendered as its own minimal page (just a
# progress bar, no sidebar/tabs/other widgets) so nothing else on screen can
# trigger a competing rerun that would cancel the scan partway through (e.g.
# switching tabs used to abort an in-progress scan).
# ---------------------------------------------------------------------------
if st.session_state.get("scan_in_progress"):
    st.subheader("🔄 Scanning Nifty 100 + Midcap 150...")
    if st.session_state.pop("_auto_triggered_scan", False):
        st.caption(
            "No scan has run yet today, so this started automatically. "
            "Requesting AI commentary too — this takes a minute or two. "
            "The page will refresh automatically when done."
        )
    else:
        st.caption(
            "Running full scan and requesting AI commentary — this takes a minute or two. "
            "The page will refresh automatically when done."
        )
    progress_bar = st.progress(0.0, text="Starting scan...")
    _scan_start_time = time.time()

    def _progress_cb(i, total, ticker):
        progress_bar.progress(i / total, text=_progress_text("Scanning", i, total, ticker, _scan_start_time))

    try:
        shortlist, ai_commentary, scan_date = run_pipeline(progress_callback=_progress_cb)
        # The new scan's results would otherwise be hidden behind the 5-minute
        # cache on these DB reads (see db_handler) - clear it so this scan
        # shows up immediately below.
        db_handler.get_latest_scan.clear()
        db_handler.get_available_scan_dates.clear()
        db_handler.get_scan_by_date.clear()
        db_handler.get_scan_timestamps.clear()
        db_handler.get_score_history.clear()
        db_handler.get_sector_trends.clear()
        db_handler.get_sector_outlook.clear()
        st.session_state.pop("date_select", None)
        db_handler.log_event(
            st.session_state.get("_user_email", ""),
            "scan_run",
            {"scan_date": scan_date, "shortlist_size": len(shortlist)},
        )
        st.session_state["scan_message"] = (
            "success",
            f"Scan complete for {scan_date}: {len(shortlist)} qualifying setup(s) found.",
        )
    except Exception as e:
        st.session_state["scan_message"] = (
            "error",
            f"Scan failed — please try again. If the issue persists, check your internet connection or LLM API key. (Detail: {e})",
        )
    finally:
        st.session_state["scan_in_progress"] = False
    st.rerun()

# ---------------------------------------------------------------------------
# Run a custom AI analysis on demand (Custom Analysis tab, below) - same
# minimal-page pattern as the full scan above, so it can't be cancelled by
# clicking elsewhere on the page while it runs.
# ---------------------------------------------------------------------------
if st.session_state.get("custom_analysis_in_progress"):
    custom_tickers = st.session_state.get("custom_analysis_request", [])
    st.subheader(f"🤖 Analysing {len(custom_tickers)} stock(s)...")
    st.caption(
        "Fetching technicals and generating AI commentary — this takes a minute or so. "
        "The page will refresh automatically when done."
    )
    progress_bar = st.progress(0.0, text="Starting analysis...")
    _custom_start_time = time.time()

    def _custom_progress_cb(i, total, ticker):
        progress_bar.progress(i / total, text=_progress_text("Analyzing", i, total, ticker, _custom_start_time))

    try:
        custom_df, _ = generate_shortlist(tickers=custom_tickers, progress_callback=_custom_progress_cb)
        progress_bar.progress(1.0, text="Fetching news and generating AI commentary...")
        with st.spinner("Fetching news and generating AI commentary - this can take a minute..."):
            custom_commentary = get_ai_recommendations(custom_df)
        db_handler.save_custom_analysis(custom_tickers, custom_df, custom_commentary)
        db_handler.get_available_custom_analyses.clear()
        db_handler.get_custom_analysis_by_id.clear()
        db_handler.log_event(
            st.session_state.get("_user_email", ""),
            "custom_analysis_run",
            {"tickers": custom_tickers, "ticker_count": len(custom_tickers)},
        )
    except Exception as e:
        st.session_state["custom_analysis_error"] = (
            f"Analysis failed — please try again. If the issue persists, check your internet connection or LLM API key. (Detail: {e})"
        )
    finally:
        st.session_state["custom_analysis_in_progress"] = False
        st.session_state.pop("custom_analysis_request", None)
    st.rerun()

if "scan_message" in st.session_state:
    level, message = st.session_state.pop("scan_message")
    getattr(st, level)(message)

# Always-needed scan data — loaded upfront so the sidebar date selector
# and the tab content that follow can reference it without a cold miss.
# Tab-specific data (custom analyses, users, events) is loaded lazily
# inside each tab section guarded by active_tab (see below).
latest = db_handler.get_latest_scan()
available_dates = db_handler.get_available_scan_dates()
scan_timestamps = db_handler.get_scan_timestamps()

# ---------------------------------------------------------------------------
# Sidebar - controls
# ---------------------------------------------------------------------------
with st.sidebar:
    # Force readable text for everything in the sidebar - the default muted
    # caption color is low-contrast against the sidebar background in both
    # the light (beige) and dark themes.
    st.markdown(
        f"<style>[data-testid='stSidebar'] * {{ color: {COLOR_TEXT} !important; }}</style>",
        unsafe_allow_html=True,
    )

    st.header("Controls")

    if config.DARK_MODE_ENABLED:
        st.toggle(
            "🌙 Dark mode",
            value=dark_mode,
            key="dark_mode",
            on_change=lambda: st.session_state.update(dark_mode_pref=st.session_state["dark_mode"]),
        )

        if dark_mode:
            st.info(config.DARK_MODE_NOTICE, icon=None)


    if config.AUTH_ENABLED:
        st.caption(f"Signed in as **{st.user.name or user_email}**" + (" 👑 (admin)" if is_admin else ""))
        if st.button("Log out", key="sidebar_logout"):
            st.logout()

    if st.button("🔍 Run Full Scan Now", type="primary", use_container_width=True):
        st.session_state["_pending_active_tab"] = st.session_state.get("active_tab")
        st.session_state["scan_in_progress"] = True
        st.rerun()

    try:
        if is_market_open():
            st.success("NSE market is currently OPEN")
        else:
            st.info("NSE market is currently CLOSED — scan will use the latest available daily candle.")
    except Exception:
        st.warning("Could not determine market hours.")

    if available_dates:
        selected_date = st.selectbox(
            "Viewing scan from:",
            available_dates,
            index=0,
            key="date_select",
            format_func=lambda d: scan_timestamps.get(d, d),
        )
    else:
        selected_date = None

    with st.expander("⚙️ Strategy Parameters", expanded=False):
        st.caption(
            f"Universe: {len(config.SCAN_UNIVERSE)} tickers "
            f"(Nifty 100 + Nifty Midcap 150 + Gold/Silver)"
        )
        st.caption(f"Fibonacci lookback: {config.FIB_LOOKBACK_DAYS} trading days (~3-4 months)")
        st.caption(f"RSI thresholds: oversold < {config.RSI_OVERSOLD}, overbought > {config.RSI_OVERBOUGHT}")
        st.caption(f"MACD: {config.MACD_FAST}/{config.MACD_SLOW}/{config.MACD_SIGNAL}")
        st.caption(
            f"Volume surge: >= {config.VOLUME_SURGE_RATIO}x its "
            f"{config.VOLUME_AVG_WINDOW}-day average"
        )
        st.caption(
            f"Sector trend: {config.SECTOR_TREND_LOOKBACK_DAYS}-day sector avg return, "
            f">= {config.SECTOR_TREND_THRESHOLD * 100:.1f}% for a score bonus"
        )
        st.caption(
            f"Buy/Sell pressure: {config.BUY_SELL_PRESSURE_WINDOW}-day volume split "
            "by up-days vs down-days (proxy, not live order-book data)"
        )

    st.markdown(
        f"Built by <a href='{config.AUTHOR_LINKEDIN_URL}' "
        f"target='_blank' style='color:#1a73e8;'>{config.AUTHOR_NAME}</a>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Resolve selected scan (data loaded above, date picked in sidebar)
# ---------------------------------------------------------------------------
if latest is None:
    st.markdown("### Welcome to SwingEdge")
    st.info(
        "No scans have been run yet. Click **Run Full Scan Now** in the sidebar to "
        "scan all Nifty 100 and Midcap 150 stocks for RSI/MACD + Fibonacci setups. The first scan "
        "takes 2–3 minutes."
    )
    st.markdown(
        "**What you'll get after the scan:**\n"
        "- 📋 **Shortlist** — stocks meeting the scoring threshold, ranked by signal strength; "
        "click any stock to see its AI write-up, fundamentals, and Fibonacci/RSI/MACD chart\n"
        "- 🎯 **Custom Analysis** — on-demand AI write-up for any stocks you pick"
    )
    st.stop()

NSE_BANDS_URL = "https://nsearchives.nseindia.com/content/equities/sec_list.csv"


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def _load_results_dates(tickers):
    """
    {ticker: {"next": date|None, "next_src": "BSE"|"Yahoo"|None, "last": date|None}} - cached 3 h.
    Since 18 Dec 2026 the dates come from the company's own results board-meeting notices on BSE
    (exact); Yahoo's calendar (an estimate, missing for some companies) only fills gaps.
    """
    from concurrent.futures import ThreadPoolExecutor
    import yfinance as yf
    import news

    today = pd.Timestamp.now(tz=config.MARKET_TIMEZONE).date()
    upcoming = news.bse_upcoming_results()

    def one(t):
        bse = set(news.bse_results_meetings(t))
        if t in upcoming:
            bse.add(upcoming[t])
        nxt = min((d for d in bse if d >= today), default=None)
        last = max((d for d in bse if d < today), default=None)
        src = "BSE" if nxt else None
        if nxt is None or last is None:
            try:
                dates = (yf.Ticker(t).calendar or {}).get("Earnings Date") or []
                yd = pd.Timestamp(min(dates)).date() if dates else None
            except Exception:
                yd = None
            if yd is not None and yd >= today and nxt is None:
                nxt, src = yd, "Yahoo"
            elif yd is not None and yd < today and last is None:
                last = yd
        return t, {"next": nxt, "next_src": src, "last": last}

    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(ex.map(one, tickers))


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _load_nse_bands():
    """{SYMBOL: (band, remarks)} from NSE's public price-band list - cached 12h; {} if unreachable."""
    import requests
    try:
        r = requests.get(NSE_BANDS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        df = df[df["Series"].astype(str).str.strip().isin(["EQ", "BE"])]
        return {str(row["Symbol"]).strip(): (str(row["Band"]).strip(), str(row["Remarks"]).strip())
                for _, row in df.iterrows()}
    except Exception as e:
        print(f"[app] NSE price-band list unavailable: {e}")
        return {}



@st.cache_resource(show_spinner=False, ttl=config.PRICE_DATA_CACHE_TTL)
def _warm_page_data(scan_key, tickers, top_ticker):
    """
    Speed (17 Dec 2026): starts the page's slow look-ups - index prices, results dates, NSE
    price bands, the top stock's prices and company basics - on background threads at the
    same time, as soon as the scan is loaded. The page then asks for each one as before and
    gets the result that is already there (or waits for the one in flight; Streamlit runs a
    cached look-up once even when two callers ask together). Before this they ran one after
    another, ~10 s on a cold start. Once per scan per server process; results are unchanged.
    """
    import threading
    from streamlit.runtime.scriptrunner import add_script_run_ctx

    jobs = [lambda: get_index_return(),
            lambda: _load_results_dates(tickers),
            _load_nse_bands]
    if top_ticker:
        jobs += [lambda: fetch_data(top_ticker)]
        if top_ticker not in config.GOLD_SILVER_TICKERS:
            import news
            jobs += [lambda: fundamentals.get_company_basics(top_ticker),
                     lambda: news.headlines(top_ticker), lambda: news.filings(top_ticker)]

    def run(job):
        try:
            job()
        except Exception as e:
            print(f"[app] warm-up look-up failed (the page will try again itself): {e}")

    for job in jobs:
        th = threading.Thread(target=run, args=(job,), daemon=True)
        add_script_run_ctx(th)
        th.start()
    return True


latest_scan_date, ai_commentary, signals_df = latest
scan_date = latest_scan_date

if not signals_df.empty:
    _warm_page_data(str(latest_scan_date), tuple(sorted(signals_df["ticker"])),
                    signals_df.sort_values("score", ascending=False, kind="stable")["ticker"].iloc[0])

if selected_date and selected_date != scan_date:
    result = db_handler.get_scan_by_date(selected_date)
    if result is not None:
        scan_date, ai_commentary, signals_df = result

# ---------------------------------------------------------------------------
# Persistent context bar - market-wide orientation, rendered above the tabs
# below so it stays visible regardless of which tab is active. Always
# reflects the LATEST scan/live data (latest_scan_date), not whatever
# historical scan_date the sidebar selector above picked for the tab
# content - this bar is "where are we right now", the tabs are "what did
# this specific scan find".
# ---------------------------------------------------------------------------
_context_sector_trends = db_handler.get_sector_trends(latest_scan_date)
if not _context_sector_trends.empty:
    _index_return = get_index_return()
    _pct_sectors_positive = (_context_sector_trends["trend_week_pct"] > 0).mean()
    _regime_label, _regime_emoji = compute_market_regime(_index_return, _pct_sectors_positive)
    _top_sector_row = _context_sector_trends.loc[_context_sector_trends["trend_week_pct"].idxmax()]
    _bottom_sector_row = _context_sector_trends.loc[_context_sector_trends["trend_week_pct"].idxmin()]
    _last_sync = scan_timestamps.get(latest_scan_date, latest_scan_date)

    # NOTE: this was previously `position: sticky` so it stayed visible
    # while scrolling, but that fought Streamlit's rerun-on-every-interaction
    # model - every click (row select, checkbox, filter) redraws the whole
    # page, and re-applying sticky positioning on each redraw is what caused
    # the flickering/jank reported when switching stocks or toggling
    # columns. Reverted to a normal (non-sticky) bar - smooth beats
    # always-visible here.
    with st.container(border=True):
        cb1, cb2, cb3, cb4 = st.columns([1.2, 1.4, 1.4, 1.3])
        with cb1:
            st.caption("Market Regime")
            st.markdown(
                f"**{_regime_emoji} {_regime_label}**",
                help=(
                    f"Needs BOTH {config.MARKET_REGIME_INDEX_TICKER}'s own "
                    f"{config.SECTOR_TREND_WEEK_DAYS}-session return past "
                    f"±{config.MARKET_REGIME_INDEX_THRESHOLD * 100:.1f}% AND a majority of "
                    "sectors agreeing in that direction to call Risk-On/Risk-Off - "
                    "anything else (including no index data) reads as Mixed."
                ),
            )
        with cb2:
            st.caption(f"Top Sector ({config.SECTOR_TREND_WEEK_DAYS}D)")
            st.markdown(f"**{_top_sector_row['sector']}**  :green[{_top_sector_row['trend_week_pct'] * 100:+.2f}%]")
        with cb3:
            st.caption(f"Bottom Sector ({config.SECTOR_TREND_WEEK_DAYS}D)")
            st.markdown(f"**{_bottom_sector_row['sector']}**  :red[{_bottom_sector_row['trend_week_pct'] * 100:+.2f}%]")
        with cb4:
            st.caption("Last Sync")
            st.markdown(f"**{_last_sync}**")

# ---------------------------------------------------------------------------
# Main views - split into tabs so the page isn't one long scroll. This also
# reads much better on mobile, where each tab's content fits the viewport on
# its own instead of stacking every section vertically.
# ---------------------------------------------------------------------------
selected_rows = []

TAB_SHORTLIST = "📋 Shortlist"
TAB_TRADES = "💼 My Trades"
TAB_MF = "💰 Mutual Funds"
TAB_CUSTOM = "🎯 Custom Analysis"
TAB_ML = "🤖 ML Predictions"
TAB_PORTFOLIO = "🧭 Portfolio Analyzer"
TAB_ANALYTICS = "📊 Analytics"
TAB_ADMIN = "👑 Admin"
_TAB_CONTAINER_KEYS = {
    TAB_SHORTLIST: "shortlist", TAB_TRADES: "trades", TAB_MF: "mf",
    TAB_CUSTOM: "custom", TAB_ML: "ml", TAB_PORTFOLIO: "portfolio", TAB_ANALYTICS: "analytics", TAB_ADMIN: "admin",
}

# Analytics tab temporarily disabled - flip this back to True to restore it.
ANALYTICS_TAB_ENABLED = False

# ML Predictions is experimental research (see ml/) - offline backtest
# diagnostics only, not wired into live trading decisions. Temporarily
# flipped on to inspect v7 diagnostics locally - flip back to False before
# any deployed/production build until the model is actually validated.
ML_PREDICTIONS_TAB_ENABLED = True

tab_names = [TAB_SHORTLIST, TAB_TRADES, TAB_MF]
if can_use_admin_tools:
    tab_names.append(TAB_CUSTOM)
    if ML_PREDICTIONS_TAB_ENABLED:
        tab_names.append(TAB_ML)
tab_names.append(TAB_PORTFOLIO)
if ANALYTICS_TAB_ENABLED:
    tab_names.append(TAB_ANALYTICS)
if is_admin:
    tab_names.append(TAB_ADMIN)

# st.tabs() doesn't persist the active tab across reruns triggered by a
# widget in a DIFFERENT tab (e.g. the Chart Analysis ticker selector) - it
# snaps back to the first tab. st.segmented_control is a normal
# session_state-backed widget, so it keeps whichever "tab" the user is on;
# each section below is rendered into its own container, and all but the
# active one are hidden via CSS.
# Restore the tab that was active before a "Run Full Scan Now" /
# "Get AI Analysis" cycle, if one just finished (see those button handlers).
if "_pending_active_tab" in st.session_state:
    _restored_tab = st.session_state.pop("_pending_active_tab")
    if _restored_tab in tab_names:
        st.session_state["active_tab"] = _restored_tab

if st.session_state.get("active_tab") not in tab_names:
    st.session_state["active_tab"] = tab_names[0]
active_tab = st.segmented_control(
    "View", tab_names, required=True, key="active_tab", label_visibility="collapsed",
)

_prev_tab = st.session_state.get("_last_logged_tab")
if active_tab != _prev_tab:
    st.session_state["_last_logged_tab"] = active_tab
    db_handler.log_event(user_email, "tab_switch", {"tab": active_tab})

# One combined <style> block (rather than one st.markdown call per hidden
# tab) - fewer elements for Streamlit to ship to the frontend on every rerun.
# Also fades the active tab's container in on each switch - a CSS animation
# replays whenever an element goes from display:none to visible, so this
# gives a smooth transition without changing the hide/show mechanism itself.
_hidden_selectors = ", ".join(
    f"div[class*='st-key-tab_{_TAB_CONTAINER_KEYS[name]}']"
    for name in tab_names if name != active_tab
)
_hide_rule = f"{_hidden_selectors} {{ display: none; }}" if _hidden_selectors else ""
st.markdown(
    f"""
    <style>
    {_hide_rule}
    @keyframes tabFadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
    div[class*="st-key-tab_"] {{ animation: tabFadeIn 0.2s ease-in-out; }}
    </style>
    """,
    unsafe_allow_html=True,
)

tab_shortlist = st.container(key="tab_shortlist")
tab_trades = st.container(key="tab_trades")
tab_mf = st.container(key="tab_mf")
tab_portfolio = st.container(key="tab_portfolio")
tab_custom = st.container(key="tab_custom") if can_use_admin_tools else None
tab_ml = st.container(key="tab_ml") if (can_use_admin_tools and ML_PREDICTIONS_TAB_ENABLED) else None
tab_analytics = st.container(key="tab_analytics") if ANALYTICS_TAB_ENABLED else None
tab_admin = st.container(key="tab_admin") if is_admin else None

# ---------------------------------------------------------------------------
# Shortlist table styling - color cues so strong/weak signals are visible at
# a glance instead of requiring a column-by-column read.
# ---------------------------------------------------------------------------
def _style_rsi(val):
    """Green = oversold (potential bullish reversal), red = overbought (bearish)."""
    if val <= config.RSI_OVERSOLD:
        return "background-color: #d4edda; color: #155724; font-weight: 600"
    if val >= config.RSI_OVERBOUGHT:
        return "background-color: #f8d7da; color: #721c24; font-weight: 600"
    return ""


def _style_macd_diff(val):
    """Color the MACD-Signal diff by sign: green = bullish, red = bearish.
    Format is "<glyph> <value> (<dir>)" - the numeric value is the 2nd token."""
    try:
        diff = float(val.split(" ")[1])
    except (ValueError, IndexError):
        return ""
    if diff > 0:
        return "color: #2e8b57; font-weight: 600"
    if diff < 0:
        return "color: #c0392b; font-weight: 600"
    return ""


def _style_pct_sign(val):
    """Background-color a signed percentage cell: green if positive, red if negative."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if v > 0:
        return "background-color: #d4edda; color: #155724; font-weight: 600"
    if v < 0:
        return "background-color: #f8d7da; color: #721c24; font-weight: 600"
    return ""


def _pct_sign_glyph(v):
    """Formats a signed percentage with a ▲/▼ prefix redundant with
    _style_pct_sign's color - readable without relying on color alone."""
    glyph = "▲" if v > 0 else "▼" if v < 0 else "–"
    return f"{glyph} {v:+.2f}%"


# Short tag label + colored square per score component - same 5 components
# and colors as the Score Breakdown chart above, so a stock's "Signals"
# column reads consistently with that chart at a glance instead of the full
# reasons sentences (still shown in full in the per-stock detail panel).
_SIGNAL_TAGS = [
    ("fib", "🔷 Fib"),
    ("rsi", "🟠 RSI"),
    ("macd", "🟢 MACD"),
    ("swing", "🟣 Swing"),
    ("sector", "🔴 Sector"),
]


def _signal_tags(score_breakdown):
    """Compact tag string for whichever score components contributed
    (> 0 points) for this stock, e.g. "🔷 Fib  🟢 MACD  🟣 Swing"."""
    if not score_breakdown:
        return "—"
    tags = [label for key, label in _SIGNAL_TAGS if score_breakdown.get(key, 0) > 0]
    return "  ".join(tags) if tags else "—"


def _split_ai_commentary(text, tickers):
    """Split the full AI commentary blob into {ticker: section_text} by ### TICKER headings."""
    if not text:
        return {}
    sections = {}
    matches = list(re.finditer(r"^###\s+(.+?)$", text, re.MULTILINE))
    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        for ticker in tickers:
            base = ticker.replace(".NS", "").replace(".BO", "")
            if base in heading or ticker in heading:
                sections[ticker] = section_text
                break
    return sections


def _render_company_basics(basics, include_cashflow=True):
    """Render key ratios, quarterly P&L, (optionally) cash flow, and shareholding from a fundamentals dict."""
    info = basics["info"]
    shareholding = basics.get("shareholding")

    def _v(key, fmt="{:.2f}"):
        val = info.get(key)
        if val is None:
            return "—"
        try:
            return fmt.format(float(val))
        except Exception:
            return "—"

    def _pct(key):
        val = info.get(key)
        if val is None:
            return "—"
        try:
            return f"{float(val) * 100:.1f}%"
        except Exception:
            return "—"

    def _mcap(key):
        val = info.get(key)
        if val is None:
            return "—"
        try:
            cr = float(val) / 1e7
            if cr >= 1e5:
                return f"₹{cr / 1e5:.1f}L Cr"
            if cr >= 1e3:
                return f"₹{cr / 1e3:.0f}K Cr"
            return f"₹{cr:.0f} Cr"
        except Exception:
            return "—"

    def _fmt_qtr_col(col):
        try:
            return col.strftime("%b '%y")
        except Exception:
            return str(col)[:10]

    def _fmt_fy_col(col):
        # Indian FY ends March 31: 2026-03-31 → FY26
        try:
            return f"FY{str(col.year)[2:]}"
        except Exception:
            return str(col)[:10]

    def _extract_cr(df, row_labels, col_fmt_fn, n_cols=4):
        available = [r for r in row_labels if r in df.index]
        if not available:
            return None
        out = df.loc[available].iloc[:, :n_cols].copy()
        out.columns = [col_fmt_fn(c) for c in out.columns]
        out = out.apply(pd.to_numeric, errors="coerce") / 1e7
        return out.round(0)

    def _de():
        val = info.get("debt_to_equity_x")
        if val is None:
            return "—"
        return f"{float(val):.2f}×"

    # --- What the company does ---
    if basics.get("description"):
        st.markdown(f"**About:** {basics['description']}")

    # --- Key ratios (wrapping tiles - never cut off in a narrow column) ---
    _stat_tiles([
        ("Market Cap", _mcap("marketCap"), None),
        ("P/E (TTM)", _v("trailingPE"), None),
        ("P/B", _v("priceToBook"), None),
        ("EPS (TTM)", _v("trailingEps"), None),
        ("ROE", _pct("returnOnEquity"), None),
        ("Debt / Equity", _de(), "borrowings only (bank)" if info.get("is_bank") else None),
        ("Profit Margin", _pct("profitMargins"), None),
        # yfinance gives dividendYield already in percent (0.07 = 0.07%), unlike the other ratios.
        ("Dividend Yield", _v("dividendYield", "{:.2f}%"), None),
    ])

    # --- Quarterly P&L (last 4 quarters) ---
    q_pl = basics["quarterly_pl"]
    pl_display = _extract_cr(q_pl, fundamentals._PL_ROWS, _fmt_qtr_col)
    if pl_display is not None:
        st.markdown("**Quarterly P&L — last 4 quarters** *(₹ Cr)*")
        st.dataframe(pl_display, use_container_width=True)
    else:
        st.caption("Quarterly P&L not available.")

    # --- Cash Flow: screener.in primary, yfinance fallback ---
    screener_cf = basics.get("screener_cashflow")
    if not include_cashflow:
        pass
    elif screener_cf is not None and not screener_cf.empty:
        st.markdown("**Annual Cash Flow — last 4 FYs** *(₹ Cr, source: screener.in)*")
        # screener.in values are already in ₹ Cr as strings; display as-is
        st.dataframe(screener_cf, use_container_width=True)
    else:
        annual_cf = basics["annual_cashflow"]
        cf_display = _extract_cr(annual_cf, fundamentals._CF_ROWS, _fmt_fy_col)
        if cf_display is not None:
            st.markdown("**Annual Cash Flow — last 4 FYs** *(₹ Cr)*")
            st.dataframe(cf_display, use_container_width=True)
        else:
            st.caption("Cash flow data not available.")

    # --- Shareholding Pattern (last 4 quarters from screener.in) ---
    if shareholding is not None and not shareholding.empty:
        st.markdown("**Shareholding Pattern — last 4 quarters** *(% of shares)*")
        st.dataframe(shareholding, use_container_width=True)
    else:
        st.caption("Shareholding data not available.")


@st.cache_data(ttl=config.PRICE_DATA_CACHE_TTL, show_spinner=False)
def _load_forward_validation_report(model_path):
    """Cached wrapper around ml.forward_validation.build_report - same reasoning as _score_shortlist_ml below (ml/ stays Streamlit-free)."""
    from ml.forward_validation import build_report
    try:
        df = db_handler.get_all_ml_predictions(model_path=model_path)
        return build_report(df)
    except Exception as e:
        print(f"[app] forward validation report failed: {e}")
        return None


@st.cache_data(ttl=config.PRICE_DATA_CACHE_TTL, show_spinner=False)
def _load_model_comparison():
    """Cached wrapper around ml.forward_validation.compare_models - every model's live paper-trading summary side by side, not scoped to whichever model is selected in the dropdown."""
    from ml.forward_validation import compare_models
    try:
        return compare_models(db_handler.get_all_ml_predictions())
    except Exception as e:
        print(f"[app] model comparison failed: {e}")
        return {}


@st.cache_data(ttl=config.PRICE_DATA_CACHE_TTL, show_spinner="Scoring ML confidence...")
def _score_shortlist_ml(tickers, model_path):
    """Cached wrapper around ml.infer.score_tickers - ml/ itself stays free of
    any Streamlit dependency (it's also run standalone via CLI), so caching
    lives here at the app-facing layer, same as ta_engine.get_chart_data
    wraps fetch_data."""
    from ml.infer import score_tickers
    try:
        return score_tickers(tickers, model_path)
    except Exception as e:
        print(f"[app] ML live scoring failed: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner="Checking how the shadow picks have done...")
def _load_shadow_report():
    """Outcome comparison of the shadow-tracked top-15 lists (ml/shadow_picks.py). Cached 1h - it downloads prices."""
    from ml.shadow_picks import evaluate
    try:
        return evaluate()
    except Exception as e:
        print(f"[app] shadow report failed: {e}")
        return pd.DataFrame(), pd.DataFrame()


def _render_ml_verdict_card(detail):
    """Top-of-tab scoreboard: does 70/30 or 50/50 beat Live on BOTH money and fewer deep losers?"""
    from ml.shadow_picks import (VERDICT_GOAL_TRADES, VERDICT_MIN_TRADES, VERDICT_NAMES,
                                 verdict_numbers, verdict_text)
    nums = verdict_numbers(detail)
    resolved, verdict = verdict_text(nums)
    with st.container(border=True):
        st.markdown("#### 🏁 Verdict: live score vs the tracked alternatives")
        st.markdown(f"**Completed Trades: {resolved} / {VERDICT_GOAL_TRADES}** "
                    "(full 63-trading-day window passed; one scan a week; counted per list)")
        st.progress(min(resolved / VERDICT_GOAL_TRADES, 1.0))
        cols = st.columns(len(VERDICT_NAMES))
        for col, (v, label) in zip(cols, VERDICT_NAMES.items()):
            x = nums[v]
            with col:
                st.markdown(f"**{label}**")
                st.metric("Net profit per 100 trades (₹10k each)",
                          f"₹{x['rs_per_100']:,.0f}" if x["rs_per_100"] is not None else "—")
                st.metric("Deep Losers (>15% down)",
                          f"{x['deep']}" + (f"  ({x['deep_per_100']:.1f} per 100)" if x["n"] else ""))
                st.caption(f"{x['n']} finished trades")
        st.caption("The two 'New' dip rankings started being tracked in December 2026, so they fill in "
                   "about 3 months after the others; they're only judged once they have "
                   f"{VERDICT_MIN_TRADES}+ finished trades of their own.")
        if resolved < VERDICT_MIN_TRADES:
            st.info(verdict)
        elif verdict.startswith("✅"):
            st.success(verdict)
        else:
            st.warning(verdict)


@st.cache_data(ttl=300, show_spinner=False)
def _load_combined_picks(scan_date, token=""):
    """
    Shadow-tracked lists (ml/shadow_picks.py) for this scan date - cached 5
    min. `token` changes when the background ML run finishes (see
    _ml_state), so a freshly-finished run is never hidden behind a cached
    empty result.
    """
    return db_handler.get_shadow_picks_near(scan_date)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_shadow_ranks(shadow_scan_date):
    """Full 70/30 ranking for one shadow date - written once, never changes, so cached 1h."""
    return db_handler.get_shadow_ranks(shadow_scan_date)


ML_STALL_MINUTES = 20      # a "running" ML job older than this is treated as failed
ML_FRESH_SCAN_MINUTES = 10  # no ML record yet but the scan is this recent -> still computing


def _ml_state(scan_date, scan_ts):
    """
    Where the background ML-2 / 70-30 run stands for this scan (read fresh
    every call - one tiny row). Returns dict with:
      status   'ready' | 'computing' | 'failed' | 'none'
      picks    shadow_picks rows for this scan (all variants)
      ranks    full 70/30 ranking (empty for runs logged before it existed)
      token    cache key that changes when the run's state changes
    """
    now = pd.Timestamp.now()
    run = db_handler.get_shadow_run(scan_date)
    status, token = "none", ""
    if run is not None:
        token = f"{run['status']}|{run['updated_at']}"
        if run["status"] == "done":
            status = "ready"
        elif run["status"] == "failed":
            status = "failed"
        else:
            age_min = (now - pd.Timestamp(run["updated_at"])).total_seconds() / 60
            status = "computing" if age_min < ML_STALL_MINUTES else "failed"
    picks = _load_combined_picks(str(scan_date), token)
    if status == "none":
        if not picks.empty:
            status = "ready"  # logged before run tracking existed
        elif scan_ts:
            try:
                age_min = (now - pd.Timestamp(scan_ts)).total_seconds() / 60
                if age_min < ML_FRESH_SCAN_MINUTES:
                    status = "computing"
            except (ValueError, TypeError):
                pass
    if status == "ready" and picks.empty:
        status = "none"
    ranks = (_load_shadow_ranks(str(picks["scan_date"].iloc[0]))
             if status == "ready" else pd.DataFrame(columns=db_handler.SHADOW_RANKS_COLUMNS))
    return {"status": status, "picks": picks, "ranks": ranks, "token": token,
            "message": (run or {}).get("message") or ""}


def _ml_info_for(ticker, ml):
    """
    One stock's 70/30 position: dict(label, rank, combined, ml_rank, in_top)
    - label is what the Shortlist's 'ML 70/30' column shows.
    """
    blank = {"rank": None, "combined": None, "ml_rank": None, "in_top": False}
    if ml["status"] == "computing":
        return {**blank, "label": "⏳"}
    if ml["status"] != "ready":
        return {**blank, "label": "—"}
    if ticker in config.GOLD_SILVER_TICKERS:
        return {**blank, "label": "—"}
    top_n = config.SHORTLIST_MAX_SIZE
    ranks = ml["ranks"]
    if not ranks.empty:
        hit = ranks[ranks["ticker"] == ticker]
        if hit.empty:
            # ML-2 only ranks stocks at least 5% below their 90-day high.
            return {**blank, "label": "— no dip"}
        r = hit.iloc[0]
        rank = int(r["blend70_rank"])
        return {"label": f"✅ #{rank}" if rank <= top_n else f"#{rank}", "rank": rank,
                "combined": float(r["blend70_score"]), "ml_rank": float(r["ml_rank"]), "in_top": rank <= top_n}
    combo = ml["picks"][ml["picks"]["variant"] == "blend_70"]
    hit = combo[combo["ticker"] == ticker]
    if hit.empty:
        return {**blank, "label": f"#>{top_n}"}  # older scan: only the top 15 was recorded
    r = hit.iloc[0]
    return {"label": f"✅ #{int(r['rank'])}", "rank": int(r["rank"]), "combined": float(r["score"]),
            "ml_rank": (float(r["score"]) - 0.7 * float(r["live_score"])) / 0.3, "in_top": True}


def _render_health_bar(scan_date, scan_ts, ml):
    """One-line status: last scan time, tickers loaded, ML-2 state. Warning style only when something is off."""
    meta = db_handler.get_scan_meta(scan_date)
    total = meta.get("universe_size") or len(config.SCAN_UNIVERSE)
    loaded = meta.get("loaded_count")
    ml_txt = {"ready": "✅ Ready", "computing": "⏳ Computing", "failed": "❌ Failed",
              "none": "— not recorded"}[ml["status"]]
    line = (f"Last scan: {scan_ts or scan_date}  |  Loaded: "
            f"{loaded if loaded is not None else '—'}/{total} stocks  |  ML-2: {ml_txt}")
    low_load = loaded is not None and loaded < total - 5
    di = meta.get("data_issues") or {}
    n_stale, n_jump = len(di.get("stale") or {}), len(di.get("jumps") or {})
    if di:
        line += f"  |  Prices up to {di.get('latest') or '—'}"
        line += (f": {n_stale} old" if n_stale else ": all current") + (f", {n_jump} odd jump" + ("s" if n_jump > 1 else "") if n_jump else "")
    many_stale = n_stale > 5
    if low_load or ml["status"] == "failed" or many_stale:
        why = []
        if low_load:
            why.append(f"{total - loaded} stocks didn't load - the shortlist may be missing some")
        if many_stale:
            why.append(f"{n_stale} stocks have an older price than the rest (e.g. "
                       f"{', '.join(t.replace('.NS', '') for t in list(di['stale'])[:5])}) - Yahoo may be behind")
        if ml["status"] == "failed":
            why.append("ML-2 didn't finish for this scan" + (f" ({ml['message']})" if ml["message"] else ""))
        st.warning(f"⚠️ {line}  \n" + "; ".join(why) + ".")
    else:
        st.caption(f"🩺 {line}")
    if n_stale or n_jump or di.get("failed"):
        with st.expander("🔎 Data check details", expanded=False):
            if n_stale:
                st.markdown("**Older price than the rest:** " + ", ".join(
                    f"{t.replace('.NS', '')} ({d})" for t, d in di["stale"].items()))
            if n_jump:
                st.markdown("**Moved more than 20% on the last day (check the price):** " + ", ".join(
                    f"{t.replace('.NS', '')} ({m * 100:+.0f}%)" for t, m in di["jumps"].items()))
            if di.get("failed"):
                st.markdown("**Didn't load:** " + ", ".join(t.replace(".NS", "") for t in di["failed"]))
            st.caption("Checked after every scan; information only. These stocks are still scored normally.")


_TRACKED_LISTS = {
    "Live 70% + ML 30%": ("blend_70",
        "Your normal top 15 (above) uses only the live score. This test list "
        "ranks by **70% your live score + 30% the ML model's ranking** (ML only ranks stocks at least 5% below "
        "their 90-day high). In past-data tests (Jul 2024 – Sep 2026) it made about ₹3,700 per 100 trades of "
        "₹10,000, against about ₹1,100 for the live score, mostly by losing less in weak markets. **It isn't "
        "proven yet:** it beat the live score in only about half the weeks, so it's being tracked on new data."),
    "New: weighted": ("dip_weighted",
        "A **new dip ranking** (Dec 2026) that adds up 29 inputs with weights learned from 10 years of "
        "point-in-time data (2016–2026). Among stocks at least 5% below their 90-day high it prefers "
        "**pullbacks in stocks still in an uptrend**: above their 200-day average, not far below their "
        "52-week high, in a strong sector. Tested year by year on years it never learned from (2018 – Sep "
        "2026): about ₹18,400 per 100 trades of ₹10,000, against ₹10,800 for the live score. **Not proven:** "
        "it lost slightly in 2025–26, so it failed the pass bar and is only being tracked."),
    "New: trees + surprise": ("dip_trees_eps",
        "A **new dip ranking** (Dec 2026) using a small tree model (like ML-2) on the same 29 inputs, plus "
        "**how the last quarterly results compared with forecasts** (earnings surprise, EPS growth) and 3 "
        "market-wide inputs, trained on 10 years of point-in-time data. Dips after results that **beat** "
        "forecasts recovered better than dips after a **miss**. Tested year by year on unseen years (2018 – "
        "Sep 2026): about ₹18,500 per 100 trades of ₹10,000, against ₹10,800 for the live score - the only "
        "version so far to clear the strict luck check. **Not proven:** it lost in 2018, so it failed the "
        "pass bar and is only being tracked."),
}


def _render_combined_picks(scan_date, signals_df, ml=None):
    """
    Read-only view of the Live 70% + ML-2 30% top 15 next to the Shortlist.
    These picks are NOT used anywhere else - they're being tracked to see if
    combining the live score with ML holds up on new data.
    """
    picks = ml["picks"] if ml is not None else _load_combined_picks(str(scan_date))
    _which = st.segmented_control(
        "Tracked list", list(_TRACKED_LISTS), default="Live 70% + ML 30%", key="tracked_list_choice",
        help="Alternative rankings recorded after every full scan and compared on new data. "
             "None of them changes your Shortlist.") or "Live 70% + ML 30%"
    variant, about = _TRACKED_LISTS[_which]
    combo = picks[picks["variant"] == variant].sort_values("rank") if not picks.empty else picks
    st.caption(about)
    if combo.empty:
        if ml is not None and ml["status"] == "computing":
            st.info("⏳ Working these out in the background - this fills in by itself in a minute or two.")
        elif variant != "blend_70" and not picks.empty:
            st.info("Not recorded for this scan: the new dip rankings are recorded from the next full scan on.")
        else:
            st.info(
                "No picks recorded for this scan. They're worked out in the "
                "background after each full scan of all stocks."
            )
        return
    shortlist_set = set(signals_df["ticker"]) if not signals_df.empty else set()
    combo = combo.copy()
    if variant == "blend_70":
        combo["ml_rank"] = (combo["score"] - 0.7 * combo["live_score"]) / 0.3
        view = pd.DataFrame({
            "#": combo["rank"].astype(int),
            "Stock": combo["ticker"].str.replace(".NS", "", regex=False),
            "70/30 value": combo["score"].round(1),
            "Live score": combo["live_score"].round(1),
            "ML rank (0-100)": combo["ml_rank"].round(0).astype(int),
        })
    else:
        view = pd.DataFrame({
            "#": combo["rank"].astype(int),
            "Stock": combo["ticker"].str.replace(".NS", "", regex=False),
            "Price": combo["close"].map(lambda v: f"₹{v:,.2f}"),
            "+8.5% Target": combo["close"].map(lambda v: f"₹{v * GTT_TARGET_MULT:,.2f}"),
            "Live score": combo["live_score"].round(1),
        })
    view["On your Shortlist?"] = ["✅ Yes" if t in shortlist_set else "🆕 Only here" for t in combo["ticker"]]
    both = int(combo["ticker"].isin(shortlist_set).sum())
    shortlist_stocks = [t for t in shortlist_set if t not in config.GOLD_SILVER_TICKERS]
    dropped = sorted(t.replace(".NS", "") for t in shortlist_stocks if t not in set(combo["ticker"]))
    st.markdown(
        f"**{both} of {len(combo)}** of these picks are also on your Shortlist."
        + (f" On your Shortlist but **not** here: {', '.join(dropped)}." if dropped else "")
    )
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.caption(f"Recorded for price data up to {combo['scan_date'].iloc[0]}. Gold/Silver aren't part of this list.")


def _render_chart_analysis(sel_row, tp_price=None, sl_price=None):
    """Render the Fibonacci/RSI/MACD chart + breakdown for one shortlisted stock.

    tp_price/sl_price are optional - when given (see the ML tab's Live ML
    View), two extra solid horizontal lines are drawn alongside the
    Fibonacci levels. Every other caller leaves these None and renders
    exactly as before.
    """
    chart_ticker = sel_row["ticker"]

    _prev_chart = st.session_state.get("_last_logged_chart")
    if chart_ticker != _prev_chart:
        st.session_state["_last_logged_chart"] = chart_ticker
        db_handler.log_event(user_email, "chart_viewed", {"ticker": chart_ticker, "scan_date": scan_date})

    chart_df, levels, peak, trough = get_chart_data(chart_ticker)
    if chart_df is None:
        st.error(f"Could not load price data for {chart_ticker}.")
    else:
        # The actual swing high/low bars the Fib levels were derived from.
        fib_window = chart_df.tail(config.FIB_LOOKBACK_DAYS)
        peak_date = fib_window["High"].idxmax()
        trough_date = fib_window["Low"].idxmin()

        current_price = float(chart_df["Close"].iloc[-1])
        current_ratio = (peak - current_price) / (peak - trough) if peak != trough else float("nan")
        level_name, level_price, distance_pct = nearest_fib_level(current_price, levels)
        _, avg_volume_20, volume_ratio = calculate_volume_metrics(chart_df)

        # Limit the plotted chart to the most recent CHART_DISPLAY_MONTHS -
        # indicators above (RSI/MACD/Fib levels/swing high-low) are still
        # computed from the full history / FIB_LOOKBACK_DAYS window and
        # apply across this shorter view.
        display_cutoff = chart_df.index.max() - pd.DateOffset(months=config.CHART_DISPLAY_MONTHS)
        chart_display_df = chart_df[chart_df.index >= display_cutoff]

        # --- Price + volume + MACD chart ---------------------------------------
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.5, 0.15, 0.35], vertical_spacing=0.03,
            specs=[[{}], [{"secondary_y": True}], [{}]],
        )

        fig.add_trace(go.Candlestick(
            x=chart_display_df.index,
            open=chart_display_df["Open"], high=chart_display_df["High"],
            low=chart_display_df["Low"], close=chart_display_df["Close"],
            name=chart_ticker,
        ), row=1, col=1)

        # Shade the bands between consecutive Fibonacci levels so the
        # retracement grid reads as zones, not just lines. Opacity bumped
        # up to 0.18 (from an original 0.10) for better visibility against
        # the light beige chart background.
        zone_colors = [
            "rgba(128,128,128,0.18)", "rgba(224,123,57,0.18)",
            "rgba(184,134,11,0.18)", "rgba(46,139,87,0.18)",
            "rgba(31,119,180,0.18)", "rgba(128,128,128,0.18)",
        ]
        sorted_levels = sorted(levels.items(), key=lambda kv: kv[1])
        for i in range(len(sorted_levels) - 1):
            (_, y0), (_, y1) = sorted_levels[i], sorted_levels[i + 1]
            fig.add_hrect(
                y0=y0, y1=y1, fillcolor=zone_colors[i % len(zone_colors)],
                line_width=0, row=1, col=1,
            )

        # Darkgoldenrod (#b8860b) replaces the original gold (#d4af37) for
        # the 38.2% level - the original was low-contrast on a light
        # background.
        level_colors = {
            "0.0%": "grey", "23.6%": "#e07b39", "38.2%": "#b8860b",
            "50.0%": "#2e8b57", "61.8%": "#1f77b4", "100.0%": "grey",
        }
        for name, price in levels.items():
            color = level_colors.get(name, "grey")
            fig.add_hline(
                y=price,
                line_dash="dash",
                line_color=color,
                line_width=1.5,
                annotation_text=f"{name}: {price:.2f}",
                annotation_position="right",
                annotation_font=dict(size=11, color=color),
                annotation_bgcolor=PLOTLY_ANNOTATION_BG,
                annotation_bordercolor=color,
                annotation_borderwidth=1,
                row=1, col=1,
            )

        fig.add_hline(
            y=current_price,
            line_dash="solid",
            line_color="#FF00FF",
            line_width=2.5,
            annotation_text=f"CMP: {current_price:.2f}",
            annotation_position="left",
            annotation_font=dict(size=12, color="#FF00FF"),
            annotation_bgcolor=PLOTLY_ANNOTATION_BG,
            annotation_bordercolor="#FF00FF",
            annotation_borderwidth=1,
            row=1, col=1,
        )

        # ML prediction zone - deliberately loud and NOT drawn from the same
        # palette as the Fib grid (grey/orange/goldenrod/seagreen/blue) or
        # the CMP line (magenta), since those bands already fill this same
        # price region and a same-family color would visually disappear
        # into them. Vivid neon green/red + a filled violet band between
        # them, well above the Fib grid's line width/opacity, so this reads
        # as a distinct overlay at a glance instead of "one more Fib line."
        if tp_price is not None and sl_price is not None:
            fig.add_hrect(
                y0=sl_price, y1=tp_price,
                fillcolor="rgba(142,68,173,0.16)",
                line_width=0, row=1, col=1,
            )
        if tp_price is not None:
            fig.add_hline(
                y=tp_price,
                line_dash="solid",
                line_color="#00c853",
                line_width=3.5,
                annotation_text=f"🎯 ML Target: {tp_price:.2f}",
                annotation_position="left",
                annotation_font=dict(size=14, color="#ffffff"),
                annotation_bgcolor="#00c853",
                annotation_bordercolor="#00c853",
                annotation_borderwidth=2,
                row=1, col=1,
            )
        if sl_price is not None:
            fig.add_hline(
                y=sl_price,
                line_dash="solid",
                line_color="#ff1744",
                line_width=3.5,
                annotation_text=f"🛑 ML Stop: {sl_price:.2f}",
                annotation_position="left",
                annotation_font=dict(size=14, color="#ffffff"),
                annotation_bgcolor="#ff1744",
                annotation_bordercolor="#ff1744",
                annotation_borderwidth=2,
                row=1, col=1,
            )

        # Mark the exact swing-high/swing-low bars the levels were measured
        # from - but only if they fall within the displayed window, since
        # the FIB_LOOKBACK_DAYS window (used to derive the levels) can
        # extend further back than the CHART_DISPLAY_MONTHS shown here.
        swing_x, swing_y, swing_text, swing_colors, swing_symbols = [], [], [], [], []
        if peak_date >= display_cutoff:
            swing_x.append(peak_date)
            swing_y.append(peak)
            swing_text.append(f"Swing High {peak:.2f}")
            swing_colors.append("#2e8b57")
            swing_symbols.append("triangle-down")
        if trough_date >= display_cutoff:
            swing_x.append(trough_date)
            swing_y.append(trough)
            swing_text.append(f"Swing Low {trough:.2f}")
            swing_colors.append("#c0392b")
            swing_symbols.append("triangle-up")

        if swing_x:
            fig.add_trace(go.Scatter(
                x=swing_x,
                y=swing_y,
                mode="markers+text",
                marker=dict(size=12, color=swing_colors, symbol=swing_symbols),
                text=swing_text,
                textposition="top center",
                name="Swing points",
                showlegend=False,
            ), row=1, col=1)

        # Volume bars (green/red by up/down day) + RSI line on a secondary axis.
        vol_colors = [
            "#2e8b57" if c >= o else "#c0392b"
            for c, o in zip(chart_display_df["Close"], chart_display_df["Open"])
        ]
        fig.add_trace(go.Bar(
            x=chart_display_df.index, y=chart_display_df["Volume"],
            marker_color=vol_colors, name="Volume", showlegend=False,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=chart_display_df.index, y=chart_display_df["RSI"], mode="lines",
            line=dict(color="#6a3d9a", width=1.5), name="RSI (14)",
        ), row=2, col=1, secondary_y=True)
        fig.add_hline(
            y=config.RSI_OVERBOUGHT, line_dash="dot", line_color="#c0392b",
            line_width=1, row=2, col=1, secondary_y=True,
        )
        fig.add_hline(
            y=config.RSI_OVERSOLD, line_dash="dot", line_color="#2e8b57",
            line_width=1, row=2, col=1, secondary_y=True,
        )

        # MACD panel: histogram (green/red by sign) + MACD/Signal lines + zero line.
        macd_hist_colors = [
            "#2e8b57" if v >= 0 else "#c0392b" for v in chart_display_df["MACD_HIST"]
        ]
        fig.add_trace(go.Bar(
            x=chart_display_df.index, y=chart_display_df["MACD_HIST"],
            marker_color=macd_hist_colors, name="MACD Histogram", showlegend=False,
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=chart_display_df.index, y=chart_display_df["MACD"], mode="lines",
            line=dict(color="#1f77b4", width=1.5), name="MACD",
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=chart_display_df.index, y=chart_display_df["MACD_SIGNAL"], mode="lines",
            line=dict(color="#e07b39", width=1.5), name="Signal",
        ), row=3, col=1)
        fig.add_hline(y=0, line_color="grey", line_width=1, row=3, col=1)

        fig.update_layout(
            title=(
                f"{chart_ticker} — Last {config.CHART_DISPLAY_MONTHS} Months "
                f"(Fibonacci levels from {config.FIB_LOOKBACK_DAYS}-Day range) "
                "+ Volume/RSI + MACD"
            ),
            xaxis_rangeslider_visible=False,
            height=900,
            yaxis_title="Price (INR)",
            yaxis2_title="Volume",
            yaxis3_title="MACD",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor=PLOTLY_PAPER_BG,
            plot_bgcolor=PLOTLY_PLOT_BG,
            font_color=PLOTLY_FONT_COLOR,
        )
        fig.update_xaxes(gridcolor=PLOTLY_GRID_COLOR, zerolinecolor=PLOTLY_ZERO_COLOR, tickfont=dict(color=PLOTLY_FONT_COLOR))
        fig.update_yaxes(gridcolor=PLOTLY_GRID_COLOR, zerolinecolor=PLOTLY_ZERO_COLOR, tickfont=dict(color=PLOTLY_FONT_COLOR))
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1, secondary_y=True)
        fig.update_xaxes(title_text="Date", tickformat="%d %b %Y", row=3, col=1)
        # scrollZoom=False so a mouse-wheel/trackpad scroll over the chart
        # scrolls the page as normal instead of zooming the chart - click-drag
        # box zoom, double-click reset, and pinch-zoom (touch) still work.
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False})

        # --- Metrics row 1, with arrows showing current MACD movement -----------
        macd_now = float(chart_df["MACD"].iloc[-1])
        macd_prev = float(chart_df["MACD"].iloc[-2])
        hist_now = float(chart_df["MACD_HIST"].iloc[-1])
        hist_prev = float(chart_df["MACD_HIST"].iloc[-2])

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("RSI (14)", f"{chart_df['RSI'].iloc[-1]:.1f}")
        with col2:
            st.metric("MACD Line", f"{macd_now:.3f}", delta=f"{macd_now - macd_prev:+.3f}")
        with col3:
            st.metric("MACD Histogram", f"{hist_now:.3f}", delta=f"{hist_now - hist_prev:+.3f}")
        with col4:
            st.metric(f"Volume vs {config.VOLUME_AVG_WINDOW}D Avg", f"{volume_ratio:.2f}x")
        with col5:
            st.metric("Last Close", f"₹{current_price:.2f}")

        st.caption(
            "Arrows on **MACD Line** / **MACD Histogram** show the change vs. the "
            "previous session (green = rising, red = falling) - a quick read on "
            "the current direction of MACD momentum."
        )

        # --- Metrics row 2: previous session, buy/sell pressure, sector ---------
        prev_date, prev_open, prev_close = get_reference_session(chart_df)
        buy_pct, sell_pct = calculate_buy_sell_pressure(chart_df)

        sector = sel_row["sector"]
        sector_trend_pct = sel_row["sector_trend_pct"]

        col6, col7, col8, col9, col10 = st.columns(5)
        with col6:
            st.metric("Prev Session Open", f"₹{prev_open:.2f}", help=f"Session: {prev_date}")
        with col7:
            st.metric(
                "Prev Session Close", f"₹{prev_close:.2f}",
                delta=f"{prev_close - prev_open:+.2f}", help=f"Session: {prev_date}",
            )
        with col8:
            st.metric("Buy % / Sell %", f"{buy_pct:.0f}% / {sell_pct:.0f}%")
        with col9:
            st.metric("Sector", sector)
        with col10:
            if not pd.isna(sector_trend_pct):
                st.metric(f"Sector Trend ({config.SECTOR_TREND_LOOKBACK_DAYS}D)", f"{sector_trend_pct * 100:+.2f}%")
            else:
                st.metric(f"Sector Trend ({config.SECTOR_TREND_LOOKBACK_DAYS}D)", "n/a")

        if is_market_open():
            st.caption(
                f"**Prev Session** ({prev_date}): last completed session — today's live bar is excluded. "
                f"**Buy % / Sell %**: volume-weighted proxy over {config.BUY_SELL_PRESSURE_WINDOW} sessions, not live order-book data."
            )
        else:
            st.caption(
                f"**Prev Session** ({prev_date}): today's just-closed session. "
                f"**Buy % / Sell %**: volume-weighted proxy over {config.BUY_SELL_PRESSURE_WINDOW} sessions, not live order-book data."
            )

        st.markdown("**MACD Pattern Analysis**")
        st.info(describe_macd_pattern(chart_df))

        # --- Fibonacci retracement breakdown -------------------------------------
        st.markdown("**How These Fibonacci Levels Were Chosen**")
        st.caption(
            f"Swing High: ₹{peak:.2f} on {peak_date.date()} | "
            f"Swing Low: ₹{trough:.2f} on {trough_date.date()} "
            f"(highest High / lowest Low over the last {config.FIB_LOOKBACK_DAYS} "
            "trading days, marked on the chart above). Each level = Swing High − "
            "ratio × (Swing High − Swing Low)."
        )

        fib_rows = []
        for name, price in sorted(levels.items(), key=lambda kv: kv[1]):
            ratio = float(name.strip("%")) / 100
            dist_pct = (price - current_price) / current_price * 100 if current_price else float("nan")
            fib_rows.append({
                "Level": name,
                "Ratio": round(ratio, 3),
                "Price": round(price, 2),
                "Distance from CMP %": round(dist_pct, 2),
            })
        fib_table = pd.DataFrame(fib_rows).style.set_properties(**{
            "background-color": COLOR_TABLE_BG,
            "color": COLOR_TABLE_TEXT,
            "border": f"1px solid {COLOR_TABLE_GRID}",
        })
        st.dataframe(fib_table, width="stretch", hide_index=True)
        st.caption(
            "**Ratio**: the Fibonacci retracement ratio for that level (0.0 = swing "
            "high, 1.0 = swing low). **Distance from CMP %**: positive = level is "
            "above the current price (potential resistance), negative = below "
            "(potential support)."
        )

        # --- Current position + likely next move ---------------------------------
        st.markdown("**Current Position & Likely Next Move**")
        st.markdown(
            f"Price (₹{current_price:.2f}) sits at the **{current_ratio * 100:.1f}%** "
            f"retracement of the swing range, nearest to the **{level_name}** level "
            f"(₹{level_price:.2f}), {distance_pct * 100:.2f}% away."
        )

        levels_above = [(n, p) for n, p in levels.items() if p > current_price]
        levels_below = [(n, p) for n, p in levels.items() if p < current_price]
        next_resistance = min(levels_above, key=lambda kv: kv[1]) if levels_above else None
        next_support = max(levels_below, key=lambda kv: kv[1]) if levels_below else None

        if next_resistance:
            r_name, r_price = next_resistance
            st.markdown(
                f"- **Resistance above:** {r_name} level at ₹{r_price:.2f} "
                f"({(r_price - current_price) / current_price * 100:.2f}% above CMP)."
            )
        if next_support:
            s_name, s_price = next_support
            st.markdown(
                f"- **Support below:** {s_name} level at ₹{s_price:.2f} "
                f"({(current_price - s_price) / current_price * 100:.2f}% below CMP)."
            )

        if hist_now >= 0:
            st.markdown(
                "- MACD momentum is currently **bullish** (histogram above zero), "
                "so price is more likely to move toward resistance / the swing "
                "high while this holds."
            )
        else:
            st.markdown(
                "- MACD momentum is currently **bearish** (histogram below zero), "
                "so price is more likely to move toward support / the swing low "
                "while this holds."
            )


# ---------------------------------------------------------------------------
# Tab 1: Shortlist table
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Heads-up warnings before buying - information only, never change a score.
# ---------------------------------------------------------------------------
RESULTS_WARN_DAYS = 7       # flag quarterly results due within this many days
RESULTS_JUST_OUT_DAYS = 2   # ...or announced this recently
SECTOR_CROWD_MIN = 4        # note when this many shortlisted stocks share a sector
def _heads_up(signals, data_issues=None):
    """
    {ticker: [(short_tag, full_sentence), ...]} - results due soon, NSE
    surveillance / tight price limit, or a stock that hit its price limit
    on its last move. Empty list = nothing to flag.
    """
    tickers = tuple(sorted(signals["ticker"]))
    results = _load_results_dates(tickers)
    bands = _load_nse_bands()
    today = pd.Timestamp.now(tz=config.MARKET_TIMEZONE).date()
    out = {}
    for _, r in signals.iterrows():
        t, flags = r["ticker"], []
        rd = results.get(t) or {}
        nxt, last = rd.get("next"), rd.get("last")
        if nxt is not None and (nxt - today).days <= RESULTS_WARN_DAYS:
            days = (nxt - today).days
            when = "today" if days == 0 else f"in {days} day{'s' if days != 1 else ''}"
            src = ("board meeting announced to BSE" if rd.get("next_src") == "BSE"
                   else "Yahoo's estimate - the company hasn't announced the date yet")
            flags.append((f"📅 {days}d", f"Quarterly results {when} ({nxt:%d %b}, {src}) - the price can "
                                         "jump either way on the day."))
        elif last is not None and (today - last).days <= RESULTS_JUST_OUT_DAYS:
            flags.append(("📅 out", f"Quarterly results just came out ({last:%d %b}) - the dip may be "
                                    "the market reacting to them."))
        # Data check (18 Dec 2026): this stock's newest price is older than the other stocks', or
        # its last day's move was implausibly big - check the price on your broker before buying.
        di = data_issues or {}
        if t in (di.get("stale") or {}):
            flags.append(("⚠️ old price", f"Its newest price is from {di['stale'][t]}, older than the other "
                                          f"stocks' ({di.get('latest')}): Yahoo may have missed the last session. "
                                          "Check the price on your broker before buying."))
        if t in (di.get("jumps") or {}):
            flags.append(("⚠️ check price", f"Moved {di['jumps'][t] * 100:+.0f}% on the last day, more than NSE's "
                                            "usual 20% daily limit: possibly a data error (or a big event). Check the "
                                            "price on your broker before buying."))
        fund = next((x for x in (r.get("reasons") or []) if str(x).startswith("Fundamentals -")), None)
        if fund:
            flags.append((f"⚠️ −{-(r.get('score_breakdown') or {}).get('fundamentals', 0):.0f}",
                          fund.split(". On 10 years")[0] + " - points taken off the Score."))
        band, remarks = bands.get(t.replace(".NS", ""), ("", "-"))
        if remarks not in ("", "-", "nan"):
            flags.append(("🛑 NSE", f"Under NSE surveillance ({remarks}) - extra trading restrictions."))
        try:
            band_pct = float(band)
        except ValueError:
            band_pct = None   # "No Band" (F&O stocks) - no fixed daily price limit
        if band_pct is not None:
            if band_pct <= 5:
                flags.append(("🔒 band", f"Tight {band_pct:g}% daily price limit - can get stuck and be hard "
                                         "to sell quickly."))
            prev = r.get("prev_session_close")
            if prev and prev == prev and r["close"]:
                move = abs(r["close"] / prev - 1) * 100
                if move >= band_pct - 0.5:
                    flags.append(("🔒 limit", f"Moved {move:.1f}% on the last session - at its {band_pct:g}% "
                                              "price limit, so orders may not fill."))
        out[t] = flags
    return out


def _sector_crowding_note(signals):
    """Plain note when SECTOR_CROWD_MIN+ of the shortlisted stocks share one sector (None otherwise)."""
    stocks = signals[~signals["ticker"].isin(config.GOLD_SILVER_TICKERS)]
    counts = stocks["sector"].value_counts()
    crowded = counts[counts >= SECTOR_CROWD_MIN]
    if crowded.empty:
        return None
    parts = ", ".join(f"{n} of {len(stocks)} are {sec}" for sec, n in crowded.items())
    return (f"Heads-up: {parts} - one bad day for that sector would hit all of them together. "
            "Consider not buying every one.")


@st.cache_resource(show_spinner=False)
def _drop_reasons_job(scan_key, stocks_json):
    """
    Writes the "📰 Why it dropped" lines for a scan on a background thread,
    once per scan per server process (the LLM answer is also cached in the
    database for the day). Returns a holder dict the page reads:
    {"status": "running"/"done", "reasons": {ticker: line}}.
    """
    import json
    import threading
    from streamlit.runtime.scriptrunner import add_script_run_ctx
    from ai_analyst import get_drop_reasons

    holder = {"status": "running", "reasons": {}}

    def work():
        try:
            holder["reasons"] = get_drop_reasons(json.loads(stocks_json))
        except Exception as e:
            print(f"[app] drop reasons failed: {e}")
        holder["status"] = "done"

    th = threading.Thread(target=work, daemon=True)
    add_script_run_ctx(th)
    th.start()
    return holder


def _drop_reasons_for(scan_key, signals):
    """Starts (or reads) the background "why it dropped" job for this scan's stocks (not Gold/Silver)."""
    import json
    if not config.LLM_API_KEY or config.LLM_API_KEY == "your_llm_api_key_here":
        return None
    stocks = []
    for _, r in signals[~signals["ticker"].isin(config.GOLD_SILVER_TICKERS)].iterrows():
        hi90 = float(r.get("fib_high") or 0)
        stocks.append({
            "ticker": r["ticker"], "sector": r.get("sector") or "?", "close": float(r["close"]),
            "below_90d_high_pct": (1 - float(r["close"]) / hi90) * 100 if hi90 else 0.0,
            "below_52w_high_pct": abs(float(r.get("pct_from_52w_high") or 0)) * 100,
            "sector_trend_pct": float(r.get("sector_trend_pct") or 0) * 100,
        })
    return _drop_reasons_job(scan_key, json.dumps(stocks, sort_keys=True))


@st.cache_data(show_spinner=False)
def _load_expectations():
    """expectations.json: how past Shortlist picks turned out (10-year backtest, 19 Dec 2026)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expectations.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _render_expectation(scan_date):
    """
    "What to expect" for a pick (19 Dec 2026), from how past Shortlist picks did in the same kind of
    market (weak week = under 40% of stocks above their 200-day average, else normal). Not by Score:
    in the 10-year test a higher Score didn't mean a better outcome, the market state did.
    """
    exp = _load_expectations()
    if not exp:
        return
    ms = _load_market_state() or {}
    weak = None
    try:
        from ml.shadow_picks import WEAK_BREADTH
        if ms.get("breadth200") is not None and (pd.Timestamp(str(scan_date)) - pd.Timestamp(ms["scan_date"])).days <= 7:
            weak = ms["breadth200"] < WEAK_BREADTH
    except Exception:
        weak = None
    s = exp["weak" if weak else "normal" if weak is not None else "all"]
    kind = ("a **weak-market week** like this one" if weak else "a **normal week** like this one" if weak is not None
            else "all weeks")
    reach, never = round(s["hit"] * 100), round((1 - s["hit"]) * 100)
    st.info(
        f"🧭 **What to expect** - past Shortlist picks bought in {kind} (10 years, 2016 – 2026): "
        f"**{reach} of 100 reached +8.5%**, half of those within **{s['median_days']} trading days**; "
        f"**{never} of 100 hadn't by the 3-month review** (they were down {abs(s['avg_loss_if_missed']) * 100:.0f}% "
        f"on average then), and **{s['deep'] * 100:.0f} of 100 fell more than 15%**. "
        "So a slow stock is normal for this plan; the 3-month review is part of it."
    )


@st.cache_data(ttl=300, show_spinner=False)
def _load_market_state():
    return db_handler.get_latest_market_state()


def _render_weak_market_banner(scan_date):
    """
    Banner when few stocks are above their 200-day average (market_state, saved by the
    background job). 10-year backtest on the Nifty 100 + Midcap 150 (2018 - Sep 2026):
    dips bought in those weeks made far more than in normal weeks, in every period, so
    buying more then (spare cash) added ~₹5.9 lakh. Information only - the Shortlist's
    ranking is unchanged.
    """
    ms = _load_market_state()
    if not ms or ms.get("breadth200") is None:
        return
    try:
        age = (pd.Timestamp(str(scan_date)) - pd.Timestamp(ms["scan_date"])).days
    except Exception:
        return
    from ml.shadow_picks import WEAK_BREADTH
    if age > 7 or ms["breadth200"] >= WEAK_BREADTH:
        return
    pct = ms["breadth200"] * 100
    st.success(
        f"🔥 **Weak market: a good week to buy more dips.** Only **{pct:.0f}%** of the {ms['stocks']} stocks "
        f"are above their 200-day average (weak = under {WEAK_BREADTH * 100:.0f}%).  \n"
        "In the 10-year test on these stocks (2018 – Sep 2026), dips bought in weeks like this made about "
        "**₹45,000 per 100 trades of ₹10,000**, against about **₹12,000** in normal weeks, and did better in "
        "every period. Putting **twice the usual amount** per trade in these weeks added about ₹5.9 lakh over "
        "9 years, but needed up to ~70% more money free at once, because weak weeks come in clusters. "
        "Only use spare cash; the list below is ranked the same as always."
    )


def _render_daily_summary(signals, ml_info, flags, watchlist, drops):
    """
    "☀️ Today at a glance": market mood, the top 3 dips, anything that needs
    attention and the pinned stocks - one box, so a quick morning check
    needs no scrolling. Information only; reuses numbers shown elsewhere.
    """
    stocks = signals[~signals["ticker"].isin(config.GOLD_SILVER_TICKERS)].copy()
    top = stocks.sort_values("score", ascending=False, kind="stable").head(3)
    by_ticker = signals.set_index("ticker")

    with st.container(border=True):
        st.markdown("**☀️ Today at a glance**")
        c1, c2 = st.columns(2)
        with c1:
            mood = (f"{_regime_emoji} **{_regime_label}**" if "_regime_label" in globals() else "—")
            sectors = ""
            if "_top_sector_row" in globals():
                sectors = (f" · strongest {_top_sector_row['sector']} {_top_sector_row['trend_week_pct'] * 100:+.1f}%, "
                           f"weakest {_bottom_sector_row['sector']} {_bottom_sector_row['trend_week_pct'] * 100:+.1f}% "
                           f"({config.SECTOR_TREND_WEEK_DAYS}D)")
            st.markdown(f"**Market:** {mood}{sectors}")
            lines = []
            for i, (_, r) in enumerate(top.iterrows(), 1):
                t = r["ticker"]
                why = (drops or {}).get("reasons", {}).get(t)
                lines.append(f"{i}. **{t.replace('.NS', '')}** ₹{r['close']:,.2f} → ₹{r['close'] * GTT_TARGET_MULT:,.2f} "
                             f"· Score {r['score']:.0f}"
                             + (f"  \n   _📰 {why}_" if why else ""))
            st.markdown("**Top dips today:**  \n" + ("\n".join(lines) if lines else "—"))
        with c2:
            attention = [f"**{t.replace('.NS', '')}**: {text}" for t, items in flags.items() for _, text in items]
            crowd = _sector_crowding_note(signals)
            if crowd:
                attention.append(crowd)
            st.markdown("**Needs attention:**  \n" + ("\n".join(f"- {a}" for a in attention[:6])
                                                        if attention else "Nothing flagged ✅"))
            if len(attention) > 6:
                st.caption(f"+{len(attention) - 6} more in the Heads-up column.")
            if watchlist:
                pins = []
                for t in watchlist:
                    if t in by_ticker.index:
                        pins.append(f"⭐ **{t.replace('.NS', '')}** on today's list · Score "
                                    f"{by_ticker.loc[t, 'score']:.0f}")
                    else:
                        pins.append(f"⭐ {t.replace('.NS', '')}: not on today's list")
                st.markdown("**Your pinned stocks:**  \n" + "  \n".join(pins))


@st.cache_resource(show_spinner=False)
def _prefetch_company_basics(scan_key, tickers):
    """
    Warms the company-basics cache for the shortlist on a background thread,
    once per scan per server process, so the Company Basics panel opens
    instantly instead of waiting on Yahoo/screener.in at click time.
    """
    import threading
    from streamlit.runtime.scriptrunner import add_script_run_ctx

    def work():
        for t in tickers:
            if t in config.GOLD_SILVER_TICKERS:
                continue
            try:
                fundamentals.get_company_basics(t)
            except Exception:
                pass

    th = threading.Thread(target=work, daemon=True)
    add_script_run_ctx(th)
    th.start()
    return True


GTT_TARGET_MULT = 1.085   # +8.5% GTT sell target shown on the Shortlist (display only)
REVIEW_AFTER_DAYS = 90    # ~63 trading sessions, in calendar days


def _stat_tiles(tiles):
    """
    Label/value tiles in a wrapping grid: each tile is at least ~150px wide
    and the grid wraps to more rows on a narrow panel or phone, so values
    are never cut off with "…" (st.metric truncates in narrow columns).
    tiles: list of (label, value, note-or-None).
    """
    cells = []
    for label, value, note in tiles:
        note_html = (f'<div style="font-size:0.8rem;opacity:0.75">{html.escape(note)}</div>' if note else "")
        cells.append(
            '<div style="padding:6px 8px;border:1px solid rgba(128,128,128,0.25);border-radius:8px">'
            f'<div style="font-size:0.8rem;opacity:0.7">{html.escape(label)}</div>'
            f'<div style="font-size:1.35rem;font-weight:600;line-height:1.3;overflow-wrap:anywhere">{html.escape(value)}</div>'
            f"{note_html}</div>"
        )
    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));'
        f'gap:8px;margin:4px 0 12px 0">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def _render_stock_inspector(sel_ticker, ml, ml_info, watchlist, flags=(), drop_reason=None):
    """
    Selected-stock summary on the Shortlist: header + pin, the stock's ML
    70/30 numbers, a quick execution strip (close / GTT target / review
    date), the five detail metrics and the score reasons. The chart and the
    rest are drawn by _render_stock_detail, full width.
    """
    sel_row = signals_df[signals_df["ticker"] == sel_ticker].iloc[0]

    # Header and Pin stacked, not side by side: in the split view's narrow
    # panel a side column squeezed the button to one letter per line.
    _bd = sel_row["score_breakdown"] or {}
    st.markdown(
        f"#### {sel_row['ticker']} ({sel_row['sector']}) — Score {sel_row['score']:.0f}/100"
    )
    if _bd.get("fundamentals", 0) < 0:   # owner's bad-fundamentals rule (18 Dec 2026)
        st.caption(f"⚠️ {-_bd['fundamentals']:.0f} points off the Score for bad fundamentals - see the reasons below.")
    if "v2_place" in _bd:   # Score v2 scan (config.SCORE_V2_ENABLED, score_v2.py)
        st.caption(f"Score v2: #{_bd['v2_place']} of today's {_bd['v2_pool']} dips by the trees + surprise "
                   f"model · old Score {_bd.get('score_v1', 0):.0f}/100")
    _is_pinned = sel_ticker in watchlist
    if st.button(
        "⭐ Unpin" if _is_pinned else "☆ Pin",
        key=f"pin_toggle_{sel_ticker}",
    ):
        if _is_pinned:
            db_handler.remove_from_watchlist(user_email, sel_ticker)
            st.toast(f"Unpinned {sel_ticker}")
        else:
            db_handler.add_to_watchlist(user_email, sel_ticker)
            st.toast(f"⭐ Pinned {sel_ticker}", icon="⭐")
        # Plain rerun (not scope="fragment") - Streamlit only allows the
        # fragment scope on a rerun triggered by the fragment's OWN
        # interaction dispatch; pinning is occasional, so a full rerun
        # is a fine tradeoff.
        st.rerun()

    if drop_reason:
        st.info(f"📰 **Why it dropped (AI, from recent news):** {drop_reason}")
    if flags:
        st.warning("**Before buying:**\n" + "\n".join(f"- {text}" for _, text in flags))

    # --- Quick execution strip ------------------------------------------------
    _close = float(sel_row["close"])
    try:
        _review = (pd.Timestamp(scan_date) + pd.Timedelta(days=REVIEW_AFTER_DAYS)).strftime("%d %b %Y")
    except (ValueError, TypeError):
        _review = "—"
    _stat_tiles([
        ("Last Close", f"₹{_close:,.2f}", None),
        ("GTT Sell Target (+8.5%)", f"₹{_close * GTT_TARGET_MULT:,.2f}", None),
        ("63-Day Review Date", _review, f"scan date + {REVIEW_AFTER_DAYS} days"),
    ])
    if sel_ticker not in config.GOLD_SILVER_TICKERS:
        _render_expectation(scan_date)
    _stat_tiles([
        ("Nearest Fib", f"{sel_row['nearest_fib_level']} @ {sel_row['nearest_fib_price']:.2f}", None),
        ("52W High", f"₹{sel_row['week52_high']:,.2f}", f"{sel_row['pct_from_52w_high'] * 100:.1f}% below"),
        ("Vol vs 20D Avg", f"{sel_row['volume_ratio']:.2f}x", None),
        ("Buy % / Sell %", f"{sel_row['buy_pct']:.0f}% / {sel_row['sell_pct']:.0f}%", None),
        (f"Sector Trend ({config.SECTOR_TREND_LOOKBACK_DAYS}D)", f"{sel_row['sector_trend_pct'] * 100:+.2f}%", None),
    ])

    for reason in sel_row["reasons"]:
        st.markdown(f"- {reason}")


def _render_company_panel(sel_ticker):
    """Company basics for the selected stock: key ratios, quarterly P&L and shareholding pattern."""
    st.markdown(f"#### 🏢 Company Basics — {sel_ticker}")
    with st.spinner("Loading company basics..."):
        _basics = fundamentals.get_company_basics(sel_ticker)
    if _basics:
        _render_company_basics(_basics, include_cashflow=False)
    else:
        st.caption("Could not load fundamental data for this stock.")


def _render_stock_detail(sel_ticker, show_basics=True):
    """
    Full-width part of the selected stock: company basics (unless they're
    already shown under the table in split view), the chart, then the AI
    write-up.
    """
    sel_row = signals_df[signals_df["ticker"] == sel_ticker].iloc[0]

    if show_basics:
        _render_company_panel(sel_ticker)

    # --- Chart, full width, directly below the stock's numbers ---------------
    st.markdown(f"#### 📐 {sel_ticker} — Fibonacci Retracement Chart")
    _render_chart_analysis(sel_row)

    # --- AI analysis for the selected stock ----------------------------------
    st.markdown("#### 🤖 AI Analysis")
    _displayed_commentary = st.session_state.get(f"regen_{scan_date}", ai_commentary)
    _ai_section = (
        _split_ai_commentary(_displayed_commentary, [sel_row["ticker"]]).get(sel_row["ticker"], "")
        if _displayed_commentary else ""
    )
    if _ai_section:
        _btn_col, _regen_col, _ = st.columns([1, 1, 6])
        with _btn_col:
            _escaped_comm = html.escape(_ai_section)
            st.markdown(
                f'<textarea id="_ai_comm_text" style="position:fixed;left:-9999px">{_escaped_comm}</textarea>'
                '<button onclick="navigator.clipboard.writeText(document.getElementById(\'_ai_comm_text\').value)'
                '.then(()=>{{this.innerHTML=\'✅ Copied!\';setTimeout(()=>this.innerHTML=\'📋 Copy\',1500)}})"'
                ' style="padding:4px 12px;border-radius:4px;border:1px solid #ccc;cursor:pointer;background:transparent">📋 Copy</button>',
                unsafe_allow_html=True,
            )
        with _regen_col:
            if st.button("🔄 Regenerate", key="regen_ai_btn"):
                with st.spinner("Regenerating AI commentary..."):
                    try:
                        _new_comm = get_ai_recommendations(signals_df)
                        st.session_state[f"regen_{scan_date}"] = _new_comm
                        st.rerun()
                    except Exception as _e:
                        st.error(f"Regeneration failed: {_e}")
        st.markdown(_ai_section)
    else:
        st.caption(
            "No AI write-up for this stock yet - only the top-ranked picks "
            "get a full Entry/Stop-Loss/Take-Profit analysis at scan time."
        )

    if sel_ticker not in config.GOLD_SILVER_TICKERS:
        _render_news(sel_ticker)


def _md_text(text):
    """Plain text safe inside Streamlit markdown (no stray links, bold or $...$ maths)."""
    return re.sub(r"([\\`*_\[\]$<>#|])", r"\\\1", str(text))


def _render_news(ticker):
    """
    "📰 News & company filings" for the selected stock (17 Dec 2026): the last 14 days of
    headlines (Google News + Bing News, Yahoo when those are thin) and the company's own BSE
    filings, routine paperwork left out (news.py). Information only - never part of the Score.
    """
    import news
    st.markdown("#### 📰 News & company filings")
    st.caption("Last 14 days. Information only: news never changes the Score (three tests on 5 years "
               "of company filings found no way to pick better dips from it).")
    with st.spinner("Fetching news..."):
        heads, files = news.headlines(ticker), news.filings(ticker)
    col_h, col_f = st.columns(2)
    with col_h:
        st.markdown("**Headlines**")
        if heads:
            st.markdown("\n".join(
                f"- {h['date']:%d %b} · " + (f"[{_md_text(h['title'])}]({h['url']})" if h.get("url") else _md_text(h["title"]))
                + (f" · *{_md_text(h['source'])}*" if h.get("source") else "")
                for h in heads))
        else:
            st.caption("No headlines naming the company in the last 14 days.")
    with col_f:
        st.markdown("**Company filings to BSE**")
        if files:
            st.markdown("\n".join(
                f"- {f['date']:%d %b} · **{_md_text(f['category'])}:** "
                + (f"[{_md_text(f['title'])}]({f['url']})" if f.get("url") else _md_text(f["title"]))
                for f in files))
        elif news._bse_code(ticker):
            st.caption("No company filings in the last 14 days (routine paperwork left out).")
        else:
            st.caption("Not listed on BSE, so no filings here; check NSE's announcements page.")


with tab_shortlist:
    st.subheader(f"Shortlist — {scan_date}")
    _scan_ts = scan_timestamps.get(scan_date, "")

    if signals_df.empty:
        _render_health_bar(scan_date, _scan_ts, _ml_state(scan_date, _scan_ts))
        st.info("No stocks met the scoring threshold on this date.")
    else:
        # Fragment boundary: everything below (health bar, table, filters,
        # pin/compare/card-view, per-stock detail panel + chart) reruns on its own when a widget
        # INSIDE it changes (row select, checkbox, search, pin button) -
        # NOT the score breakdown chart, sector intelligence, or heatmap
        # below it, which only re-render on a real full-page rerun. This is
        # what actually fixes the full-page redraw on every click (the
        # sticky-bar removal earlier only removed one symptom of it).
        # While the background ML-2 run for this scan is still computing, the
        # fragment re-runs itself every 3 s so the ML 70/30 column, the
        # selected stock's ML line and the Combined picks fill in on their
        # own (the selected row is kept - see the shortlist_table key).
        # Once ready it does one full rerun to drop the timer (see the end
        # of the fragment), so there's no polling the rest of the time.
        _ml_polling = _ml_state(scan_date, _scan_ts)["status"] == "computing"
        # Same for the "📰 Why it dropped" lines, written on a background thread.
        _drops_early = _drop_reasons_for(str(scan_date), signals_df)
        _drops_polling = bool(_drops_early) and _drops_early["status"] == "running"
        _ml_polling = _ml_polling or _drops_polling

        @st.fragment(run_every=3 if _ml_polling else None)
        def _render_shortlist_interactive():
            ml = _ml_state(scan_date, _scan_ts)
            _render_health_bar(scan_date, _scan_ts, ml)

            # --- Day-over-day diff vs the previous retained scan ----------------
            # SCAN_HISTORY_RETENTION_DAYS bounds how far back `available_dates`
            # goes, so "previous" here means the next-older retained scan, not
            # necessarily yesterday.
            prev_scan_date = None
            prev_signals_df = None
            if scan_date in available_dates:
                _scan_idx = available_dates.index(scan_date)
                if _scan_idx + 1 < len(available_dates):
                    prev_scan_date = available_dates[_scan_idx + 1]
                    _prev_result = db_handler.get_scan_by_date(prev_scan_date)
                    if _prev_result is not None:
                        _, _, prev_signals_df = _prev_result
    
            if prev_signals_df is not None and not prev_signals_df.empty:
                prev_scores = dict(zip(prev_signals_df["ticker"], prev_signals_df["score"]))
            else:
                prev_scores = None
    
            display_df = signals_df.copy()
            display_df["score_display"] = display_df["score"].round(0).astype(int)
            display_df["macd_hist_display"] = display_df.apply(
                # ▲/▼ prefix redundant with the green/red styling below (see
                # _style_macd_diff) - readable without relying on color alone.
                lambda r: f"{'▲' if r['macd_hist'] > 0 else '▼' if r['macd_hist'] < 0 else '–'} "
                          f"{r['macd_hist']:.2f} ({r['macd_hist_direction']})",
                axis=1,
            )
            display_df["buy_sell_display"] = display_df.apply(
                lambda r: f"{r['buy_pct']:.0f}% / {r['sell_pct']:.0f}%", axis=1
            )
            display_df["sector_trend_display"] = (display_df["sector_trend_pct"] * 100).round(2)
            display_df["signals_display"] = display_df["score_breakdown"].apply(_signal_tags)
    
            display_df = display_df[[
                "ticker", "sector", "close", "rsi", "macd_hist_display", "nearest_fib_level",
                "nearest_fib_price", "fib_distance_pct", "week52_high",
                "pct_from_52w_high", "volume_ratio", "buy_sell_display",
                "sector_trend_display", "score_display",
                "signals_display",
            ]].rename(columns={
                "ticker": "Ticker",
                "sector": "Sector",
                "close": "Price",
                "rsi": "RSI",
                "macd_hist_display": "MACD-Signal Diff (dir)",
                "nearest_fib_level": "Nearest Fib",
                "nearest_fib_price": "Fib Price",
                "fib_distance_pct": "Fib Dist %",
                "week52_high": "52W High",
                "pct_from_52w_high": "% From 52W High",
                "volume_ratio": "Vol vs 20D Avg",
                "buy_sell_display": "Buy % / Sell %",
                "sector_trend_display": "Sector Trend % (10D)",
                "score_display": "Score",
                "signals_display": "Signals",
            })
            display_df["Fib Dist %"] = (display_df["Fib Dist %"] * 100).round(2)
            display_df["% From 52W High"] = (display_df["% From 52W High"] * 100).round(2)
            display_df["Vol vs 20D Avg"] = display_df["Vol vs 20D Avg"].round(2)
            display_df[["Price", "RSI", "Fib Price", "52W High"]] = (
                display_df[["Price", "RSI", "Fib Price", "52W High"]].round(2)
            )
    
            # --- New display-only columns (no effect on scores) ---------------
            # +8.5% Target: the GTT sell price for this stock's close.
            _ml_info = {t: _ml_info_for(t, ml) for t in signals_df["ticker"]}
            _score_by_ticker = dict(zip(signals_df["ticker"], signals_df["score"]))
            display_df.insert(display_df.columns.get_loc("Price") + 1, "+8.5% Target",
                              (display_df["Price"] * GTT_TARGET_MULT).round(2))
            # Heads-up: results due, NSE surveillance / price limits (info only).
            _flags = _heads_up(signals_df, (db_handler.get_scan_meta(scan_date) or {}).get("data_issues"))
            display_df.insert(display_df.columns.get_loc("Ticker") + 1, "Heads-up",
                              display_df["Ticker"].map(lambda t: " ".join(tag for tag, _ in _flags.get(t, []))))
            _prefetch_company_basics(str(scan_date), tuple(signals_df["ticker"]))

            # Row order: pinned stocks first, then by Score (highest first) -
            # the same order that decides the shortlist. No visible "Pinned"
            # column - pin status shows via the ⭐/☆ button in the stock panel.
            watchlist = db_handler.get_watchlist(user_email)
            display_df["_pinned"] = display_df["Ticker"].isin(watchlist)
            display_df["_live"] = display_df["Ticker"].map(_score_by_ticker)
            display_df = display_df.sort_values(
                by=["_pinned", "_live"], ascending=[False, False], kind="stable"
            ).drop(columns=["_pinned", "_live"]).reset_index(drop=True)

            # "Why it dropped" lines (AI, background) and the at-a-glance box.
            _drops = _drop_reasons_for(str(scan_date), signals_df)
            _render_weak_market_banner(scan_date)
            _render_daily_summary(signals_df, _ml_info, _flags, watchlist, _drops)

            # Compact view by default (better on mobile / narrow screens) - the
            # remaining columns are still available via the checkbox below, and
            # always shown in the per-row detail panel when a row is clicked.
            # Score straight after the stock: in split view the table is narrow, and
            # with Score 4th it was off-screen to the right (owner, 17 Dec 2026).
            compact_columns = [
                "Ticker", "Score", "Price", "+8.5% Target", "Heads-up", "Sector", "RSI",
                "MACD-Signal Diff (dir)", "Nearest Fib", "Fib Dist %",
            ]
            display_df = display_df[["Ticker", "Score"] + [c for c in display_df.columns
                                                          if c not in ("Ticker", "Score")]]
            _filter_col1, _filter_col2 = st.columns([2, 1])
            with _filter_col1:
                _search = st.text_input(
                    "🔍 Filter by ticker", key="shortlist_search", placeholder="e.g. RELIANCE",
                    label_visibility="collapsed",
                ).strip().upper()
            with _filter_col2:
                _sector_filter = st.selectbox(
                    "Sector",
                    ["All Sectors"] + sorted(display_df["Sector"].unique().tolist()),
                    key="shortlist_sector_filter",
                    label_visibility="collapsed",
                )
            if _search:
                display_df = display_df[display_df["Ticker"].str.contains(_search, na=False)]
            if _sector_filter != "All Sectors":
                display_df = display_df[display_df["Sector"] == _sector_filter]

            # Streamlit can't detect the viewport server-side, so these are
            # explicit toggles. Split view puts the table and the selected
            # stock side by side; Streamlit stacks columns on narrow (phone)
            # screens, so there the stock panel simply lands right below
            # the table. Card view is the easier-to-thumb-through phone list.
            _split_toggle, _card_toggle, _col_toggle = st.columns(3)
            with _split_toggle:
                split_view = st.checkbox("🖥️ Split view", value=True, key="shortlist_split_view")
            with _card_toggle:
                card_view = st.checkbox("📱 Card view", value=False, key="shortlist_card_view")
            with _col_toggle:
                show_all_cols = st.checkbox(
                    "Show all columns", value=False, key="shortlist_all_cols",
                    help="Adds 52W high, volume, buy/sell pressure and sector trend.",
                )
            table_df = display_df if show_all_cols else display_df[compact_columns]

            _crowd = _sector_crowding_note(signals_df)
            if _crowd:
                st.caption(f"⚖️ {_crowd}")

            if split_view and not card_view:
                _table_area, _detail_area = st.columns([3, 2], gap="medium")
            else:
                _table_area, _detail_area = st.container(), st.container()

            with _table_area:
                if card_view:
                    # One compact, full-width card per stock - no columns
                    # inside, so nothing can force a horizontal scroll.
                    for _, crow in table_df.iterrows():
                        _t = crow["Ticker"]
                        with st.container(border=True):
                            _card_pin = "⭐ " if _t in watchlist else ""
                            st.markdown(
                                f"{_card_pin}**{_t.replace('.NS', '')}** · Score **{_score_by_ticker[_t]:.0f}**/100  \n"
                                f"Close ₹{crow['Price']:,.2f} → Target ₹{crow['+8.5% Target']:,.2f}"
                                + (f"  \n⚠️ {crow['Heads-up']}" if crow["Heads-up"] else "")
                            )
                            if st.button("Details", key=f"card_details_{_t}", use_container_width=True):
                                st.session_state["_card_selected_ticker"] = _t
                    select_event = None
                else:
                    # With all columns shown, let the table keep its natural (wider)
                    # width and scroll horizontally instead of squeezing every column
                    # into the container.
                    table_width = "content" if (show_all_cols and not split_view) else "stretch"
                    styled_table = (
                        table_df.style.set_properties(**{
                            "background-color": COLOR_TABLE_BG,
                            "color": COLOR_TABLE_TEXT,
                            "border": f"1px solid {COLOR_TABLE_GRID}",
                        })
                        .map(_style_rsi, subset=["RSI"])
                        .map(_style_macd_diff, subset=["MACD-Signal Diff (dir)"])
                        # Every number to 2 decimals (the Styler's default is 6, e.g. RSI 41.040000).
                        .format({c: ("{:.0f}" if c == "Score" else "{:.2f}") for c in table_df.select_dtypes("number").columns})
                    )
                    # Selection survives reruns (incl. the ML auto-refresh):
                    # with a key, Streamlit ties the selection to the key and
                    # selection mode, not to the table's data.
                    select_event = st.dataframe(
                        styled_table, width=table_width, hide_index=True,
                        on_select="rerun", selection_mode="single-row-required", key="shortlist_table",
                        column_config={
                            "Ticker": st.column_config.TextColumn("Ticker", pinned=True),
                            # A 0-100 bar, so how good one stock is next to another shows at a glance.
                            "Score": st.column_config.ProgressColumn(
                                "Score", min_value=0, max_value=100, format="%d", pinned=True,
                                help="Today's score out of 100 - the list is ranked by it",
                            ),
                        },
                    )

            selected_rows = select_event["selection"]["rows"] if select_event else []
            sel_ticker = None
            if selected_rows and selected_rows[0] < len(table_df):
                # Resolve by ticker, not raw position - table_df (what's actually
                # displayed/selected) can be filtered (search/sector) and/or
                # reordered (pinned rows first) relative to signals_df, so a
                # positional index into signals_df could silently point at the
                # wrong stock.
                sel_ticker = table_df.iloc[selected_rows[0]]["Ticker"]
                # The table remembers the selected ROW POSITION. When the rows
                # re-sort under it (e.g. a pin moving a stock to the top)
                # the same position would point at another stock - so if the
                # user hasn't clicked anything new, stay on the stock they had.
                _prev_sel = st.session_state.get("_shortlist_sel")
                if (_prev_sel and _prev_sel["rows"] == list(selected_rows)
                        and _prev_sel["ticker"] in table_df["Ticker"].values):
                    sel_ticker = _prev_sel["ticker"]
                st.session_state["_shortlist_sel"] = {"rows": list(selected_rows), "ticker": sel_ticker}
            elif card_view and st.session_state.get("_card_selected_ticker") in table_df["Ticker"].values:
                sel_ticker = st.session_state["_card_selected_ticker"]

            with _detail_area:
                if not sel_ticker:
                    if card_view:
                        st.caption("Tap **Details** on a card to see that stock here.")
                else:
                    _render_stock_inspector(sel_ticker, ml, _ml_info[sel_ticker], watchlist,
                                            flags=_flags.get(sel_ticker, []),
                                            drop_reason=(_drops or {}).get("reasons", {}).get(sel_ticker))

            # Split view: company basics fill the space under the table (left),
            # next to the stock summary (right). Other layouts show them
            # above the chart instead.
            _basics_on_left = split_view and not card_view
            if sel_ticker and _basics_on_left:
                with _table_area:
                    _render_company_panel(sel_ticker)

            # Chart + AI always full width (below the split, not squeezed
            # into the right-hand panel).
            if sel_ticker:
                _render_stock_detail(sel_ticker, show_basics=not _basics_on_left)

            # --- Secondary sections: below the table + selected stock ----------
            st.divider()
            with st.expander("🧪 Test lists (tracked in the background; they don't change your Score or Shortlist)",
                             expanded=False):
                _render_combined_picks(scan_date, signals_df, ml)

            with st.expander("🔬 Compare Stocks (side by side)", expanded=False):
                _compare_tickers = st.multiselect(
                    "Pick 2-4 stocks to compare",
                    options=table_df["Ticker"].tolist(),
                    max_selections=4,
                    key="compare_tickers",
                )
                if len(_compare_tickers) < 2:
                    st.caption("Pick at least 2 stocks to see them compared side by side.")
                else:
                    _compare_metrics = {}
                    for ticker in _compare_tickers:
                        r = signals_df[signals_df["ticker"] == ticker].iloc[0]
                        breakdown = r["score_breakdown"] or {}
                        _compare_metrics[ticker] = {
                            "Score": f"{r['score']:.1f}/100",
                            "Price": f"₹{r['close']:.2f}",
                            "+8.5% Target": f"₹{r['close'] * GTT_TARGET_MULT:.2f}",
                            "RSI": f"{r['rsi']:.1f}",
                            "MACD-Signal Diff": f"{r['macd_hist']:.2f} ({r['macd_hist_direction']})",
                            "Nearest Fib": f"{r['nearest_fib_level']} ({r['fib_distance_pct'] * 100:.2f}% away)",
                            "Swing Potential": f"{breakdown.get('swing', 0):.1f} / {config.SCORE_SWING_POTENTIAL} pts",
                            "52W High": f"₹{r['week52_high']:.2f} ({r['pct_from_52w_high'] * 100:.1f}% below)",
                            "Volume vs 20D Avg": f"{r['volume_ratio']:.2f}x",
                            "Sector": r["sector"],
                            "Sector Trend (10D)": f"{r['sector_trend_pct'] * 100:+.2f}%",
                            "Signals": _signal_tags(breakdown),
                        }
                    # dict-of-dicts -> outer keys (tickers) become columns, inner
                    # keys (metric names) become the row index - exactly the
                    # transposed "one column per stock" layout compare mode wants.
                    _compare_df = pd.DataFrame(_compare_metrics)[_compare_tickers]
                    styled_compare = _compare_df.style.set_properties(**{
                        "background-color": COLOR_TABLE_BG,
                        "color": COLOR_TABLE_TEXT,
                        "border": f"1px solid {COLOR_TABLE_GRID}",
                    })
                    st.dataframe(styled_compare, use_container_width=True)

            if prev_scores is not None:
                dropped_tickers = set(prev_scores) - set(signals_df["ticker"])
                if dropped_tickers:
                    dropped_list = ", ".join(
                        f"{t} ({prev_scores[t]}/100)" for t in sorted(dropped_tickers)
                    )
                    st.caption(f"📉 Dropped from the shortlist since {prev_scan_date}: {dropped_list}")

            with st.expander("ℹ️ Reading the table", expanded=False):
                st.markdown(
                    f"**+8.5% Target** — today's price × 1.085, the price to set a GTT sell order at.\n\n"
                    "**Score** — today's score out of 100. Rows are ranked by it (highest first; pinned "
                    "stocks stay at the top), and it alone decides the shortlist. When **Score v2** is "
                    "switched on it is the trees + surprise model's place among today's dips (100 = its "
                    "best dip today); the stock panel then also shows the old Score.\n\n"
                    f"**Heads-up** — things to check before buying (information only, scores unchanged): "
                    f"📅 4d = quarterly results in 4 days (📅 out = just announced); 🛑 NSE = under NSE "
                    f"surveillance; 🔒 band = tight daily price limit (5% or less); 🔒 limit = hit its "
                    f"price limit on the last session. Click the stock for the full sentence.\n\n"
                    f"**RSI** — 🟩 green when oversold (≤ {config.RSI_OVERSOLD}, possible bullish reversal), "
                    f"🟥 red when overbought (≥ {config.RSI_OVERBOUGHT}, possible bearish reversal).\n\n"
                    "**MACD-Signal Diff (dir)** — positive = MACD above Signal line (bullish), negative = below (bearish). "
                    "**(up)**/**(down)** shows whether the histogram rose or fell vs the prior session.\n\n"
                    "**Fib Dist %** — how close price is to its nearest Fibonacci retracement level.\n\n"
                    "**Signals** — which score components contributed points for this stock "
                    "(🔷 Fib, 🟠 RSI, 🟢 MACD, 🟣 Swing, 🔴 Sector — same colors as the Score "
                    "Breakdown chart further down). Click a row for the full breakdown including "
                    "52W high, volume, buy/sell pressure, and sector trend."
                )
                if show_all_cols:
                    st.markdown(
                        f"**% From 52W High** — how far current price sits below the 52-week high (0% = at the high). "
                        f"**Vol vs 20D Avg** — latest volume as a multiple of the {config.VOLUME_AVG_WINDOW}-day average "
                        f"(≥ {config.VOLUME_SURGE_RATIO}x = surge). "
                        f"**Buy % / Sell %** — volume-weighted proxy over the last {config.BUY_SELL_PRESSURE_WINDOW} sessions "
                        "(not live order-book data). "
                        "**Sector Trend % (10D)** — sector's average return over the last 10 sessions."
                    )

            # Auto-refresh ends itself: this fragment was registered with
            # run_every while ML was computing; once it's ready (or failed),
            # one full rerun re-registers it without the timer.
            if _ml_polling and ml["status"] != "computing" and not ((_drop_reasons_for(str(scan_date), signals_df) or {}).get("status") == "running"):
                st.rerun()

        _render_shortlist_interactive()

        # --- Background detail: score breakdown + sector intelligence -----
        # Below the actionable part (table -> stock -> chart) so the phone
        # view starts with what matters day to day.
        st.divider()
        # --- Score breakdown: one stacked bar per stock, one segment per
        # scoring component - "why is this score what it is" at a glance,
        # without reading the static explanation table below. Uses the
        # exact points score_setup() already awarded (score_breakdown, see
        # strategy.py) - purely a readout, not a recomputation. Older scans
        # saved before this existed have no score_breakdown data, so this
        # section just doesn't render for them rather than showing zeros. --
        _breakdown_df = pd.DataFrame([
            {"Ticker": r["ticker"], **(r["score_breakdown"] or {})}
            for _, r in signals_df.iterrows()
        ])
        _breakdown_cols = [c for c in ("fib", "rsi", "macd", "swing", "sector", "fundamentals") if c in _breakdown_df.columns]
        if _breakdown_cols and _breakdown_df[_breakdown_cols].fillna(0).to_numpy().any():
            st.markdown("### 📊 Score Breakdown by Component")
            if any("v2_place" in (b or {}) for b in signals_df["score_breakdown"]):
                st.caption("This scan used **Score v2** (the trees + surprise model's place among today's "
                           "dips). The bars below are the old Score's points, shown to read each setup - "
                           "they don't add up to Score v2.")
            _breakdown_df = _breakdown_df.merge(
                signals_df[["ticker", "score"]].rename(columns={"ticker": "Ticker"}), on="Ticker"
            ).sort_values("score")
            breakdown_fig = go.Figure()
            for col, label, color in (
                ("fib", "Fibonacci", "#4C78A8"),
                ("rsi", "RSI", "#F58518"),
                ("macd", "MACD", "#54A24B"),
                ("swing", "Swing Potential", "#B279A2"),
                ("sector", "Sector Trend", "#E45756"),
                ("fundamentals", "Bad fundamentals (points off)", "#7F7F7F"),
            ):
                breakdown_fig.add_trace(go.Bar(
                    y=_breakdown_df["Ticker"], x=_breakdown_df.get(col, 0),
                    name=label, orientation="h", marker_color=color,
                ))
            breakdown_fig.update_layout(
                barmode="relative",   # points off (bad fundamentals) drawn left of zero
                height=max(220, 34 * len(_breakdown_df)),
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="Points",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                paper_bgcolor=PLOTLY_PAPER_BG,
                plot_bgcolor=PLOTLY_PLOT_BG,
                font_color=PLOTLY_FONT_COLOR,
            )
            breakdown_fig.update_xaxes(gridcolor=PLOTLY_GRID_COLOR, zerolinecolor=PLOTLY_ZERO_COLOR)
            st.plotly_chart(breakdown_fig, use_container_width=True)
            st.caption(
                "Each bar is one stock's total score, split by how many points "
                "each component contributed - see the expander above for what "
                "each component measures."
            )

        # --- Sector Intelligence: quant data and the AI narrative live in
        # separate tabs so switching to "Quantitative" hides the AI text
        # entirely for anyone who just wants the raw numbers, instead of
        # everything being stacked in one long scroll. --------------------
        st.markdown("### 🧭 Sector Intelligence")
        quant_tab, ai_tab = st.tabs(["📊 Quantitative", "🔮 AI Rotation Call"])

        with quant_tab:
            # --- Sector outlook: last week vs. last month, full scan universe -
            # Unlike the heatmap below (shortlist-only, 10D), this covers every
            # sector that was scanned that day, so a sector with zero qualifying
            # setups still shows up - see strategy.generate_shortlist's
            # sector_trend_df and db_handler.get_sector_trends.
            st.markdown("**Sector outlook — last week vs. last month**")
            full_sector_trend_df = db_handler.get_sector_trends(scan_date)
            if full_sector_trend_df.empty:
                st.caption(
                    "No sector trend history for this date (this panel was added "
                    "after this scan was recorded - re-run a scan to populate it)."
                )
            else:
                week_col = f"Last {config.SECTOR_TREND_WEEK_DAYS} Sessions (~1W)"
                month_col = f"Last {config.SECTOR_TREND_MONTH_DAYS} Sessions (~1M)"
                trend_table_df = (
                    full_sector_trend_df
                    .sort_values("trend_week_pct", ascending=False)
                    .rename(columns={
                        "sector": "Sector",
                        "trend_week_pct": week_col,
                        "trend_month_pct": month_col,
                    })
                )
                trend_table_df[week_col] = (trend_table_df[week_col] * 100).round(2)
                trend_table_df[month_col] = (trend_table_df[month_col] * 100).round(2)
                styled_trend_table = (
                    trend_table_df.style.set_properties(**{
                        "background-color": COLOR_TABLE_BG,
                        "color": COLOR_TABLE_TEXT,
                        "border": f"1px solid {COLOR_TABLE_GRID}",
                    })
                    .map(_style_pct_sign, subset=[week_col, month_col])
                    .format(_pct_sign_glyph, subset=[week_col, month_col])
                )
                st.dataframe(styled_trend_table, use_container_width=True, hide_index=True)
                st.caption(
                    "🟩 positive / 🟥 negative return, sorted by last week's trend "
                    "(strongest first) - averaged across every sector in the full "
                    "scan universe, not just this shortlist."
                )

            # --- Sector trend heatmap -----------------------------------------
            # One cell per sector represented in this shortlist (not the full
            # scan universe) - a quick read on which sectors are rotating in/out
            # of favour, using the same sector_trend_pct fed into Score component 5.
            st.markdown("**Sector trend snapshot**")
            sector_trend_df = (
                signals_df[["sector", "sector_trend_pct"]]
                .drop_duplicates(subset="sector")
                .sort_values("sector_trend_pct", ascending=False)
            )
            sector_names = sector_trend_df["sector"].tolist()
            sector_values = (sector_trend_df["sector_trend_pct"] * 100).round(2).tolist()
            heatmap_fig = go.Figure(data=go.Heatmap(
                z=[sector_values],
                x=sector_names,
                y=[""],
                colorscale="RdYlGn",
                zmid=0,
                # ▲/▼ redundant with the red/green cell color - readable
                # without relying on color alone (colorblind accessibility).
                text=[[f"{'▲' if v > 0 else '▼' if v < 0 else '–'} {v:+.2f}%" for v in sector_values]],
                texttemplate="%{text}",
                hovertemplate="%{x}: %{z:+.2f}%<extra></extra>",
                colorbar=dict(title="%", thickness=12, len=0.7),
            ))
            heatmap_fig.update_layout(
                height=150,
                margin=dict(l=10, r=10, t=10, b=30),
                yaxis=dict(showticklabels=False),
                paper_bgcolor=PLOTLY_PAPER_BG,
                plot_bgcolor=PLOTLY_PLOT_BG,
                font_color=PLOTLY_FONT_COLOR,
            )
            st.plotly_chart(heatmap_fig, use_container_width=True)
            st.caption(
                f"Average {config.SECTOR_TREND_LOOKBACK_DAYS}-day return of all scanned "
                "stocks in each sector represented in this shortlist - green = sector "
                "trending up, red = trending down (see Score component 5 above)."
            )

        with ai_tab:
            sector_outlook_text = db_handler.get_sector_outlook(scan_date)
            if sector_outlook_text:
                st.caption(
                    "Generated once per scan from the trend numbers in the "
                    "Quantitative tab plus recent Nifty/Sensex headlines - a "
                    "directional read, not a guarantee."
                )
                st.markdown(sector_outlook_text)
            else:
                st.caption("No AI sector-rotation call available for this date.")


    if not signals_df.empty:
        _excel_shortlist_df = signals_df.assign(
            reasons=signals_df["reasons"].apply(lambda r: "; ".join(r) if r else "-"),
            score_breakdown=signals_df["score_breakdown"].apply(
                lambda b: ", ".join(f"{k}={v}" for k, v in b.items()) if b else "-"
            ),
        )
        st.download_button(
            "📥 Download Consolidated Excel (Shortlist + Sector Data + AI Commentary)",
            data=_build_consolidated_excel(
                _excel_shortlist_df,
                db_handler.get_sector_trends(scan_date),
                db_handler.get_sector_outlook(scan_date),
                ai_commentary,
            ),
            file_name=f"swingedge_report_{scan_date}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


    with st.expander(
        f"📐 How the score is calculated (max "
        f"{config.SCORE_FIB_KEY_LEVEL + config.SCORE_RSI_EXTREME + config.SCORE_MACD_PROXIMITY + config.SCORE_SWING_POTENTIAL + config.SCORE_SECTOR_TREND})",
        expanded=False,
    ):
        st.markdown(
            f"""
| # | Component | Max points | Awarded when... |
|---|---|---|---|
| 1 | Fibonacci proximity | **{config.SCORE_FIB_KEY_LEVEL}** | Price is within {config.FIB_PROXIMITY_PCT * 100:.0f}% of a **key** level (50% / 61.8%) |
| 1b | (or) | **{config.SCORE_FIB_OTHER_LEVEL}** | ...or within {config.FIB_PROXIMITY_PCT * 100:.0f}% of any other level (0% / 23.6% / 38.2% / 100%) |
| 2 | RSI recovering | **{config.SCORE_RSI_EXTREME}** | RSI(14) < 50 **and** rising vs. the previous session - full points at <= {config.RSI_OVERSOLD}, tapering to 0 as RSI approaches 50. A low-but-still-falling RSI scores 0 (not a confirmed reversal). |
| 3 | MACD confirmed crossover | **{config.SCORE_MACD_PROXIMITY}** | MACD **actually crossed above** Signal within the last {config.MACD_CROSSOVER_LOOKBACK_DAYS} sessions - full points today, tapering as it ages. Merely "converging toward" a crossover that hasn't happened yet scores 0. |
| 4 | Swing potential | **{config.SCORE_SWING_POTENTIAL}** | Blend of room to the recent swing high (primary) and this stock's own median historical up-leg size over the last {config.SWING_LOOKBACK_DAYS} sessions (secondary) - full points at/above a {config.SWING_TARGET_PCT * 100:.1f}% blended figure. Independent of RSI/MACD - asks whether the stock can even deliver a worthwhile move. |
| 5 | Sector trend alignment | **{config.SCORE_SECTOR_TREND}** | Stock's bullish bias is confirmed by its sector's {config.SECTOR_TREND_LOOKBACK_DAYS}-day average return moving >= {config.SECTOR_TREND_THRESHOLD * 100:.1f}% the same direction |
| | **Total (best case)** | **{config.SCORE_FIB_KEY_LEVEL + config.SCORE_RSI_EXTREME + config.SCORE_MACD_PROXIMITY + config.SCORE_SWING_POTENTIAL + config.SCORE_SECTOR_TREND}** | 1 (key level) + 2 + 3 + 4 + 5 |

Volume is shown for context but is **not scored** - a volume spike with no
RSI/MACD signal behind it was letting weak setups qualify on volume alone.
Items 1/1b are mutually exclusive (only the nearest Fib level counts), and
only score when the {config.FIB_LOOKBACK_DAYS}-day low came before the high
(a real pullback). If the high came first the stock has been falling, the
level is overhead resistance rather than support, and it scores 0. Item 5
is intentionally a small/secondary factor - sector trend never decides a
setup on its own, it only adds a bit of conviction when it agrees with the
stock's own signals.
            """
        )


# ---------------------------------------------------------------------------
# Mutual Funds tab: compare funds in a category (returns, expense ratio, exit
# load) and a calculator for which one leaves you with the most money.
# Separate from the stock screen - nothing here touches the stock scoring.
# Data and maths live in mutual_funds.py; only loaded while this tab is open.
# ---------------------------------------------------------------------------
def _mf_category(category):
    """One category's fund data. mutual_funds caches it in-process (prices 6 h, details 24 h)."""
    import mutual_funds
    if mutual_funds.is_loaded(category):
        return mutual_funds.load_category(category)
    n = len(mutual_funds.load_universe().get(category, []))
    with st.spinner(f"Loading {n} {category} funds - takes about 20 seconds the first time, "
                    "then it's instant for the next few hours..."):
        return mutual_funds.load_category(category)


def _fund_card_toggle(key):
    """📱 Card view switch for the fund tabs; starts out matching the Shortlist's card-view choice."""
    if "fund_card_view" not in st.session_state:
        st.session_state["fund_card_view"] = bool(st.session_state.get("shortlist_card_view", False))
    return st.checkbox("📱 Card view (phone-friendly)", key="fund_card_view",
                       help="One card per fund instead of wide tables that scroll sideways.")


def _fund_cards(cards, first=15, more_key=None):
    """
    cards: list of markdown strings, one per card. Shows the first `first`
    and puts the rest behind a "Show all" expander, so a phone isn't a
    mile-long scroll.
    """
    def draw(items):
        for c in items:
            with st.container(border=True):
                st.markdown(c)
    draw(cards[:first])
    if len(cards) > first:
        with st.expander(f"Show all {len(cards)}", expanded=False):
            draw(cards[first:])


def _pct(v, suffix="%", nd=1):
    return "—" if v is None or v != v else f"{v:.{nd}f}{suffix}"


def _mf_best_style(df, higher_better, lower_better, best_from=None):
    """Green-highlights the best value in each listed column (best judged on best_from, default df)."""
    ref = df if best_from is None else best_from

    def col_style(col, best_is_max):
        vals = pd.to_numeric(col, errors="coerce")
        all_vals = pd.to_numeric(ref[col.name], errors="coerce")
        if all_vals.notna().sum() < 2:
            return [""] * len(col)
        best = all_vals.max() if best_is_max else all_vals.min()
        return ["background-color: rgba(46,160,67,0.22); font-weight: 600" if v == best else "" for v in vals]

    sty = df.style
    for c in higher_better:
        if c in df:
            sty = sty.apply(lambda col: col_style(col, True), subset=[c])
    for c in lower_better:
        if c in df:
            sty = sty.apply(lambda col: col_style(col, False), subset=[c])
    return sty


if active_tab == TAB_MF:
    with tab_mf:
        import mutual_funds

        mutual_funds.warm_up()  # load the other categories in the background
        st.subheader("💰 Mutual Funds & Liquid Funds")
        st.caption(
            "Every direct-plan, growth-option fund in each category, from AMFI's official daily list, "
            "biggest funds first. Returns are worked out from the daily NAVs (via mfapi.in); expense "
            "ratios and fund size come from Kuvera's data. Exit loads were checked by hand for the most "
            f"popular funds ({config.MF_EXIT_LOADS_CHECKED}); others show the category's usual load, marked "
            "\"~ … (typical)\" - check the fund's page before relying on it. Separate from the stock "
            "screen - nothing here changes the Shortlist."
        )

        _cards = _fund_card_toggle("mf")
        _mf_kind = st.segmented_control(
            "Fund type", ["📈 Mutual funds", "💧 Liquid funds"], default="📈 Mutual funds",
            key="mf_kind", label_visibility="collapsed",
        ) or "📈 Mutual funds"
        _is_liquid = _mf_kind.startswith("💧")
        if _is_liquid:
            _mf_cat = config.LIQUID_CATEGORY
            st.caption(
                "Liquid funds park money for days to months - very low risk, returns close to "
                "short-term interest rates. All of them carry the same tiny SEBI exit load for the "
                "first 6 days only."
            )
        else:
            _uni = mutual_funds.load_universe()
            _equity_cats = [c for c in mutual_funds.categories() if c != config.LIQUID_CATEGORY]
            _mf_cat = st.selectbox("Category", _equity_cats, key="mf_category",
                                   format_func=lambda c: f"{c} ({len(_uni.get(c, []))} funds)")

        _mf_df = _mf_category(_mf_cat)
        _windows = mutual_funds.LIQUID_WINDOWS if _is_liquid else mutual_funds.EQUITY_WINDOWS
        _ret_cols = [w[0] for w in _windows]

        # --- Comparison table --------------------------------------------------
        st.markdown(f"#### {_mf_cat}: side-by-side ({len(_mf_df)} funds)")
        _view = _mf_df[["Fund", "Size ₹ Cr"] + _ret_cols + ["Expense ratio %", "Exit load", "NAV date"]].copy()
        _view = _view.rename(columns={c: f"{c} %" for c in _ret_cols})
        _pct_cols = [f"{c} %" for c in _ret_cols]
        _find = st.text_input("🔍 Find a fund", key=f"mf_find_{_mf_cat}", placeholder="e.g. Parag Parikh",
                              label_visibility="collapsed")
        # Best-in-column is judged on the whole category; the search only narrows the rows shown.
        _shown = _view[_view["Fund"].str.contains(_find, case=False, regex=False)] if _find else _view
        _styled = _mf_best_style(_shown, higher_better=_pct_cols, lower_better=["Expense ratio %"], best_from=_view)
        _styled = _styled.format({**{c: "{:.2f}" for c in _pct_cols + ["Expense ratio %"]}, "Size ₹ Cr": "{:,.0f}"},
                                 na_rep="—")
        if _cards:
            _bests = {c: (pd.to_numeric(_view[c], errors="coerce").max()) for c in _pct_cols}
            _best_er = pd.to_numeric(_view["Expense ratio %"], errors="coerce").min()
            _cl = []
            for _, r in _shown.iterrows():
                _rets = " · ".join(
                    f"{c.replace(' %', '')} **{_pct(r[c])}**" + (" 🏆" if r[c] == r[c] and r[c] == _bests[c] else "")
                    for c in _pct_cols[-3:])
                _er = r["Expense ratio %"]
                _cl.append(
                    f"**{r['Fund']}**" + (f" · ₹{r['Size ₹ Cr']:,.0f} Cr" if r["Size ₹ Cr"] == r["Size ₹ Cr"] else "")
                    + f"  \n{_rets}  \nExpense ratio **{_pct(_er, nd=2)}**" + (" 🏆" if _er == _best_er else "")
                    + f" · Exit load: {r['Exit load']}")
            _fund_cards(_cl)
        else:
            st.dataframe(_styled, hide_index=True, use_container_width=True,
                         height=min(38 + 35 * max(len(_shown), 1), 460))
        st.caption("Size = money the fund manages (₹ crore) - a rough guide to how widely held it is.")
        _long_col = "1Y %" if _is_liquid else ("5Y CAGR %" if _view["5Y CAGR %"].notna().any() else "3Y CAGR %")
        _top = _view.dropna(subset=[_long_col]).sort_values(_long_col, ascending=False).head(1)
        if not _top.empty:
            st.caption(
                f"🟩 green = best in that column. Best over the longest period shown ({_long_col.replace(' %', '')}): "
                f"**{_top['Fund'].iloc[0]}** at {_top[_long_col].iloc[0]:.2f}% a year. "
                + ("Liquid-fund short-period returns are scaled to a yearly rate, the usual way they're quoted. "
                   if _is_liquid else "CAGR = average yearly growth. ")
                + "Past returns already have the expense ratio taken out (it's charged inside the NAV)."
            )
        _er_dates = sorted({d for d in _mf_df.get("_er_date", pd.Series(dtype=object)).dropna()})
        if _er_dates:
            st.caption(f"Expense ratios as of {_er_dates[-1]}.")

        # --- Calculator ----------------------------------------------------------
        st.markdown("#### 🧮 Calculator: which fund leaves you with the most money?")
        _c1, _c2, _c3 = st.columns(3)
        with _c1:
            _mode = st.radio("How you invest", ["Lump sum", "Monthly SIP"], horizontal=True, key="mf_mode",
                             disabled=_is_liquid) if not _is_liquid else "Lump sum"
            if _is_liquid:
                st.caption("Liquid funds: one-time amount.")
        _sip = _mode == "Monthly SIP"
        with _c2:
            _amount = st.number_input(
                "Monthly amount (₹)" if _sip else "Amount (₹)", min_value=500,
                value=10000 if _sip else (100000 if not _is_liquid else 200000), step=500, key=f"mf_amount_{_sip}",
            )
        with _c3:
            if _is_liquid:
                _days = int(st.number_input("Keep it for (days)", min_value=1, max_value=730, value=30, key="mf_days_liq"))
                _months = None
            elif _sip:
                _months = int(st.number_input("For how many months", min_value=1, max_value=360, value=36,
                                              key="mf_months_sip"))
                _days = round(_months * 365 / 12)
            else:
                _unit = st.radio("Period in", ["Years", "Months"], horizontal=True, key="mf_unit")
                if _unit == "Years":
                    _yrs = st.number_input("Hold for (years)", min_value=0.25, max_value=30.0, value=3.0,
                                           step=0.25, key="mf_years")
                    _days = round(_yrs * 365)
                else:
                    _mths = st.number_input("Hold for (months)", min_value=1, max_value=360, value=12, key="mf_months")
                    _days = round(_mths * 365 / 12)
                _months = None

        _res = mutual_funds.calculate(_mf_df, _mf_cat, float(_amount), _days, sip=_sip, months=_months)
        _ok = _res[_res["Status"] == "OK"] if "Status" in _res else _res.iloc[0:0]
        if _ok.empty:
            st.info("None of these funds can be sold within that period (lock-in) or they lack enough history. "
                    "Try a longer period.")
        else:
            _b = _ok.iloc[0]
            _second = _ok.iloc[1] if len(_ok) > 1 else None
            st.success(
                f"🏆 **{_b['Fund']}**: put in ₹{_b['Invested ₹']:,.0f}, you'd get about **₹{_b['You get ₹']:,.0f}** "
                f"(gain ₹{_b['Gain ₹']:,.0f}, {_b['Gain %']:+.1f}%) after exit load."
                + (f" That's ₹{_b['You get ₹'] - _second['You get ₹']:,.0f} more than the next best, "
                   f"{_second['Fund']}." if _second is not None else "")
            )
            _show = _res.copy()
            _show.insert(0, "#", range(1, len(_show) + 1))
            _money = [c for c in ("Invested ₹", "Value before exit load ₹", "Exit load ₹", "You get ₹", "Gain ₹")
                      if c in _show]
            _cols = ["#", "Fund"] + _money + [c for c in ("Gain %", "Yearly return used %", "Based on", "Status")
                                              if c in _show]
            if _cards:
                _fund_cards([
                    (f"**#{r['#']} {r['Fund']}**  \nYou get **₹{r['You get ₹']:,.0f}** (gain ₹{r['Gain ₹']:,.0f}, "
                     f"{r['Gain %']:+.1f}%) · exit load ₹{r['Exit load ₹']:,.0f}  \n"
                     f"Uses {r['Yearly return used %']:.2f}% a year ({r['Based on']})")
                    if r.get("Status") == "OK" else f"**#{r['#']} {r['Fund']}**  \n{r['Status']}"
                    for _, r in _show.iterrows()], first=10)
            else:
                st.dataframe(
                    _show[_cols].style.format({**{c: "₹{:,.0f}" for c in _money},
                                               "Gain %": "{:+.1f}%", "Yearly return used %": "{:.2f}%"}, na_rep="—"),
                    hide_index=True, use_container_width=True,
                )
        with st.expander("ℹ️ How the calculator works", expanded=False):
            st.markdown(
                "- **Projection:** each fund's own past yearly return, carried forward. For 3 years or more "
                "it uses the 5-year average (or 3-year if the fund is younger); for shorter holds, the "
                "3-year average; liquid funds use their last year. **Past returns don't guarantee future "
                "returns** - treat it as a comparison, not a promise.\n"
                "- **Expense ratio** is already inside those returns (it's taken out of the NAV daily), so "
                "it isn't subtracted twice. A lower one helps every year.\n"
                "- **Exit load** is charged on the value of units sold inside the load period. For a SIP, "
                "each month's instalment has its own holding period, so the recent ones may still pay it.\n"
                "- **ELSS** funds have a 3-year lock-in per instalment, so they show as locked for shorter "
                "periods.\n"
                "- **Not included:** tax on your gains and stamp duty on purchases - both reduce what you "
                "actually keep, and tax depends on how long you hold and your income."
            )


# ---------------------------------------------------------------------------
# Portfolio Analyzer tab: the person enters the mutual funds they hold; a
# rule-based check (mf_portfolio.py) shows their mix vs a target, weak or
# costly funds, where the next money should go and a course of action. An
# optional AI write-up explains it in plain words. Separate from the stock
# screen - nothing here touches the stock scoring.
# ---------------------------------------------------------------------------
def _mf_categories_for(cats):
    """Fund data for several categories, loading the missing ones a few at a time."""
    import mutual_funds
    from concurrent.futures import ThreadPoolExecutor
    missing = [c for c in cats if not mutual_funds.is_loaded(c)]
    if missing:
        with st.spinner(f"Loading fund data for {len(missing)} categories ({', '.join(missing)}) - up to a "
                        "minute the first time, then instant for the next few hours..."):
            with ThreadPoolExecutor(max_workers=3) as ex:
                list(ex.map(mutual_funds.load_category, missing))
    return {c: mutual_funds.load_category(c) for c in cats}


PF_PROFILES = {"Safe": "🛡️ Safe", "Balanced": "⚖️ Balanced", "Aggressive": "🚀 Aggressive"}

if active_tab == TAB_TRADES:
    with tab_trades:
        import my_trades
        my_trades.render(user_email, signals_df, scan_date)

if active_tab == TAB_PORTFOLIO:
    with tab_portfolio:
        import mf_portfolio
        import mutual_funds
        from ai_analyst import get_portfolio_review

        mutual_funds.warm_up()  # load every category in the background
        st.subheader("🧭 Portfolio Analyzer (mutual funds)")
        st.caption(
            "Enter the mutual funds you hold and today's value of each. You get how your money is spread "
            "against a target mix, which funds lag or cost too much, where your next investment should go, "
            "and a step-by-step course of action. A rule-based guide using past returns - not advice from a "
            "SEBI-registered adviser."
        )

        _cards = _fund_card_toggle("pf")
        _fund_opts = mf_portfolio.fund_options()
        # Load the saved portfolio once per session.
        if "pf_holdings" not in st.session_state:
            _saved = db_handler.get_mf_portfolio(user_email) or {}
            _rows = [h for h in _saved.get("holdings", []) if h.get("label") in _fund_opts]
            st.session_state["pf_holdings"] = pd.DataFrame(
                _rows or [], columns=["label", "value"]).rename(columns={"label": "Fund", "value": "Current value ₹"})
            _set = _saved.get("settings", {})
            st.session_state.setdefault("pf_profile", _set.get("profile", "Balanced"))
            st.session_state.setdefault("pf_years", int(_set.get("years", 5)))
            st.session_state.setdefault("pf_tax", bool(_set.get("tax", False)))
            st.session_state.setdefault("pf_mode", _set.get("mode", "Monthly SIP"))
            st.session_state.setdefault("pf_amount", int(_set.get("amount", 10000)))
            st.session_state["pf_saved_at"] = _saved.get("saved_at")

        # --- 1. Holdings ---------------------------------------------------------
        st.markdown("#### 1. Your funds")
        st.caption("Add a row per fund (➕ at the bottom of the table). Not on our list? Pick "
                   "\"Other <category> fund\" so it still counts in your mix.")
        _edited = st.data_editor(
            st.session_state["pf_holdings"], key="pf_editor", num_rows="dynamic", hide_index=True,
            use_container_width=True,
            column_config={
                "Fund": st.column_config.SelectboxColumn("Fund", options=list(_fund_opts), required=True, width="large"),
                "Current value ₹": st.column_config.NumberColumn("Current value ₹", min_value=0, step=1000,
                                                                format="₹%d", required=True),
            },
        )

        # --- 2. Goal and next investment ------------------------------------------
        st.markdown("#### 2. Your goal and next investment")
        _g1, _g2, _g3 = st.columns([1.3, 1, 1.4])
        with _g1:
            _profile = st.segmented_control(
                "How much ups and downs can you live with?", list(PF_PROFILES),
                format_func=lambda k: PF_PROFILES[k], key="pf_profile") or "Balanced"
            _tax = st.checkbox("I want to save tax under 80C (old tax regime)", key="pf_tax",
                               help="Uses an ELSS fund for the flexi part. ELSS locks each purchase for 3 years.")
        with _g2:
            _years = int(st.number_input("When will you need this money? (years from now)", min_value=0,
                                         max_value=40, step=1, key="pf_years"))
        with _g3:
            _mode = st.radio("Next investment", ["Monthly SIP", "One-time"], horizontal=True, key="pf_mode")
            _amount = float(st.number_input("Monthly SIP amount (₹)" if _mode == "Monthly SIP" else "One-time amount (₹)",
                                            min_value=0, step=500, key="pf_amount"))
        _sip = _mode == "Monthly SIP"

        _holdings = [{"label": r["Fund"], "value": float(r["Current value ₹"] or 0)}
                     for _, r in _edited.iterrows()
                     if isinstance(r.get("Fund"), str) and pd.notna(r.get("Current value ₹"))]

        _sv1, _sv2 = st.columns([1, 3])
        with _sv1:
            if st.button("💾 Save my portfolio", use_container_width=True):
                try:
                    _when = db_handler.save_mf_portfolio(user_email, {
                        "holdings": _holdings,
                        "settings": {"profile": _profile, "years": _years, "tax": _tax, "mode": _mode,
                                     "amount": _amount}})
                    st.session_state["pf_saved_at"] = _when
                    st.session_state["pf_holdings"] = _edited
                except Exception as e:
                    st.error(f"Couldn't save: {e}")
        with _sv2:
            if st.session_state.get("pf_saved_at"):
                st.caption(f"Saved {st.session_state['pf_saved_at']}. It reloads next time you open this tab.")

        if not _holdings and _amount <= 0:
            st.info("Add your funds above (or just enter an amount to invest) to see the check-up.")
        else:
            _frames = _mf_categories_for(mf_portfolio.needed_categories(_holdings, _tax))
            _res = mf_portfolio.analyze(_holdings, _frames, _profile, _years, _amount, _sip, _tax)
            _stt = _res["stats"]
            # What the funds actually own (monthly disclosures) - overlap warnings join the course of action.
            import mf_holdings
            _ov = None
            if sum(1 for r in _res["holdings"] if r["_code"] is not None) >= 1:
                with st.spinner("Looking inside your funds..."):
                    _ov = mf_holdings.analyze(_res["holdings"])
                _res["actions"] = _res["actions"] + _ov["actions"]

            # --- 3. Check-up ----------------------------------------------------------
            st.markdown("#### 3. Check-up")
            if _res["total"]:
                _stat_tiles([
                    ("Portfolio value", f"₹{_res['total']:,.0f}", f"{_stt['Funds held']} funds"),
                    ("In equity funds", f"{_stt['Equity %']:.0f}%", "rest in liquid"),
                    ("Avg expense ratio", "—" if _stt["Weighted expense ratio %"] is None
                     else f"{_stt['Weighted expense ratio %']:.2f}%", "weighted by value"),
                    ("Yearly fees", f"₹{_stt['Yearly cost ₹']:,.0f}", "already inside the NAV"),
                    ("Avg past return", "—" if _stt["Weighted yearly return %"] is None
                     else f"{_stt['Weighted yearly return %']:.1f}%/yr", "listed funds only"),
                ])
                _bk = pd.DataFrame(_res["buckets"])
                _fig = go.Figure([
                    go.Bar(name="Now", y=_bk["Bucket"], x=_bk["Now %"], orientation="h",
                           text=[f"{v:.0f}%" for v in _bk["Now %"]], textposition="outside"),
                    go.Bar(name="Target", y=_bk["Bucket"], x=_bk["Target %"], orientation="h",
                           text=[f"{v}%" for v in _bk["Target %"]], textposition="outside", opacity=0.55),
                ])
                _fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=30, t=30, b=10),
                                   title=f"Your mix vs target ({_res['target_note']})",
                                   yaxis=dict(autorange="reversed"), xaxis=dict(ticksuffix="%"),
                                   legend=dict(orientation="h", y=-0.15))
                st.plotly_chart(_fig, use_container_width=True)

                _hv = pd.DataFrame([{
                    "Fund": r["Fund"], "Category": r["Category"], "Value ₹": r["Value ₹"], "Share %": r["Share %"],
                    "Check": "⚠️ " + "; ".join(r["flags"]) if r["flags"]
                    else (f"ℹ️ {r['note']}" if r.get("note")
                          else ("✅ fine" if r["_code"] is not None else "— not on our list, mix only")),
                    "Past yearly return %": r.get("Yearly return %"), "Best in category %": r.get("Best in category %"),
                    "Expense ratio %": r.get("Expense ratio %"),
                } for r in _res["holdings"]])
                for _c in ("Past yearly return %", "Best in category %", "Expense ratio %"):
                    # As text, so funds not on our list show "—" rather than "None".
                    _hv[_c] = [("—" if v is None or v != v else f"{v:.2f}") for v in _hv[_c]]
                if _cards:
                    _fund_cards([
                        f"**{r['Fund']}** · {r['Category']}  \n₹{r['Value ₹']:,.0f} ({r['Share %']:.1f}% of your money)"
                        f"  \n{r['Check']}"
                        + (f"  \nPast return {r['Past yearly return %']}%/yr vs best {r['Best in category %']}%"
                           f" · expense ratio {r['Expense ratio %']}%" if r["Past yearly return %"] != "—" else "")
                        for _, r in _hv.iterrows()])
                else:
                    st.dataframe(_hv.style.format({"Value ₹": "₹{:,.0f}", "Share %": "{:.1f}"}),
                                 hide_index=True, use_container_width=True)
                st.caption("Past yearly return = 5-year average growth (3-year in categories with few 5-year-old "
                           "funds; liquid funds 1-year). \"Best in category\" counts only established funds "
                           f"(₹{mf_portfolio.MIN_SIZE_CR:,} Cr+ in size, ₹{mf_portfolio.MIN_SIZE_CR_LIQUID:,} Cr+ for liquid). "
                           "⚠️ lagging = 2%+ a year behind that best; costly = expense ratio 0.30%+ above the cheapest.")

                # --- Overlap and look-through -------------------------------------------------
                if _ov and (_ov["pairs"] or _ov["exposure"]):
                    st.markdown("##### 🔗 What your funds actually own")
                    if _ov["pairs"]:
                        _pv = pd.DataFrame(_ov["pairs"])
                        _pv.insert(2, "Verdict", ["🔴 mostly the same" if v >= mf_holdings.HIGH_OVERLAP_PCT
                                                  else ("🟡 some overlap" if v >= mf_holdings.SOME_OVERLAP_PCT
                                                        else "🟢 different") for v in _pv["Overlap %"]])
                        if _cards:
                            _fund_cards([f"{r['Verdict']} **{r['Overlap %']:.0f}%**  \n{r['Fund A']} ↔ {r['Fund B']}"
                                         f"  \n{r['Shared companies']} shared, e.g. {r['Biggest shared']}"
                                         for _, r in _pv.iterrows()], first=6)
                        else:
                            st.dataframe(_pv.style.format({"Overlap %": "{:.0f}%"}), hide_index=True,
                                         use_container_width=True)
                        st.caption("Overlap = how much of the two funds' money sits in the same companies "
                                   f"(0% = nothing shared, 100% = identical). {mf_holdings.HIGH_OVERLAP_PCT}%+ means "
                                   "owning both adds little spread.")
                    if _ov["exposure"]:
                        _ev = pd.DataFrame(_ov["exposure"])[["Company", "₹ in it", "% of portfolio", "Funds", "Through"]]
                        st.markdown("**Where your money really goes** - the biggest companies across all your funds:")
                        if _cards:
                            st.markdown("\n".join(
                                f"{i}. **{r['Company']}** - ₹{r['₹ in it']:,.0f} ({r['% of portfolio']:.1f}%), "
                                f"via {r['Funds']} fund{'s' if r['Funds'] > 1 else ''}"
                                for i, (_, r) in enumerate(_ev.head(10).iterrows(), 1)))
                        else:
                            st.dataframe(_ev.head(10).style.format({"₹ in it": "₹{:,.0f}", "% of portfolio": "{:.1f}%"}),
                                         hide_index=True, use_container_width=True)
                    _months = sorted(set(_ov["months"].values()))
                    st.caption(f"{mf_holdings.CREDIT}. Holdings as of {', '.join(_months)}"
                               + (f". Not covered: {', '.join(_ov['missing'])}." if _ov["missing"] else "."))

            # --- 4. What to invest in next ---------------------------------------------
            st.markdown("#### 4. What to invest in next")
            if _res["plan"]:
                _pl = pd.DataFrame(_res["plan"])
                st.success(
                    f"Your next {'monthly SIP' if _sip else 'investment'} of **₹{_amount:,.0f}**: "
                    + ", ".join(f"**₹{p['Amount ₹']:,.0f}** → {p['Fund']}" for p in _res["plan"]) + "."
                )
                if _cards:
                    _fund_cards([f"**₹{r['Amount ₹']:,.0f} → {r['Fund']}**  \n{r['Bucket']} · {r['Why']}"
                                 for _, r in _pl.iterrows()])
                else:
                    st.dataframe(_pl[["Fund", "Amount ₹", "Bucket", "Why"]].style.format({"Amount ₹": "₹{:,.0f}"}),
                                 hide_index=True, use_container_width=True)
                st.caption("Money goes first to the parts of your mix furthest below target, so you rebalance by "
                           "adding - no selling needed. A fund you already hold is reused when it's doing fine.")
            else:
                st.caption("Enter an amount in step 2 to see where it should go.")

            # --- 5. Course of action ---------------------------------------------------
            st.markdown("#### 5. Course of action")
            st.markdown("\n".join(f"{i}. {a}" for i, a in enumerate(_res["actions"], 1)))

            # --- 6. AI review ------------------------------------------------------------
            st.markdown("#### 🤖 AI review")
            _summary = mf_portfolio.summary_text(_res, _profile, _years, _amount, _sip, _tax)
            _ai_key = hash(_summary)
            if st.button("Explain my check-up in plain words", key="pf_ai_btn"):
                with st.spinner("Writing your review..."):
                    st.session_state["pf_ai"] = (_ai_key, get_portfolio_review(_summary))
            _ai = st.session_state.get("pf_ai")
            if _ai and _ai[0] == _ai_key:
                st.markdown(_ai[1])
            elif _ai:
                st.caption("Your inputs changed since the last review - press the button again for an updated one.")
            else:
                st.caption("The AI explains the check-up above in plain words; it doesn't change the plan.")

            with st.expander("ℹ️ How the check-up works", expanded=False):
                st.markdown(
                    "- **Five parts of a mix:** Liquid (safety money), Large cap (core: large-cap and Nifty 50 "
                    "index funds), Flexi / ELSS, Mid cap, Small cap.\n"
                    "- **Target mix** for money kept 3+ years: Safe 20/45/25/10/0, Balanced 10/35/25/18/12, "
                    "Aggressive 5/25/25/25/20 (% in the order above). Needed within a year: all liquid. "
                    "Within 3 years: 50% liquid, 35% large cap, 15% flexi.\n"
                    "- **Next money** is split by how far each part is below its target. Pieces under ₹500 "
                    "are folded into the biggest piece.\n"
                    "- **Fund picks** come from every direct-plan fund in AMFI's list, but only established "
                    "ones: ₹1,000 Cr+ in size (₹5,000 Cr+ for liquid) with a 5-year record (3-year in categories "
                    "where few funds are that old). Highest past yearly return wins, then the lower expense ratio.\n"
                    "- **Not included:** tax on gains, your other savings (FDs, PF, stocks), and exit loads on "
                    "money you might move - the course of action says when to check those."
                )


# ---------------------------------------------------------------------------
# Tab 4: Custom Analysis - on-demand AI Entry/Stop-Loss/Take-Profit write-up
# for any stocks picked from the scan universe, not just the daily shortlist.
# ---------------------------------------------------------------------------
if can_use_admin_tools:
    with tab_custom:
        st.subheader("🎯 Custom Stock Analysis")
        st.write(
            f"Get an AI-generated Entry / Stop-Loss / Take-Profit write-up for any "
            f"{config.CUSTOM_ANALYSIS_MIN_TICKERS}–{config.AI_TOP_PICKS_COUNT} stocks "
            "from the scan universe — useful for setups outside the daily shortlist. "
            f"Select at least {config.CUSTOM_ANALYSIS_MIN_TICKERS} stocks to run an analysis."
        )

        custom_selection = st.multiselect(
            "Select stocks to analyze",
            options=sorted(config.SCAN_CANDIDATES),
            max_selections=config.AI_TOP_PICKS_COUNT,
            key="custom_analysis_tickers",
        )

        n_selected = len(custom_selection)
        if n_selected < config.CUSTOM_ANALYSIS_MIN_TICKERS:
            st.info(
                f"Select at least {config.CUSTOM_ANALYSIS_MIN_TICKERS} stocks "
                f"({n_selected} selected so far)."
            )
        elif st.button("🤖 Get AI Analysis", type="primary", key="run_custom_analysis"):
            st.session_state["_pending_active_tab"] = st.session_state.get("active_tab")
            st.session_state["custom_analysis_in_progress"] = True
            st.session_state["custom_analysis_request"] = custom_selection
            st.rerun()

        if "custom_analysis_error" in st.session_state:
            st.error(st.session_state.pop("custom_analysis_error"))

        past_analyses = (
            db_handler.get_available_custom_analyses()
            if active_tab == TAB_CUSTOM else []
        )
        if past_analyses:
            _history_search = st.text_input(
                "🔍 Search past analyses by ticker",
                key="custom_history_search",
                placeholder="e.g. RELIANCE",
                label_visibility="collapsed",
            ).strip().upper()

            _filtered_analyses = [
                (aid, ts, tickers) for aid, ts, tickers in past_analyses
                if not _history_search or any(_history_search in t.upper() for t in tickers)
            ]

            if not _filtered_analyses:
                st.info("No past analyses match that ticker.")
            else:
                _analysis_labels = {}
                for _aid, _ts, _tickers in _filtered_analyses:
                    _names = ", ".join(t.replace(".NS", "") for t in _tickers[:4])
                    _suffix = f" +{len(_tickers) - 4} more" if len(_tickers) > 4 else ""
                    _analysis_labels[_aid] = f"{_ts} — {_names}{_suffix}"

                _sel_col, _del_col = st.columns([8, 1])
                with _sel_col:
                    selected_analysis_id = st.selectbox(
                        "Viewing analysis from:",
                        [a[0] for a in _filtered_analyses],
                        format_func=lambda a_id: _analysis_labels.get(a_id, str(a_id)),
                        key="custom_analysis_select",
                    )
                with _del_col:
                    st.markdown("<div style='padding-top:28px'>", unsafe_allow_html=True)
                    if st.button("🗑️ Delete", key="delete_custom_analysis", help="Delete this analysis"):
                        try:
                            db_handler.delete_custom_analysis(selected_analysis_id)
                            st.session_state.pop("custom_analysis_select", None)
                            st.rerun()
                        except Exception:
                            st.error("Could not delete — please try again.")
                    st.markdown("</div>", unsafe_allow_html=True)

                _shimmer_html = """
                    <div style="padding:4px 0">
                        <div class="shimmer-line" style="height:18px;width:45%;"></div>
                        <div class="shimmer-line" style="height:13px;width:100%;"></div>
                        <div class="shimmer-line" style="height:13px;width:96%;"></div>
                        <div class="shimmer-line" style="height:13px;width:89%;"></div>
                        <div class="shimmer-line" style="height:13px;width:93%;"></div>
                        <div class="shimmer-line" style="height:13px;width:72%;"></div>
                        <div class="shimmer-line" style="height:13px;width:98%;"></div>
                        <div class="shimmer-line" style="height:13px;width:81%;"></div>
                    </div>
                """
                _result_area = st.empty()
                _result_area.markdown(_shimmer_html, unsafe_allow_html=True)
                try:
                    result = db_handler.get_custom_analysis_by_id(selected_analysis_id)
                    if result:
                        result_tickers, result_df, result_commentary = result
                        with _result_area.container():
                            st.markdown(f"**Results for:** {', '.join(result_tickers)}")
                            st.markdown(result_commentary if result_commentary else "_No commentary available._")
                    else:
                        _result_area.empty()
                except Exception:
                    _result_area.empty()
                    st.error("Could not load analysis — please try again.")

# ---------------------------------------------------------------------------
# Tab: ML Predictions - experimental. Shows the latest offline backtest
# results from ml/backfill.py (real-data AUC + feature importance), read
# from the *_diagnostics.json files ml.train.train_and_save_model() saves
# next to each model. This tab is read-only and display-only: nothing here
# feeds the live Shortlist tab - that still runs entirely on the rule-based
# score in strategy.py. It exists so ML experiments are visible without
# re-running python -m ml.backfill from a terminal each time.
# ---------------------------------------------------------------------------
if can_use_admin_tools and ML_PREDICTIONS_TAB_ENABLED:
    with tab_ml:
        st.subheader("🤖 ML Predictions (experimental)")
        st.caption(
            "Offline research only — not wired into the live Shortlist. Run "
            "`python -m ml.backfill` to (re)train and refresh these numbers."
        )

        # Verdict card from the live forward-tracking log (shadow_picks).
        # Only computed while this tab is open: it downloads prices (cached 1h).
        if active_tab == TAB_ML:
            _vs, _vd = _load_shadow_report()
            _render_ml_verdict_card(_vd if _vd is not None else pd.DataFrame())

        with st.expander("🧪 Shadow tracking: live score vs the alternatives (fresh data)", expanded=False):
            st.caption(
                "Every full scan records six top-15 lists. Only the first one is "
                "shown on the Shortlist; the others are recorded in the background "
                "so they can be compared on new data. 1) Live score (the app today). "
                "2) Live 70% + ML-2 30%. 3) Live 50% + ML-2 50%. ML-2 ranks only "
                "stocks at least 5% below their 90-day high. 4) Percentile scoring. "
                "5) and 6) The new dip rankings (weighted, and trees + earnings surprise; Dec 2026, "
                "trained on 10 years of data; see ml/dip_rank.py). "
                "Rules match the backtest: buy at the next day's open, sell at +8% "
                "(+7.55% after charges), otherwise close after 63 trading days. One "
                "scan per week is counted. 'Finished' trades are those whose full "
                "63-day window has passed, so every outcome in them is final."
            )
            if st.button("Load shadow-tracking results", key="load_shadow_report"):
                st.session_state["show_shadow_report"] = True
            if st.session_state.get("show_shadow_report"):
                _shadow_summary, _shadow_detail = _load_shadow_report()
                if _shadow_summary.empty:
                    st.info("Nothing recorded yet. Picks are logged after each full scan.")
                else:
                    st.dataframe(_shadow_summary, hide_index=True, use_container_width=True)
                    st.caption(
                        "Early on, 'so far' numbers favour quick winners because "
                        "losers take up to 63 trading days to finish. Judge on the "
                        "'finished' columns once there are a few months of them."
                    )

        _diagnostics_files = sorted(
            glob.glob("ml/models/*_diagnostics.json"), key=lambda p: p, reverse=True,
        ) if active_tab == TAB_ML else []

        if not _diagnostics_files:
            st.info(
                "No trained model found yet. Run `python -m ml.backfill` from the "
                "project root to train one and populate this tab."
            )
        else:
            _labels = [os.path.basename(p).replace("_diagnostics.json", "") for p in _diagnostics_files]
            _choice_idx = st.selectbox(
                "Model run", options=range(len(_diagnostics_files)),
                format_func=lambda i: _labels[i], key="ml_diag_choice",
            )
            from ml.train import load_diagnostics
            _diag = load_diagnostics(_diagnostics_files[_choice_idx].replace("_diagnostics.json", ".joblib"))

            if _diag is None:
                st.warning("Could not load diagnostics for this model.")
            else:
                mean_auc = _diag.get("mean_auc")

                with st.expander("🔧 Model diagnostics (technical)", expanded=False):
                    m1, m2, m3, m4, m5 = st.columns(5)
                    baseline_auc = _diag.get("baseline_mean_auc")
                    m1.metric("Mean OOF AUC", f"{mean_auc:.3f}" if mean_auc is not None else "—")
                    m2.metric(
                        "vs. logistic baseline", f"{baseline_auc:.3f}" if baseline_auc is not None else "—",
                        help="A plain logistic regression on the same features - if XGBoost isn't clearing this by much, the ceiling is the features, not the model.",
                    )
                    m3.metric("Labeled rows", f"{_diag['n_rows']:,}")
                    m4.metric("Tickers", _diag.get("n_tickers") or "—")
                    m5.metric("Positive rate", f"{_diag['positive_rate']:.1%}")

                    st.write(
                        f"**Label:** {_diag.get('label_kind', 'absolute')} · "
                        f"**Range:** {_diag['date_range'][0]} → {_diag['date_range'][1]} · "
                        f"**Trained:** {_diag['trained_at'][:19].replace('T', ' ')} UTC"
                    )

                    if mean_auc is not None and 0.48 <= mean_auc <= 0.52:
                        st.warning(
                            "Mean AUC is essentially 0.50 (coin-flip) - this feature/label "
                            "combination shows no detectable predictive edge on this data."
                        )

                    st.markdown("**Per-fold AUC** (chronological, purged)")
                    fold_aucs = _diag.get("fold_aucs") or []
                    if fold_aucs:
                        st.dataframe(
                            pd.DataFrame({
                                "fold": range(1, len(fold_aucs) + 1),
                                "auc": [round(a, 4) for a in fold_aucs],
                            }).set_index("fold"),
                            use_container_width=True,
                        )

                    st.markdown("**Feature importance** (final model, most relied-on first)")
                    importance = _diag.get("feature_importance") or {}
                    if importance:
                        imp_series = pd.Series(importance).sort_values(ascending=False)
                        st.bar_chart(imp_series)

                st.markdown("---")
                st.markdown("### 📈 Stock Predictions — today's shortlist")
                st.caption(
                    "Scores only the stocks already shortlisted by the rule-based engine "
                    "(Shortlist tab) - not the full scan universe."
                )

                _selected_model_path = _diagnostics_files[_choice_idx].replace("_diagnostics.json", ".joblib")
                _shortlist_tickers = signals_df["ticker"].tolist() if signals_df is not None and not signals_df.empty else []

                if not _shortlist_tickers:
                    st.info("No rule-based shortlist for the selected date yet.")
                elif not os.path.exists(_selected_model_path):
                    st.warning(
                        f"Model file not found at `{_selected_model_path}` "
                        "(diagnostics exist but the .joblib wasn't committed/retained)."
                    )
                else:
                    _scored = _score_shortlist_ml(_shortlist_tickers, _selected_model_path)
                    if _scored.empty:
                        st.info("Could not score today's shortlist - see terminal/console for details.")
                    elif _scored["signal_tier"].isna().all():
                        st.warning(
                            "This model run predates empirical calibration - re-run "
                            "`python -m ml.backfill` (or the equivalent training driver) "
                            "for this model to populate historical win rates."
                        )
                    else:
                        _tier_style = {
                            "strong": ("🟢 Strong relative signal", st.success),
                            "moderate": ("🔵 Moderate relative signal", st.info),
                            "weak": ("🟠 Weak signal", st.warning),
                        }
                        for _, _row in _scored.iterrows():
                            _tier_label, _box = _tier_style.get(_row["signal_tier"], ("Signal", st.info))
                            _breakeven_word = "above" if _row["above_breakeven"] else "below"
                            _baseline_pct = _row["calibrated_probability"] / _row["lift_vs_baseline"]

                            _box(
                                f"**{_row['ticker']}** — {_tier_label} ({_row['ml_confidence']:.0%} raw score)\n\n"
                                f"Calibrated probability: **{_row['calibrated_probability']:.0%}** "
                                f"(vs {_baseline_pct:.0%} baseline, {_row['lift_vs_baseline']:.2f}x lift) — the raw "
                                f"score passed through the model's fitted calibration curve, not read directly.\n\n"
                                f"This +{_row['tp_pct']:.0%}/-{_row['sl_pct']:.0%} setup (₹{_row['entry_price']:.2f} → "
                                f"target ₹{_row['tp_price']:.2f} / stop ₹{_row['sl_price']:.2f}, {int(_row['max_days'])} "
                                f"trading days) breaks even at a **{_row['breakeven_win_rate']:.0%} win rate** — "
                                f"this score is **{_breakeven_word} breakeven**, before costs/slippage/gaps."
                            )

                st.markdown("---")
                st.markdown("### 📊 Forward validation — live paper-trading results")
                st.caption(
                    "How this model's actual daily picks have performed, not the historical "
                    "backtest above — the real test of whether the OOF edge survives live data."
                )

                _fv_report = (
                    _load_forward_validation_report(_selected_model_path) if active_tab == TAB_ML else None
                )
                if _fv_report is None:
                    st.info("Could not load the paper-trading log - see terminal/console for details.")
                else:
                    _s = _fv_report["summary"]
                    if _s["total_logged"] == 0:
                        st.info("No paper-trading log for this model yet - it hasn't been scored by the daily job.")
                    elif _s["resolved_n"] == 0:
                        st.info(
                            f"{_s['pending_n']} pick(s) logged so far, none resolved yet "
                            "(21-day holding period — check back after some time)."
                        )
                    else:
                        if _fv_report["preliminary"]:
                            st.warning(
                                f"Only {_s['resolved_n']} resolved prediction(s) so far — too few to "
                                "draw conclusions from. Shown for transparency, not as a signal."
                            )
                        f1, f2, f3, f4 = st.columns(4)
                        f1.metric("Resolved / Pending", f"{_s['resolved_n']} / {_s['pending_n']}")
                        f2.metric("Live win rate", f"{_s['win_rate']:.0%}")
                        f3.metric("Breakeven win rate", f"{_s['breakeven_win_rate']:.0%}")
                        f4.metric("Live EV / trade", f"{_s['ev_pct']:+.2%}")

                        def _fmt_pct_pair(stats):
                            return "—" if stats["mean"] is None else f"{stats['mean']:+.2%} (median {stats['median']:+.2%})"

                        g1, g2, g3, g4 = st.columns(4)
                        g1.metric("Avg realized return", _fmt_pct_pair(_s["realized_return"]))
                        g2.metric("Avg MFE", _fmt_pct_pair(_s["mfe_pct"]), help="Max favorable excursion — the best excess return reached before resolution, win or lose.")
                        g3.metric("Avg MAE", _fmt_pct_pair(_s["mae_pct"]), help="Max adverse excursion — the worst excess return reached before resolution, win or lose.")
                        g4.metric(
                            "Avg holding period",
                            "—" if _s["days_held"]["mean"] is None else f"{_s['days_held']['mean']:.1f}d (median {_s['days_held']['median']:.0f}d)",
                        )
                        if _fv_report["calibration_error"] is not None:
                            st.caption(f"Live calibration error (ECE): {_fv_report['calibration_error']:.3f}")

                        def _render_breakdown_table(title, help_text, rows):
                            st.markdown(f"**{title}**")
                            if not rows:
                                st.caption("Not enough resolved data yet.")
                                return
                            _bdf = pd.DataFrame(rows)
                            _cols = [c for c in ["bucket", "n", "win_rate", "avg_predicted", "gap", "ev_pct", "enough_data"] if c in _bdf.columns]
                            st.dataframe(_bdf[_cols], use_container_width=True, hide_index=True)
                            if help_text:
                                st.caption(help_text)

                        with st.expander("📐 Calibration — does a predicted X% actually win X% of the time?", expanded=False):
                            _render_breakdown_table(
                                "Predicted vs. actual win rate, by probability bucket",
                                "`gap` = actual − predicted. Positive means the model is under-confident live, negative means over-confident.",
                                _fv_report["calibration"],
                            )

                        with st.expander("🏆 Does the top-ranked pick each day outperform?", expanded=False):
                            _render_breakdown_table(
                                "Win rate by rank within that day's shortlist",
                                None, _fv_report["precision_by_rank"],
                            )

                        with st.expander("🔎 Where does the edge actually show up?", expanded=False):
                            _render_breakdown_table("By sector", None, _fv_report["by_sector"])
                            _render_breakdown_table("By volatility (ATR%)", None, _fv_report["by_volatility"])
                            _render_breakdown_table("By momentum (20d)", None, _fv_report["by_momentum"])
                            _render_breakdown_table("By liquidity (20d avg traded value)", None, _fv_report["by_liquidity"])
                            _render_breakdown_table(
                                "By market regime (India VIX, relative to this log's own history)",
                                None, _fv_report["by_market_regime"],
                            )

                st.markdown("---")
                st.markdown("### ⚖️ Model comparison — every model's live results side by side")
                st.caption("Pooled across all logged models, independent of the model-run selector above.")

                _comparison = _load_model_comparison() if active_tab == TAB_ML else {}
                if not _comparison:
                    st.info("No paper-trading log yet.")
                else:
                    _comp_rows = []
                    for _name, _cs in _comparison.items():
                        _comp_rows.append({
                            "model": _name,
                            "resolved": _cs["resolved_n"],
                            "pending": _cs["pending_n"],
                            "win_rate": _cs["win_rate"],
                            "breakeven": _cs["breakeven_win_rate"],
                            "ev_pct": _cs["ev_pct"],
                            "avg_realized_return": _cs["realized_return"]["mean"],
                            "avg_days_held": _cs["days_held"]["mean"],
                        })
                    st.dataframe(pd.DataFrame(_comp_rows), use_container_width=True, hide_index=True)
                    if any(c["resolved_n"] < 20 for c in _comparison.values()):  # matches ml.forward_validation.MIN_REPORT_N
                        st.caption(
                            "One or more models still have a small resolved sample — treat any gap between "
                            "models as noise until each has accumulated more resolved predictions."
                        )

# ---------------------------------------------------------------------------
# Tab 5: Admin - manage who can access this app (admins only)
# ---------------------------------------------------------------------------
if is_admin:
    with tab_admin:
        st.subheader("👑 User Access Management")

        users = (
            db_handler.get_all_authorized_users()
            if active_tab == TAB_ADMIN else []
        )
        active_count = sum(1 for u in users if u["status"] == "active")
        st.metric("Registered users", f"{active_count} / {config.AUTH_MAX_USERS}")
        admin_list = ", ".join(sorted(config.AUTH_ADMIN_EMAILS)) or "none configured"
        st.write(
            "Users below were auto-registered on first Google sign-in "
            f"(first-come, first-served, capped at {config.AUTH_MAX_USERS}). "
            f"Admin account(s) ({admin_list}) always have access, don't count "
            "toward this limit, and are managed via the AUTH_ADMIN_EMAILS "
            "setting in .env, not from this table. **Revoke** signs a user out "
            "and frees their slot; **Restore** lets them back in."
        )

        if not users:
            st.info("No users have signed in yet.")
        else:
            h1, h2, h3, h4, h5 = st.columns([3, 3, 2, 1, 1])
            h1.markdown("**Email**")
            h2.markdown("**Name**")
            h3.markdown("**First login**")
            h4.markdown("**Status**")
            h5.markdown("**Action**")
            for u in users:
                c1, c2, c3, c4, c5 = st.columns([3, 3, 2, 1, 1])
                c1.write(u["email"])
                c2.write(u["name"] or "—")
                c3.write(u["first_login"])
                if u["status"] == "active":
                    c4.write("🟢 Active")
                    if c5.button("Revoke", key=f"revoke_{u['email']}"):
                        db_handler.revoke_user(u["email"])
                        st.rerun()
                else:
                    c4.write("🔴 Revoked")
                    if c5.button("Restore", key=f"restore_{u['email']}"):
                        db_handler.restore_user(u["email"])
                        st.rerun()

# ---------------------------------------------------------------------------
# Tab 5: Analytics (temporarily disabled - see ANALYTICS_TAB_ENABLED above)
# ---------------------------------------------------------------------------
if ANALYTICS_TAB_ENABLED:
    with tab_analytics:
        st.subheader("📊 Usage Analytics")
        _evt_counts, _evt_recent = (
            db_handler.get_event_summary()
            if active_tab == TAB_ANALYTICS else ({}, [])
        )

        _ac1, _ac2, _ac3, _ac4 = st.columns(4)
        _ac1.metric("Full Scans Run", _evt_counts.get("scan_run", 0))
        _ac2.metric("Custom Analyses", _evt_counts.get("custom_analysis_run", 0))
        _ac3.metric("Chart Views", _evt_counts.get("chart_viewed", 0))
        _ac4.metric("Tab Switches", _evt_counts.get("tab_switch", 0))

        if _evt_recent:
            st.markdown("**Recent events (last 30)**")
            st.dataframe(
                pd.DataFrame(_evt_recent),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No events logged yet.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.caption(config.FOOTER_ABOUT)
st.caption(config.FOOTER_DISCLAIMER)
