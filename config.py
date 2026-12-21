"""
Central configuration for the Nifty 100 Swing Trading Agent.

All tunable parameters live here so the rest of the codebase stays
declarative. Values can be overridden via environment variables / a
local .env file (see .env.example).

Sections
--------
  App / UI                  — branding, titles, footer text, dark mode
  Data & Scan               — yfinance settings, concurrency
  Technical Indicators      — RSI, MACD, Fibonacci, Volume, Sector Trend
  Shortlist Tab             — scoring weights, shortlist size/threshold
  Chart Analysis Tab        — chart display window
  AI Commentary &           — LLM endpoint, model, pick counts
    Custom Analysis Tab
  Market Hours              — NSE open/close times (informational)
  Database                  — local SQLite + optional Turso (cloud)
  Authentication (Admin)    — Google OAuth, user caps, admin emails
  Scan Universe             — Nifty 100 + Gold/Silver tickers, sector map
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _get_setting(key, default=""):
    """Read from env (.env locally) first, then Streamlit secrets (Cloud).

    Streamlit is imported lazily so this module can be imported outside a
    Streamlit runtime (e.g. scripts, tests, cron jobs) without crashing.
    """
    val = os.getenv(key)
    if val is not None:
        return val
    try:
        import streamlit as st  # noqa: PLC0415 — intentional lazy import
        return str(st.secrets[key])
    except Exception:
        return default


# ---------------------------------------------------------------------------
# App / UI
# ---------------------------------------------------------------------------
APP_TITLE = "SwingEdge"
APP_PAGE_ICON = "📈"
APP_SUBTITLE = "Nifty 100 + Midcap 150 Swing Trading Agent"
APP_TAGLINE = (
    "Mathematical screening (RSI, MACD, Fibonacci retracements) "
    "+ Grok AI commentary, tuned for 3-month swing setups."
)

# Set to True to show the dark mode toggle in the sidebar.
DARK_MODE_ENABLED = False
DARK_MODE_NOTICE = (
    "⚠️ Dark mode is currently under development. "
    "Some UI elements may not appear as intended."
)

AUTHOR_NAME = "Rishikesh Kimmatkar"
AUTHOR_LINKEDIN_URL = "https://www.linkedin.com/in/rishikesh-kimmatkar/"
FOOTER_ABOUT = (
    f"📈 **{APP_SUBTITLE}** — mathematical screening (RSI, MACD, "
    "Fibonacci retracements) plus AI-generated commentary, for 3-month swing "
    "setups on NSE-listed stocks and Gold/Silver ETFs. Price data via Yahoo "
    "Finance (yfinance); AI commentary via the configured LLM API."
)
FOOTER_DISCLAIMER = (
    "⚠️ For educational and personal use only — this is **not** investment "
    "advice. Always do your own research and consult a registered financial "
    "advisor before trading."
)

# ---------------------------------------------------------------------------
# Data & Scan
# ---------------------------------------------------------------------------
# Daily candles throughout — appropriate for a 3-month swing trading horizon.
DATA_PERIOD = "1y"
DATA_INTERVAL = "1d"

# How long a ticker's fetched price data is cached before re-fetching from
# Yahoo Finance. yfinance's "daily" bar for the current session updates
# live while the market is open, so a short TTL (not the old 1 hour) keeps
# RSI/MACD/the chart reflecting genuinely current intraday price action.
PRICE_DATA_CACHE_TTL = 300  # 5 minutes

# yfinance calls are I/O-bound; a thread pool cuts scan time dramatically
# without overwhelming Yahoo's API.
SCAN_MAX_WORKERS = 16

# ---------------------------------------------------------------------------
# Technical Indicators
# ---------------------------------------------------------------------------

# RSI
RSI_PERIOD = 14
RSI_OVERSOLD = 35
RSI_OVERBOUGHT = 65

# MACD
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
# Histogram is "near a crossover" when its absolute value has shrunk below
# this fraction of its own recent (20-bar) average AND is still shrinking.
# Used for descriptive text only - NOT for scoring (see MACD_CROSSOVER_LOOKBACK_DAYS).
MACD_CROSSOVER_PROXIMITY_FACTOR = 0.15
# How many recent sessions to scan for an actual (confirmed) bullish MACD/
# Signal crossover for scoring purposes - a crossover that "might be coming"
# doesn't count, only one that has already happened within this window.
MACD_CROSSOVER_LOOKBACK_DAYS = 10

# Fibonacci retracement
# 90 trading days (~4.5 months) gives a swing-relevant peak/trough window.
FIB_LOOKBACK_DAYS = 90
FIB_LEVELS = [0.236, 0.382, 0.5, 0.618]
FIB_KEY_LEVELS = [0.5, 0.618]          # weighted higher in scoring
FIB_PROXIMITY_PCT = 0.01               # price must be within 1% of a level

# Volume
VOLUME_AVG_WINDOW = 20                 # rolling window (trading days)
VOLUME_SURGE_RATIO = 1.5               # >= this multiple counts as a surge

# Buy / Sell pressure (volume-weighted proxy — not live order-book data)
BUY_SELL_PRESSURE_WINDOW = 20          # sessions to look back

# Sector trend
SECTOR_TREND_LOOKBACK_DAYS = 10        # ~2 trading weeks
SECTOR_TREND_THRESHOLD = 0.015         # 1.5% minimum move for bonus to apply

# Sector trend snapshot (Shortlist tab, above the heatmap) - separate from
# SECTOR_TREND_LOOKBACK_DAYS above (which only feeds Score component 5 and is
# averaged over the shortlist). These two windows are purely informational,
# averaged across every sector in the FULL scan universe (not just
# shortlisted stocks), so every sector shows up even on a day it produced no
# qualifying setups.
SECTOR_TREND_WEEK_DAYS = 5             # ~1 trading week
SECTOR_TREND_MONTH_DAYS = 21           # ~1 trading month

# Index-level tickers used for the market-wide news feeding the sector
# forecast commentary (see ai_analyst.get_sector_outlook) - as opposed to
# ai_analyst._format_news, which fetches per-stock headlines.
MARKET_NEWS_TICKERS = ["^NSEI", "^BSESN"]

# Persistent context bar (top of every tab) - market regime call.
# Risk-On/Risk-Off requires BOTH the index's own SECTOR_TREND_WEEK_DAYS
# return past this threshold AND a majority of sectors agreeing in that
# same direction; anything else (including a strong index move on weak
# breadth, or vice versa) reads as "Mixed" - see strategy.compute_market_regime.
MARKET_REGIME_INDEX_TICKER = "^NSEI"
MARKET_REGIME_INDEX_THRESHOLD = 0.005   # 0.5% index move over SECTOR_TREND_WEEK_DAYS

# Swing potential - is this stock actually capable of a worthwhile swing-
# trade move, regardless of whether RSI/MACD are currently confirming a
# reversal? Blends (a) room between current price and the recent swing high
# (the realistic near-term target) with (b) a smaller weighting toward this
# stock's own recent swing-leg history (median up-leg size via a zigzag scan)
# - "possibility" leads, "track record" is mixed in as a secondary check.
SWING_LOOKBACK_DAYS = 63               # ~3 trading months
SWING_REVERSAL_PCT = 0.04              # 4% reversal to count as a new zigzag pivot
SWING_TARGET_PCT = 0.075               # 7.5% (midpoint of a 7-8% target) = full credit
SWING_POSSIBILITY_WEIGHT = 0.6         # weight on room-to-target (current setup)
SWING_TRACK_RECORD_WEIGHT = 0.4        # weight on median historical up-leg size

# ---------------------------------------------------------------------------
# Shortlist Tab
# ---------------------------------------------------------------------------
# Score weights sum to 100 for the best-case combination:
#   key Fib (10) + RSI recovering (25) + confirmed MACD crossover (30)
#   + swing potential (30) + sector trend (5) = 100
# MACD crossover and swing potential are the primary drivers, then RSI
# recovery. Fibonacci was cut from 25 to 10 after a Dec 2026 point-in-time
# backtest (185 dates, 2022-12..2026-09): stocks sitting on a Fib level
# lagged the universe over the next 63 sessions, and the lower Fib weight
# improved the top-13's excess return in both halves of the period.
# Sector trend is secondary by design.
# Volume is NOT scored (shown as context only, see strategy.score_setup).
SCORE_FIB_KEY_LEVEL = 10
SCORE_FIB_OTHER_LEVEL = 5              # half of a key level
SCORE_RSI_EXTREME = 25
SCORE_MACD_PROXIMITY = 30              # confirmed crossover (tapered + extension-discounted)
SCORE_MACD_EARLY = 15                  # still below Signal but converging - early/watch, half weight
SCORE_VOLUME = 15
SCORE_SWING_POTENTIAL = 30
SCORE_SECTOR_TREND = 5

# Discourage bad fundamentals (owner's rule, 18 Dec 2026): SCORE_FUND_PENALTY points off the Score
# for EACH of: debt/equity over FUND_MAX_DEBT_EQUITY (not banks / finance, where borrowing is the
# business), P/E over FUND_MAX_PE_VS_SECTOR x its sector's median P/E in the scan, loss-making.
# Data: Yahoo (trailing P/E, debt/equity, last-12-month profit), cached a day; missing = no penalty.
# 10-year test (yearly results, 2016 - Sep 2026, top 15): +Rs 1,283 per 100 trades of Rs 10,000
# (z 1.60), deep losers 8.5 -> 8.0 per 100, days to +8% unchanged. 0 = off.
SCORE_FUND_PENALTY = 10
FUND_MAX_DEBT_EQUITY = 1.5
FUND_MAX_PE_VS_SECTOR = 2.0
FUND_NO_DEBT_RULE_SECTORS = ["Banking", "Financial Services"]

# Data check (18 Dec 2026): a last-day move bigger than this is flagged "check the price" (NSE
# caps most stocks at 20% a day, so a bigger move is usually a data error or a big real event).
DATA_JUMP_PCT = 0.20

SHORTLIST_MAX_SIZE = 15
SHORTLIST_MIN_SCORE = 20               # stocks below this score are excluded
# At most this many Shortlist picks from one sector (owner's choice, Dec 2026). On the
# 10-year test (2018 - Sep 2026) it added ~Rs 1,072 per 100 trades of Rs 10,000 (z 1.94,
# better in 4 of 5 periods) and softened the worst week (-32.6% -> -27.3%).
SHORTLIST_MAX_PER_SECTOR = 3
# Skip stocks first traded fewer than this many days ago (new listings and demergers;
# owner's choice, Dec 2026). Their dips did worse, also in the unused 2016-17 years;
# on the Shortlist (with the sector cap) skipping them added ~Rs 1,296 per 100 trades
# of Rs 10,000 (z 2.53, better in 4 of 5 periods). 0 turns the rule off.
SHORTLIST_SKIP_LISTED_UNDER_DAYS = 730

# ---------------------------------------------------------------------------
# Chart Analysis Tab
# ---------------------------------------------------------------------------
# Plots only the most recent N months of candles/volume/MACD. Fibonacci
# levels are still computed from the full FIB_LOOKBACK_DAYS window and
# drawn across this shorter view.
CHART_DISPLAY_MONTHS = 3

# ---------------------------------------------------------------------------
# AI Commentary & Custom Analysis Tab
# ---------------------------------------------------------------------------
# Any OpenAI-compatible chat completions endpoint works (Groq, xAI,
# OpenRouter, GitHub Models, ...) — ai_analyst.py uses the standard
# {"model", "messages", "temperature"} shape.
LLM_API_KEY = _get_setting("LLM_API_KEY", "")
LLM_API_URL = _get_setting("LLM_API_URL", "https://api.groq.com/openai/v1/chat/completions")
LLM_MODEL = _get_setting("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TIMEOUT_SECONDS = 60

# How many top-ranked shortlist entries get a full Entry/SL/TP write-up.
AI_TOP_PICKS_COUNT = 15
# Recent news headlines fetched per ticker (via yfinance) for AI context.
NEWS_HEADLINE_COUNT = 3
# Minimum tickers required for a Custom Analysis request (keeps each LLM
# call covering enough stocks to be worthwhile). Capped at AI_TOP_PICKS_COUNT.
CUSTOM_ANALYSIS_MIN_TICKERS = 5

# ---------------------------------------------------------------------------
# Market Hours  (informational — agent runs on demand, not on a schedule)
# ---------------------------------------------------------------------------
MARKET_TIMEZONE = "Asia/Kolkata"
MARKET_OPEN_TIME = "09:15"
MARKET_CLOSE_TIME = "15:30"

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trading_agent.db")

# Retain only the N most recent scan dates; older rows are pruned in
# save_scan_results(). Bounds DB growth while still giving the day-over-day
# diff and score-history sparkline a few sessions to compare against.
SCAN_HISTORY_RETENTION_DAYS = 5

# Optional Turso (libSQL) cloud DB — if both vars are set, db_handler uses
# Turso instead of the local SQLite file so data survives Cloud restarts.
TURSO_DATABASE_URL = _get_setting("TURSO_DATABASE_URL", "")
TURSO_AUTH_TOKEN = _get_setting("TURSO_AUTH_TOKEN", "")

# ---------------------------------------------------------------------------
# Daily automatic scan - master switch
# ---------------------------------------------------------------------------
# True  = the scheduled GitHub Actions scan runs every weekday ~16:30 IST,
#         and opening the app after 18:00 IST starts a scan if none ran today.
# False = no automatic scans at all: scan with "Run Full Scan Now" (or the
#         Daily scan workflow's "Run workflow" button) whenever you want.
# Keep this a plain True/False - the GitHub workflow reads it straight from
# this file.
DAILY_AUTO_SCAN = False

# ---------------------------------------------------------------------------
# Authentication  (Admin Tab)
# ---------------------------------------------------------------------------
# Master switch for Google OAuth (requires Authlib + .streamlit/secrets.toml).
# When False the app skips login and per-user limits entirely.
AUTH_ENABLED = _get_setting("AUTH_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")

# First-come-first-served cap on Google accounts. Admins are exempt and can
# free up slots from the Admin tab.
AUTH_MAX_USERS = int(_get_setting("AUTH_MAX_USERS", "10"))

# Comma-separated emails (case-insensitive) that always have access and see
# the Admin tab. Managed via AUTH_ADMIN_EMAILS in .env / Streamlit secrets.
AUTH_ADMIN_EMAILS = {
    e.strip().lower() for e in _get_setting("AUTH_ADMIN_EMAILS", "").split(",") if e.strip()
}

# ---------------------------------------------------------------------------
# Scan Universe
# ---------------------------------------------------------------------------
# Nifty 100 (top 100 by market cap on NSE) - official constituent list,
# synced with NSE's ind_nifty100list.csv on 2026-12-08.
# NOTE: NSE Indices reconstitutes this semi-annually (March/September).
# Re-sync from https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv
NIFTY_100_TICKERS = [
    # --- Banking ---
    "AXISBANK.NS", "BANKBARODA.NS", "CANBK.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "KOTAKBANK.NS", "PNB.NS", "SBIN.NS", "UNIONBANK.NS",
    # --- Financial Services ---
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "BAJAJHLDNG.NS", "CHOLAFIN.NS", "HDFCAMC.NS",
    "HDFCLIFE.NS", "IRFC.NS", "JIOFIN.NS", "MUTHOOTFIN.NS", "PFC.NS",
    "SBILIFE.NS", "SHRIRAMFIN.NS", "TATACAP.NS", "BSE.NS",
    # --- IT ---
    "HCLTECH.NS", "INFY.NS", "LTM.NS", "TCS.NS", "TECHM.NS",
    "WIPRO.NS",
    # --- Pharma ---
    "CIPLA.NS", "DIVISLAB.NS", "DRREDDY.NS", "SUNPHARMA.NS", "TORNTPHARM.NS",
    "ZYDUSLIFE.NS",
    # --- Healthcare ---
    "APOLLOHOSP.NS", "MAXHEALTH.NS",
    # --- FMCG ---
    "BRITANNIA.NS", "GODREJCP.NS", "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS",
    "TATACONSUM.NS", "VBL.NS",
    # --- Auto & Auto Ancillaries ---
    "BAJAJ-AUTO.NS", "BOSCHLTD.NS", "EICHERMOT.NS", "HYUNDAI.NS", "M&M.NS",
    "MARUTI.NS", "MOTHERSON.NS", "TVSMOTOR.NS", "TMCV.NS", "TMPV.NS",
    # --- Consumer Durables ---
    "ASIANPAINT.NS", "TITAN.NS",
    # --- Consumer Services ---
    "DMART.NS", "ETERNAL.NS", "TRENT.NS",
    # --- Infrastructure ---
    "ADANIPORTS.NS", "INDIGO.NS", "LT.NS", "POLYCAB.NS",
    # --- Cement ---
    "AMBUJACEM.NS", "GRASIM.NS", "ULTRACEMCO.NS",
    # --- Chemicals ---
    "PIDILITIND.NS", "SOLARINDS.NS",
    # --- Oil & Gas ---
    "BPCL.NS", "GAIL.NS", "IOC.NS", "ONGC.NS", "RELIANCE.NS",
    # --- Power ---
    "ADANIENSOL.NS", "ADANIGREEN.NS", "ADANIPOWER.NS", "NTPC.NS", "POWERGRID.NS",
    "TATAPOWER.NS",
    # --- Metals & Mining ---
    "ADANIENT.NS", "COALINDIA.NS", "HINDALCO.NS", "HINDZINC.NS", "JSWSTEEL.NS",
    "JINDALSTEL.NS", "TATASTEEL.NS", "VEDL.NS", "VAML.NS",
    # --- Realty ---
    "DLF.NS",
    # --- Telecom ---
    "BHARTIARTL.NS", "IDEA.NS",
    # --- Capital Goods ---
    "ABB.NS", "BEL.NS", "CGPOWER.NS", "CUMMINSIND.NS", "HAL.NS",
    "MAZDOCK.NS", "ENRIN.NS", "SIEMENS.NS", "POWERINDIA.NS",
]

# Nifty Midcap 150 (rank ~101-250 by market cap) - official constituent list,
# synced with NSE's ind_niftymidcap150list.csv on 2026-12-08.
# NOTE: reconstituted semi-annually, plus ad-hoc replacements - re-sync from
# https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv
NIFTY_MIDCAP_150_TICKERS = [
    # --- Banking ---
    "AUBANK.NS", "BANKINDIA.NS", "MAHABANK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS",
    "INDIANB.NS", "INDUSINDBK.NS", "YESBANK.NS", "IOB.NS",
    # --- Financial Services ---
    "360ONE.NS", "ABCAPITAL.NS", "AIIL.NS", "BAJAJHFL.NS", "GROWW.NS",
    "CRISIL.NS", "GICRE.NS", "HDBFS.NS", "HUDCO.NS", "ICICIGI.NS",
    "ICICIAMC.NS", "IREDA.NS", "LTF.NS", "LICHSGFIN.NS", "LICI.NS",
    "M&MFIN.NS", "MFSL.NS", "MOTILALOFS.NS", "MCX.NS", "NAM-INDIA.NS",
    "PAYTM.NS", "POLICYBZR.NS", "SBICARD.NS", "SUNDARMFIN.NS", "TATAINVEST.NS",
    "ICICILIFE.NS", "PIRAMALFIN.NS", "RECLTD.NS",
    # --- IT ---
    "COFORGE.NS", "HEXT.NS", "LTTS.NS", "MPHASIS.NS", "OFSS.NS",
    "PERSISTENT.NS",
    # --- Pharma ---
    "ABBOTINDIA.NS", "AJANTPHARM.NS", "ALKEM.NS", "ANTHEM.NS", "AUROPHARMA.NS",
    "BIOCON.NS", "GLAXO.NS", "GLENMARK.NS", "IPCALAB.NS", "LAURUSLABS.NS",
    "LUPIN.NS", "MANKIND.NS",
    # --- Healthcare ---
    "FORTIS.NS", "MEDANTA.NS", "ASTERDM.NS", "NH.NS",
    # --- FMCG ---
    "COLPAL.NS", "DABUR.NS", "GODFRYPHLP.NS", "MARICO.NS", "PATANJALI.NS",
    "RADICO.NS", "UBL.NS", "UNITDSPR.NS",
    # --- Auto & Auto Ancillaries ---
    "ASHOKLEY.NS", "BALKRISIND.NS", "BHARATFORG.NS", "ENDURANCE.NS", "EXIDEIND.NS",
    "HEROMOTOCO.NS", "MRF.NS", "SCHAEFFLER.NS", "TIINDIA.NS", "UNOMINDA.NS",
    # --- Consumer Durables ---
    "ASTRAL.NS", "BERGEPAINT.NS", "BLUESTARCO.NS", "DIXON.NS", "HAVELLS.NS",
    "KALYANKJIL.NS", "LGEINDIA.NS", "VOLTAS.NS",
    # --- Consumer Services ---
    "NYKAA.NS", "ITCHOTELS.NS", "IRCTC.NS", "NAUKRI.NS", "JUBLFOOD.NS",
    "LENSKART.NS", "SWIGGY.NS", "VMM.NS", "INDHOTEL.NS", "MEESHO.NS",
    # --- Infrastructure ---
    "AIAENG.NS", "APARINDS.NS", "BDL.NS", "BHEL.NS", "COCHINSHIP.NS",
    "CONCOR.NS", "ESCORTS.NS", "GMRAIRPORT.NS", "JSWINFRA.NS", "KEI.NS",
    "RVNL.NS", "SUPREMEIND.NS", "THERMAX.NS",
    # --- Cement ---
    "DALBHARAT.NS", "JKCEMENT.NS", "SHREECEM.NS",
    # --- Chemicals ---
    "COROMANDEL.NS", "GODREJIND.NS", "FLUOROCHEM.NS", "LINDEINDIA.NS", "PIIND.NS",
    "SRF.NS", "UPL.NS", "FACT.NS",
    # --- Oil & Gas ---
    "ATGL.NS", "HINDPETRO.NS", "OIL.NS", "PETRONET.NS",
    # --- Power ---
    "JSWENERGY.NS", "NHPC.NS", "NLCINDIA.NS", "NTPCGREEN.NS", "TORNTPOWER.NS",
    # --- Metals & Mining ---
    "APLAPOLLO.NS", "JSL.NS", "LLOYDSME.NS", "NMDC.NS", "NATIONALUM.NS",
    "SAIL.NS", "HINDCOPPER.NS",
    # --- Realty ---
    "GODREJPROP.NS", "OBEROIRLTY.NS", "PHOENIXLTD.NS", "PRESTIGE.NS", "EMBASSY.NS",
    "LODHA.NS",
    # --- Telecom ---
    "BHARTIHEXA.NS", "INDUSTOWER.NS", "TATACOMM.NS",
    # --- Textiles ---
    "KPRMILL.NS", "PAGEIND.NS",
    # --- Capital Goods ---
    "GVT&D.NS", "PREMIERENE.NS", "SUZLON.NS", "WAAREEENER.NS",
]

# Nifty Smallcap 50 (rank ~251-300 by market cap) - official constituent list.
# NOTE: reconstituted quarterly - verify/update periodically.
NIFTY_SMALLCAP_50_TICKERS = [
    # --- Banking ---
    "BANDHANBNK.NS", "CUB.NS", "KARURVYSYA.NS", "RBLBANK.NS",
    # --- Financial Services ---
    "ANANDRATHI.NS", "ANGELONE.NS", "CDSL.NS", "CHOLAHLDNG.NS", "CAMS.NS",
    "FIVESTAR.NS", "IIFL.NS", "KFINTECH.NS", "MANAPPURAM.NS", "PNBHOUSING.NS",
    "PIRAMALFIN.NS", "POONAWALLA.NS",
    # --- IT ---
    "AFFLE.NS", "REDINGTON.NS", "TATATECH.NS",
    # --- Pharma ---
    "COHANCE.NS", "GLAND.NS", "NATCOPHARM.NS", "NEULANDLAB.NS", "PPLPHARMA.NS",
    "SAILIFE.NS", "WOCKPHARMA.NS",
    # --- Healthcare ---
    "ASTERDM.NS", "LALPATHLAB.NS", "NH.NS", "SYNGENE.NS",
    # --- Auto & Auto Ancillaries ---
    "ARE&M.NS", "SONACOMS.NS",
    # --- Consumer Durables ---
    "AMBER.NS", "CROMPTON.NS", "PGEL.NS",
    # --- Consumer Services ---
    "DELHIVERY.NS",
    # --- Infrastructure ---
    "INOXWIND.NS", "KAYNES.NS", "KEC.NS", "NBCC.NS", "WELCORP.NS",
    # --- Chemicals ---
    "HSCL.NS", "NAVINFLUOR.NS", "TATACHEM.NS",
    # --- Oil & Gas ---
    "AEGISLOG.NS", "CASTROLIND.NS", "IGL.NS",
    # --- Power ---
    "CESC.NS", "RPOWER.NS",
    # --- Metals & Mining ---
    "HINDCOPPER.NS",
]

# Tata Gold ETF / Tata Silver ETF. Note the silver ETF's NSE symbol is
# TATSILV (no "A") - "TATASILV.NS" returns no data from Yahoo Finance.
# Both have Yahoo history only from Jan 2024 onwards.
GOLD_SILVER_TICKERS = ["TATAGOLD.NS", "TATSILV.NS"]

# Full scan universe (250 tickers = Nifty 100 + Midcap 150, two disjoint
# official NSE tiers, + Gold/Silver). NIFTY_SMALLCAP_50_TICKERS above is kept
# defined but deliberately NOT scanned. Gold/Silver are always
# included in the shortlist regardless of score (see strategy.generate_shortlist).
SCAN_UNIVERSE = (
    NIFTY_100_TICKERS + NIFTY_MIDCAP_150_TICKERS + GOLD_SILVER_TICKERS
)

# Price rule for the scan list (owner's rule, 16 Dec 2026). At every full scan, Nifty 100 /
# Midcap 150 stocks whose last close is under SCAN_MIN_PRICE rupees are taken OUT of the scan
# list, and the same number of Nifty Smallcap 50 stocks take their place: the first ones in
# SMALLCAP_FILL_ORDER (largest company first) whose own close is SCAN_MIN_PRICE or more. The
# scan list stays at 250 stocks + Gold/Silver; Gold/Silver ETFs are never removed. Checked on
# every scan's prices, so a stock that crosses back over the line returns by itself.
# (10-year test on a top-10 list: skipping under-Rs 100 stocks +Rs 757 per 100 trades, z 0.86.)
# 0 turns the rule off.
SCAN_MIN_PRICE = 100
# Score v2 (built 17 Dec 2026, see score_v2.py): the Score becomes the "trees + surprise" model's
# 0-100 place among today's dips (stocks 5%+ below their 90-day high; others can't be shortlisted).
# OFF until the owner switches it on. Decision rule (20 Dec 2026): decided on the 9-year backtest, not
# on a few months of live trades; live tracking is a safety check (weekly match check + disaster stop,
# see ml/shadow_picks.py). Backtest 2018 - Sep 2026 after the data fixes: Rs 17,601 vs Rs 10,871 per
# 100 trades of Rs 10,000 for the live score; lost in 2018. Falls back to the normal Score by itself
# if the model or the earnings data fails.
SCORE_V2_ENABLED = False

# Nifty Smallcap 50 members not already in the 250, largest market cap first (16 Dec 2026).
SMALLCAP_FILL_ORDER = [
    "RBLBANK.NS", "SONACOMS.NS", "NAVINFLUOR.NS", "WELCORP.NS", "GLAND.NS", "AEGISLOG.NS",
    "POONAWALLA.NS", "SAILIFE.NS", "ANANDRATHI.NS", "WOCKPHARMA.NS", "ANGELONE.NS", "PPLPHARMA.NS",
    "DELHIVERY.NS", "LALPATHLAB.NS", "KARURVYSYA.NS", "PNBHOUSING.NS", "NEULANDLAB.NS", "CDSL.NS",
    "HSCL.NS", "TATATECH.NS", "CHOLAHLDNG.NS", "BANDHANBNK.NS", "REDINGTON.NS", "MANAPPURAM.NS",
    "AMBER.NS", "IIFL.NS", "AFFLE.NS", "COHANCE.NS", "IGL.NS", "NBCC.NS",
    "CUB.NS", "CASTROLIND.NS", "CAMS.NS", "KAYNES.NS", "KFINTECH.NS", "TATACHEM.NS",
    "CESC.NS", "SYNGENE.NS", "NATCOPHARM.NS", "PGEL.NS", "CROMPTON.NS", "ARE&M.NS",
    "FIVESTAR.NS", "INOXWIND.NS", "KEC.NS", "RPOWER.NS",
]
# Everything a full scan downloads: the 250 + Gold/Silver, plus the Smallcap 50 reserve.
SCAN_CANDIDATES = SCAN_UNIVERSE + (SMALLCAP_FILL_ORDER if SCAN_MIN_PRICE else [])

# Sector classification — drives the sector-trend scoring component.
# During a scan, all tickers in a sector have their recent returns averaged
# into that sector's "current trend" (see SCORE_SECTOR_TREND).
SECTOR_MAP = {
    # --- Banking ---
    "AXISBANK.NS": "Banking", "BANKBARODA.NS": "Banking", "CANBK.NS": "Banking",
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "KOTAKBANK.NS": "Banking",
    "PNB.NS": "Banking", "SBIN.NS": "Banking", "UNIONBANK.NS": "Banking",
    "AUBANK.NS": "Banking", "BANKINDIA.NS": "Banking", "MAHABANK.NS": "Banking",
    "FEDERALBNK.NS": "Banking", "IDFCFIRSTB.NS": "Banking", "INDIANB.NS": "Banking",
    "INDUSINDBK.NS": "Banking", "YESBANK.NS": "Banking", "BANDHANBNK.NS": "Banking",
    "CUB.NS": "Banking", "KARURVYSYA.NS": "Banking", "RBLBANK.NS": "Banking",
    # --- Financial Services ---
    "BAJFINANCE.NS": "Financial Services", "BAJAJFINSV.NS": "Financial Services", "BAJAJHLDNG.NS": "Financial Services",
    "CHOLAFIN.NS": "Financial Services", "HDFCAMC.NS": "Financial Services", "HDFCLIFE.NS": "Financial Services",
    "IRFC.NS": "Financial Services", "JIOFIN.NS": "Financial Services", "MUTHOOTFIN.NS": "Financial Services",
    "PFC.NS": "Financial Services", "RECLTD.NS": "Financial Services", "SBILIFE.NS": "Financial Services",
    "SHRIRAMFIN.NS": "Financial Services", "TATACAP.NS": "Financial Services", "360ONE.NS": "Financial Services",
    "ABCAPITAL.NS": "Financial Services", "AIIL.NS": "Financial Services", "BSE.NS": "Financial Services",
    "BAJAJHFL.NS": "Financial Services", "GROWW.NS": "Financial Services", "CRISIL.NS": "Financial Services",
    "GICRE.NS": "Financial Services", "HDBFS.NS": "Financial Services", "HUDCO.NS": "Financial Services",
    "ICICIGI.NS": "Financial Services", "ICICIAMC.NS": "Financial Services", "ICICIPRULI.NS": "Financial Services",
    "IREDA.NS": "Financial Services", "LTF.NS": "Financial Services", "LICHSGFIN.NS": "Financial Services",
    "LICI.NS": "Financial Services", "M&MFIN.NS": "Financial Services", "MFSL.NS": "Financial Services",
    "MOTILALOFS.NS": "Financial Services", "MCX.NS": "Financial Services", "NAM-INDIA.NS": "Financial Services",
    "PAYTM.NS": "Financial Services", "POLICYBZR.NS": "Financial Services", "SBICARD.NS": "Financial Services",
    "SUNDARMFIN.NS": "Financial Services", "TATAINVEST.NS": "Financial Services", "NIACL.NS": "Financial Services",
    "ANANDRATHI.NS": "Financial Services", "ANGELONE.NS": "Financial Services", "CDSL.NS": "Financial Services",
    "CHOLAHLDNG.NS": "Financial Services", "CAMS.NS": "Financial Services", "FIVESTAR.NS": "Financial Services",
    "IIFL.NS": "Financial Services", "KFINTECH.NS": "Financial Services", "MANAPPURAM.NS": "Financial Services",
    "PNBHOUSING.NS": "Financial Services", "PIRAMALFIN.NS": "Financial Services", "POONAWALLA.NS": "Financial Services",
    # --- IT ---
    "HCLTECH.NS": "IT", "INFY.NS": "IT", "LTM.NS": "IT",
    "TCS.NS": "IT", "TECHM.NS": "IT", "WIPRO.NS": "IT",
    "COFORGE.NS": "IT", "HEXT.NS": "IT", "KPITTECH.NS": "IT",
    "LTTS.NS": "IT", "MPHASIS.NS": "IT", "OFSS.NS": "IT",
    "PERSISTENT.NS": "IT", "TATAELXSI.NS": "IT", "AFFLE.NS": "IT",
    "REDINGTON.NS": "IT", "TATATECH.NS": "IT",
    # --- Pharma ---
    "CIPLA.NS": "Pharma", "DIVISLAB.NS": "Pharma", "DRREDDY.NS": "Pharma",
    "SUNPHARMA.NS": "Pharma", "TORNTPHARM.NS": "Pharma", "ZYDUSLIFE.NS": "Pharma",
    "ABBOTINDIA.NS": "Pharma", "AJANTPHARM.NS": "Pharma", "ALKEM.NS": "Pharma",
    "ANTHEM.NS": "Pharma", "AUROPHARMA.NS": "Pharma", "BIOCON.NS": "Pharma",
    "GLAXO.NS": "Pharma", "GLENMARK.NS": "Pharma", "IPCALAB.NS": "Pharma",
    "LAURUSLABS.NS": "Pharma", "LUPIN.NS": "Pharma", "MANKIND.NS": "Pharma",
    "COHANCE.NS": "Pharma", "GLAND.NS": "Pharma", "NATCOPHARM.NS": "Pharma",
    "NEULANDLAB.NS": "Pharma", "PPLPHARMA.NS": "Pharma", "SAILIFE.NS": "Pharma",
    "WOCKPHARMA.NS": "Pharma",
    # --- Healthcare ---
    "APOLLOHOSP.NS": "Healthcare", "MAXHEALTH.NS": "Healthcare", "FORTIS.NS": "Healthcare",
    "MEDANTA.NS": "Healthcare", "ASTERDM.NS": "Healthcare", "LALPATHLAB.NS": "Healthcare",
    "NH.NS": "Healthcare", "SYNGENE.NS": "Healthcare",
    # --- FMCG ---
    "BRITANNIA.NS": "FMCG", "GODREJCP.NS": "FMCG", "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG", "NESTLEIND.NS": "FMCG", "TATACONSUM.NS": "FMCG",
    "UNITDSPR.NS": "FMCG", "VBL.NS": "FMCG", "AWL.NS": "FMCG",
    "COLPAL.NS": "FMCG", "DABUR.NS": "FMCG", "GODFRYPHLP.NS": "FMCG",
    "MARICO.NS": "FMCG", "PATANJALI.NS": "FMCG", "RADICO.NS": "FMCG",
    "UBL.NS": "FMCG",
    # --- Auto & Auto Ancillaries ---
    "BAJAJ-AUTO.NS": "Auto & Auto Ancillaries", "BOSCHLTD.NS": "Auto & Auto Ancillaries", "EICHERMOT.NS": "Auto & Auto Ancillaries",
    "HYUNDAI.NS": "Auto & Auto Ancillaries", "M&M.NS": "Auto & Auto Ancillaries", "MARUTI.NS": "Auto & Auto Ancillaries",
    "MOTHERSON.NS": "Auto & Auto Ancillaries", "TVSMOTOR.NS": "Auto & Auto Ancillaries", "TMCV.NS": "Auto & Auto Ancillaries",
    "TMPV.NS": "Auto & Auto Ancillaries", "APOLLOTYRE.NS": "Auto & Auto Ancillaries", "ASHOKLEY.NS": "Auto & Auto Ancillaries",
    "BALKRISIND.NS": "Auto & Auto Ancillaries", "BHARATFORG.NS": "Auto & Auto Ancillaries", "ENDURANCE.NS": "Auto & Auto Ancillaries",
    "EXIDEIND.NS": "Auto & Auto Ancillaries", "HEROMOTOCO.NS": "Auto & Auto Ancillaries", "MRF.NS": "Auto & Auto Ancillaries",
    "SCHAEFFLER.NS": "Auto & Auto Ancillaries", "TIINDIA.NS": "Auto & Auto Ancillaries", "UNOMINDA.NS": "Auto & Auto Ancillaries",
    "ARE&M.NS": "Auto & Auto Ancillaries", "SONACOMS.NS": "Auto & Auto Ancillaries",
    # --- Consumer Durables ---
    "ASIANPAINT.NS": "Consumer Durables", "TITAN.NS": "Consumer Durables", "ASTRAL.NS": "Consumer Durables",
    "BERGEPAINT.NS": "Consumer Durables", "BLUESTARCO.NS": "Consumer Durables", "DIXON.NS": "Consumer Durables",
    "HAVELLS.NS": "Consumer Durables", "KALYANKJIL.NS": "Consumer Durables", "LGEINDIA.NS": "Consumer Durables",
    "VOLTAS.NS": "Consumer Durables", "AMBER.NS": "Consumer Durables", "CROMPTON.NS": "Consumer Durables",
    "PGEL.NS": "Consumer Durables",
    # --- Consumer Services ---
    "DMART.NS": "Consumer Services", "ETERNAL.NS": "Consumer Services", "INDHOTEL.NS": "Consumer Services",
    "TRENT.NS": "Consumer Services", "NYKAA.NS": "Consumer Services", "ITCHOTELS.NS": "Consumer Services",
    "IRCTC.NS": "Consumer Services", "NAUKRI.NS": "Consumer Services", "JUBLFOOD.NS": "Consumer Services",
    "LENSKART.NS": "Consumer Services", "SWIGGY.NS": "Consumer Services", "VMM.NS": "Consumer Services",
    "DELHIVERY.NS": "Consumer Services",
    # --- Infrastructure ---
    "ADANIPORTS.NS": "Infrastructure", "INDIGO.NS": "Infrastructure", "LT.NS": "Infrastructure",
    "AIAENG.NS": "Infrastructure", "APARINDS.NS": "Infrastructure", "BDL.NS": "Infrastructure",
    "BHEL.NS": "Infrastructure", "COCHINSHIP.NS": "Infrastructure", "CONCOR.NS": "Infrastructure",
    "ESCORTS.NS": "Infrastructure", "GMRAIRPORT.NS": "Infrastructure", "JSWINFRA.NS": "Infrastructure",
    "KEI.NS": "Infrastructure", "POLYCAB.NS": "Infrastructure", "RVNL.NS": "Infrastructure",
    "SUPREMEIND.NS": "Infrastructure", "THERMAX.NS": "Infrastructure", "INOXWIND.NS": "Infrastructure",
    "KAYNES.NS": "Infrastructure", "KEC.NS": "Infrastructure", "NBCC.NS": "Infrastructure",
    "WELCORP.NS": "Infrastructure",
    # --- Cement ---
    "AMBUJACEM.NS": "Cement", "GRASIM.NS": "Cement", "SHREECEM.NS": "Cement",
    "ULTRACEMCO.NS": "Cement", "ACC.NS": "Cement", "DALBHARAT.NS": "Cement",
    "JKCEMENT.NS": "Cement",
    # --- Chemicals ---
    "PIDILITIND.NS": "Chemicals", "SOLARINDS.NS": "Chemicals", "COROMANDEL.NS": "Chemicals",
    "GODREJIND.NS": "Chemicals", "FLUOROCHEM.NS": "Chemicals", "LINDEINDIA.NS": "Chemicals",
    "PIIND.NS": "Chemicals", "SRF.NS": "Chemicals", "UPL.NS": "Chemicals",
    "HSCL.NS": "Chemicals", "NAVINFLUOR.NS": "Chemicals", "TATACHEM.NS": "Chemicals",
    # --- Oil & Gas ---
    "BPCL.NS": "Oil & Gas", "GAIL.NS": "Oil & Gas", "IOC.NS": "Oil & Gas",
    "ONGC.NS": "Oil & Gas", "RELIANCE.NS": "Oil & Gas", "ATGL.NS": "Oil & Gas",
    "HINDPETRO.NS": "Oil & Gas", "OIL.NS": "Oil & Gas", "PETRONET.NS": "Oil & Gas",
    "AEGISLOG.NS": "Oil & Gas", "CASTROLIND.NS": "Oil & Gas", "IGL.NS": "Oil & Gas",
    # --- Power ---
    "ADANIENSOL.NS": "Power", "ADANIGREEN.NS": "Power", "ADANIPOWER.NS": "Power",
    "NTPC.NS": "Power", "POWERGRID.NS": "Power", "TATAPOWER.NS": "Power",
    "JSWENERGY.NS": "Power", "NHPC.NS": "Power", "NLCINDIA.NS": "Power",
    "NTPCGREEN.NS": "Power", "SJVN.NS": "Power", "TORNTPOWER.NS": "Power",
    "CESC.NS": "Power", "RPOWER.NS": "Power",
    # --- Metals & Mining ---
    "ADANIENT.NS": "Metals & Mining", "COALINDIA.NS": "Metals & Mining", "HINDALCO.NS": "Metals & Mining",
    "HINDZINC.NS": "Metals & Mining", "JSWSTEEL.NS": "Metals & Mining", "JINDALSTEL.NS": "Metals & Mining",
    "TATASTEEL.NS": "Metals & Mining", "VEDL.NS": "Metals & Mining", "APLAPOLLO.NS": "Metals & Mining",
    "JSL.NS": "Metals & Mining", "LLOYDSME.NS": "Metals & Mining", "NMDC.NS": "Metals & Mining",
    "NATIONALUM.NS": "Metals & Mining", "SAIL.NS": "Metals & Mining", "HINDCOPPER.NS": "Metals & Mining",
    # --- Realty ---
    "DLF.NS": "Realty", "LODHA.NS": "Realty", "GODREJPROP.NS": "Realty",
    "OBEROIRLTY.NS": "Realty", "PHOENIXLTD.NS": "Realty", "PRESTIGE.NS": "Realty",
    # --- Telecom ---
    "BHARTIARTL.NS": "Telecom", "BHARTIHEXA.NS": "Telecom", "INDUSTOWER.NS": "Telecom",
    "TATACOMM.NS": "Telecom", "IDEA.NS": "Telecom",
    # --- Textiles ---
    "KPRMILL.NS": "Textiles", "PAGEIND.NS": "Textiles",
    # --- Capital Goods ---
    "ABB.NS": "Capital Goods", "BEL.NS": "Capital Goods", "CGPOWER.NS": "Capital Goods",
    "CUMMINSIND.NS": "Capital Goods", "HAL.NS": "Capital Goods", "MAZDOCK.NS": "Capital Goods",
    "ENRIN.NS": "Capital Goods", "SIEMENS.NS": "Capital Goods", "GVT&D.NS": "Capital Goods",
    "POWERINDIA.NS": "Capital Goods", "HONAUT.NS": "Capital Goods", "PREMIERENE.NS": "Capital Goods",
    "SUZLON.NS": "Capital Goods", "WAAREEENER.NS": "Capital Goods",
    # --- Other ---
    "3MINDIA.NS": "Other",
    # --- Added with the Dec 2026 constituent sync ---
    "EMBASSY.NS": "Realty",
    "FACT.NS": "Chemicals",
    "ICICILIFE.NS": "Financial Services",
    "IOB.NS": "Banking",
    "MEESHO.NS": "Consumer Services",
    "VAML.NS": "Metals & Mining",
}

# ---------------------------------------------------------------------------
# Mutual Funds Tab
# ---------------------------------------------------------------------------
# Curated Direct-Plan / Growth-option funds per category, compared on
# returns (computed live from AMFI NAV history via api.mfapi.in), expense
# ratio (live, via the mf.captnemo.in mirror of Kuvera's fund data) and
# exit load (NOT available from any free API - hand-maintained below).
#
# Exit load format: list of (max_holding_days, load_pct) tiers, checked in
# order - the first tier whose max_holding_days >= the holding period
# applies; beyond the last tier the load is nil. [] means no exit load.
# Several funds waive the load on the first 10% (some 8-30%) of units;
# "free_pct" records that for display, but the calculator ignores it
# (conservative: assumes everything sold pays the load).
#
# EXIT LOADS LAST CHECKED: Dec 2026 (AMC pages / factsheets / distributors).
# AMCs change these - re-verify against each scheme's SID/KIM periodically.
MF_EXIT_LOADS_CHECKED = "Dec 2026"

# SEBI-mandated uniform graded exit load for every liquid fund:
# day 1 0.0070%, day 2 0.0065%, ... day 6 0.0045%, day 7 onwards nil.
LIQUID_FUND_EXIT_LOAD = [
    (1, 0.0070), (2, 0.0065), (3, 0.0060), (4, 0.0055), (5, 0.0050), (6, 0.0045),
]
_EQ_1Y = [(365, 1.0)]
# SBI's equity funds since Sep 2025: 0.25% within 30 days, 0.10% from 31-90 days.
_SBI_EQ = [(30, 0.25), (90, 0.10)]

# Typical exit load per category, used for funds whose exit load hasn't
# been checked by hand (shown with "~" and "typical" in the app). Most
# active equity and hybrid funds charge 1% if sold within a year; most
# Nifty 50 index funds charge nothing or a tiny amount for a few days.
MF_TYPICAL_EXIT_LOAD = {
    "Index (Nifty 50)": [],
    "Liquid": LIQUID_FUND_EXIT_LOAD,   # SEBI-mandated, same for every liquid fund
    "_default": _EQ_1Y,
}

# The fund list itself comes from AMFI's daily list of every scheme
# (mutual_funds.load_universe): every direct-plan growth option in the
# categories below. The funds here are the ones whose exit loads were
# checked by hand; they're also the fallback list if AMFI can't be reached.
# Category -> list of funds. "code" is the AMFI scheme code (api.mfapi.in).
MUTUAL_FUNDS = {
    "Large Cap": [
        {"code": 120586, "name": "ICICI Prudential Large Cap Fund", "exit_load": [(30, 1.0)]},
        {"code": 118632, "name": "Nippon India Large Cap Fund", "exit_load": [(7, 1.0)]},
        {"code": 119018, "name": "HDFC Large Cap Fund", "exit_load": _EQ_1Y},
        {"code": 119598, "name": "SBI Large Cap Fund", "exit_load": _EQ_1Y},
        {"code": 120465, "name": "Axis Large Cap Fund", "exit_load": _EQ_1Y},
        {"code": 118825, "name": "Mirae Asset Large Cap Fund", "exit_load": _EQ_1Y},
    ],
    "Large & Mid Cap": [
        {"code": 118834, "name": "Mirae Asset Large & Midcap Fund", "exit_load": _EQ_1Y},
        {"code": 119721, "name": "SBI Large & Midcap Fund", "exit_load": [(30, 0.10)]},
        {"code": 120158, "name": "Kotak Large & Mid Cap Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 130498, "name": "HDFC Large & Mid Cap Fund", "exit_load": _EQ_1Y},
    ],
    "Flexi Cap": [
        {"code": 122639, "name": "Parag Parikh Flexi Cap Fund", "exit_load": [(365, 2.0), (730, 1.0)]},
        {"code": 118955, "name": "HDFC Flexi Cap Fund", "exit_load": _EQ_1Y},
        {"code": 120166, "name": "Kotak Flexi Cap Fund", "exit_load": _EQ_1Y},
        {"code": 120662, "name": "UTI Flexi Cap Fund", "exit_load": _EQ_1Y},
        {"code": 148990, "name": "ICICI Prudential Flexi Cap Fund", "exit_load": [(30, 1.0)]},
    ],
    "Multi Cap": [
        {"code": 118650, "name": "Nippon India Multi Cap Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 149185, "name": "Kotak Multi Cap Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 149882, "name": "SBI MultiCap Fund", "exit_load": _SBI_EQ},
        {"code": 149368, "name": "HDFC Multi Cap Fund", "exit_load": _EQ_1Y},
        {"code": 120599, "name": "ICICI Prudential Multi Cap Fund", "exit_load": [(30, 1.0)]},
    ],
    "Mid Cap": [
        {"code": 118989, "name": "HDFC Mid Cap Fund", "exit_load": _EQ_1Y},
        {"code": 119775, "name": "Kotak Mid Cap Fund", "exit_load": _EQ_1Y},
        {"code": 118668, "name": "Nippon India Growth Mid Cap Fund", "exit_load": [(30, 1.0)]},
        {"code": 120505, "name": "Axis Midcap Fund", "exit_load": [(91, 1.0)], "free_pct": 10},
        {"code": 119716, "name": "SBI Midcap Fund", "exit_load": _SBI_EQ},
    ],
    "Small Cap": [
        {"code": 118778, "name": "Nippon India Small Cap Fund", "exit_load": _EQ_1Y},
        {"code": 125497, "name": "SBI Small Cap Fund", "exit_load": _EQ_1Y},
        {"code": 125354, "name": "Axis Small Cap Fund", "exit_load": _EQ_1Y},
        {"code": 120828, "name": "Quant Small Cap Fund", "exit_load": _EQ_1Y},
        {"code": 130503, "name": "HDFC Small Cap Fund", "exit_load": _EQ_1Y},
        {"code": 147946, "name": "Bandhan Small Cap Fund", "exit_load": _EQ_1Y},
    ],
    "Focused": [
        {"code": 119727, "name": "SBI Focused Fund", "exit_load": _SBI_EQ},
        {"code": 118950, "name": "HDFC Focused Fund", "exit_load": _EQ_1Y},
        {"code": 120722, "name": "ICICI Prudential Focused Fund", "exit_load": _EQ_1Y},
        {"code": 120468, "name": "Axis Focused Fund", "exit_load": _EQ_1Y, "free_pct": 10},
    ],
    "Value / Contra": [
        {"code": 120323, "name": "ICICI Prudential Value Fund", "exit_load": _EQ_1Y},
        {"code": 119835, "name": "SBI Contra Fund", "exit_load": _SBI_EQ},
        {"code": 120348, "name": "Invesco India Contra Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 151113, "name": "HSBC Value Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 118481, "name": "Bandhan Value Fund", "exit_load": _EQ_1Y, "free_pct": 10},
    ],
    "Index (Nifty 50)": [
        {"code": 120716, "name": "UTI Nifty 50 Index Fund", "exit_load": []},
        {"code": 119063, "name": "HDFC Nifty 50 Index Fund", "exit_load": [(3, 0.25)]},
        {"code": 120620, "name": "ICICI Prudential Nifty 50 Index Fund", "exit_load": []},
        {"code": 149039, "name": "Navi Nifty 50 Index Fund", "exit_load": []},
        {"code": 118741, "name": "Nippon India Index Fund - Nifty 50 Plan", "exit_load": []},
        {"code": 118482, "name": "Bandhan Nifty 50 Index Fund", "exit_load": []},
    ],
    "Aggressive Hybrid": [
        {"code": 119609, "name": "SBI Aggressive Hybrid Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 120251, "name": "ICICI Prudential Aggressive Hybrid Fund", "exit_load": _EQ_1Y, "free_pct": 30},
        {"code": 119062, "name": "HDFC Aggressive Hybrid Fund", "exit_load": _EQ_1Y, "free_pct": 15},
        {"code": 119019, "name": "DSP Aggressive Hybrid Fund", "exit_load": _EQ_1Y},
        {"code": 118272, "name": "Canara Robeco Aggressive Hybrid Fund", "exit_load": _EQ_1Y, "free_pct": 10},
    ],
    "Balanced Advantage": [
        {"code": 118968, "name": "HDFC Balanced Advantage Fund", "exit_load": _EQ_1Y, "free_pct": 15},
        {"code": 120377, "name": "ICICI Prudential Balanced Advantage Fund", "exit_load": _EQ_1Y, "free_pct": 30},
        {"code": 149134, "name": "SBI Balanced Advantage Fund", "exit_load": _EQ_1Y, "free_pct": 10},
        {"code": 144335, "name": "Kotak Balanced Advantage Fund", "exit_load": [(180, 1.0)], "free_pct": 8},
    ],
    "ELSS (Tax Saver)": [
        # 3-year statutory lock-in per instalment instead of an exit load.
        {"code": 135781, "name": "Mirae Asset ELSS Tax Saver Fund", "exit_load": [], "lock_in_years": 3},
        {"code": 120847, "name": "Quant ELSS Tax Saver Fund", "exit_load": [], "lock_in_years": 3},
        {"code": 119242, "name": "DSP ELSS Tax Saver Fund", "exit_load": [], "lock_in_years": 3},
        {"code": 147481, "name": "Parag Parikh ELSS Tax Saver Fund", "exit_load": [], "lock_in_years": 3},
    ],
    "Liquid": [
        {"code": 143269, "name": "Parag Parikh Liquid Fund", "exit_load": LIQUID_FUND_EXIT_LOAD},
        {"code": 119091, "name": "HDFC Liquid Fund", "exit_load": LIQUID_FUND_EXIT_LOAD},
        {"code": 119800, "name": "SBI Liquid Fund", "exit_load": LIQUID_FUND_EXIT_LOAD},
        {"code": 120197, "name": "ICICI Prudential Liquid Fund", "exit_load": LIQUID_FUND_EXIT_LOAD},
        {"code": 120389, "name": "Axis Liquid Fund", "exit_load": LIQUID_FUND_EXIT_LOAD},
    ],
}
LIQUID_CATEGORY = "Liquid"

MF_NAV_CACHE_TTL = 6 * 3600        # NAVs publish once a day
MF_DETAILS_CACHE_TTL = 24 * 3600   # expense ratios update monthly
MF_UNIVERSE_CACHE_TTL = 24 * 3600  # AMFI's list of all schemes
