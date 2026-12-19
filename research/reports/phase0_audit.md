# Phase 0 – Audit (19 Dec 2026)

Script: `python -m research.audit.phase0_audit` (read-only). Data now lives in `%USERPROFILE%\SwingEdgeData`
(see `research/paths.py`), copied out of a temporary folder that Windows could have wiped at any time.

## 1. Where things are, and what was missing

| Piece | Where it was | Status now |
|---|---|---|
| 10-year backtest engine (live score on past members, trade results) | temp folder only (`long_backtest.py`) | archived in `research/legacy/`, data paths point to `SwingEdgeData` |
| Shared test helpers (picks, ₹/100, block bootstrap, periods) | temp folder only (`long_lib.py`) | archived; replaced by `research/harness.py` in Phase 1 |
| Model inputs builder (uses the app's own `ml/dip_rank.build_inputs`) | temp folder only (`rank_rows_live2.py`) | archived |
| Year-by-year training of trees + surprise | temp folder only (`mkt_filter.py`, `surprise_test.py`) | archived |
| Live model + training code | repo (`ml/dip_rank.py`) | unchanged |
| Downloaders (Yahoo prices, results dates, Nifty 500, NSE delivery/F&O, BSE filings, screener yearly data) | temp folder only | archived |
| Data (prices 2014–2026, past index members, results dates, BSE filings, NSE files, screener) | temp folder only (746 MB) | copied to `SwingEdgeData` |
| Final test tables (one row per date × stock, 124,973 rows) | temp folder only | copied |

Still missing:
- **27 companies** that were in the Nifty 100 / Midcap 150 but have no Yahoo prices (merged or delisted): 3.2% of
  stock-dates on test days. Several later collapsed (DHFL, Reliance Capital, Dhani, Syndicate/Allahabad/Corporation/
  Oriental/Vijaya Bank), so the backtest is slightly too rosy. Full list: `SwingEdgeData\audit_missing_companies.csv`.
  → Phase 2 rebuilds them from NSE bhavcopy.
- **No record of the exact package versions** used for the December runs (XGBoost results can shift slightly
  between versions). Phase 1 writes them into every harness report.
- The old scripts were run by hand in a fixed order; there was no single "rebuild everything" script.

## 2. Look-ahead leak checks

| Check | Finding | Size | Fix |
|---|---|---|---|
| **Sector map** | The backtest uses *today's* `SECTOR_MAP`. **117 of 401 past stocks aren't in it and are scored as sector "Other"** (16.8% of rows). Being in "Other" mostly means "left the index later": that is future information. It changes the sector points and lumps those stocks into one sector for the max-3-per-sector rule. | Medium. Affects the live score's sector points and every Shortlist-rules test. | Phase 2: give the 117 their real sectors (industry at the time), rerun the baselines. |
| **Results dates** (earnings surprise) | Compared 5,188 Yahoo results dates (2022+) with the BSE filing time. 96.3% same day, 1.6% Yahoo later (safe), **1.9% Yahoo one day early**, 0.2% two or more days early. The early ones are mostly Yahoo entries with no time (stored as 05:30 IST = midnight), treated as known before the market closed when the filing came after the close. | Small: a surprise figure is used one day before it was public on ~2% of results. | Phase 2: a result is "known" from the later of Yahoo's and BSE's time; Yahoo entries without a time count from the next day. |
| **Fundamentals lag** | The tests assume yearly results are usable 75 days after 31 March. BSE filings 2021–26: median day 42, but **3.8% of company-years were later than day 75** (max 136). Also, P/E rescales old profit by *today's* share count. | Small. Only affects the bad-fundamentals test (−10 rule). | Use the real BSE filing date where known; otherwise day 75. Share count: note only. |
| **Index membership** | 0 of 124,973 test rows are outside the stock's membership dates. Changes apply from the effective date. | None | – |
| **Listing dates** | Yahoo's first price matches NSE's listing date for all 407 companies checked. The "skip listings under 2 years" rule agrees with NSE's dates on 99.7% of rows. | None | – |
| **Training gap** | Models are trained only on dips ≥100 calendar days before the test year. A trade can last 64 sessions, which spanned **up to 103 calendar days** (holidays). | Tiny: a few training trades finish up to 3 days into the test year. | Phase 2: gap 110 days. |
| **Dividends in prices** | Yahoo prices are dividend-adjusted. Trades over an ex-dividend date look slightly better than reality. | Small (~1% a year of dividends). | Phase 2 measures it against NSE's raw prices. |

## 3. +8% vs +8.5%

The app tells you to sell at **+8.5%** (GTT target), but every test and the live tracking use **+8%**.

| Place | Uses | Kind |
|---|---|---|
| All research data (`ret8`, `hit8`, `days8` in every test table) | +8% | Backtests |
| `ml/dip_rank.py` training target (result clipped at +0.08) and docstring | +8% | Tracked model |
| `ml/shadow_picks.py` (`TARGET_PCT = 0.08`, "hit +8%" labels) | +8% | Live tracking of the Shortlist and the two rankings, and the March 2027 verdict |
| `ml/labeling.py` (`TAKE_PROFIT_PCT = 0.08`), `ml/backfill.py`, `ml/infer.py` text | +8% | Older ML Predictions tab model |
| `daily_job.py:160`, `app.py:3433` ("sell at +8%") | +8% | Text shown to you |
| `README.md`, `APP_DOCUMENTATION.md` (≈50 mentions) | +8% | Docs |
| **`expectations.json`** ("What to expect" box) | computed at **+8%**, but the box says "reached **+8.5%**" | **Mismatch shown to you** |
| `app.py` GTT target, Shortlist "+8.5% Target" column, `daily_job.py` GTT, `my_trades.py` | +8.5% | What you actually trade |
| `config.SWING_TARGET_PCT = 0.075` | 7.5% | Score part ("can this stock swing 7–8%?"), not the exit – leave |

→ Phase 2 moves research, tracking, the "What to expect" numbers and the text to +8.5%. The older ML Predictions model
(`ml/labeling.py`) is a separate model whose labels would need a retrain; it is listed, not changed.
