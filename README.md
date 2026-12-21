# SwingEdge: NSE dip-buying screen

SwingEdge is a Streamlit web app that finds **Indian stocks (NSE) that have dipped from a recent high and are starting to turn back up**. It gives a daily shortlist of 15 dips to buy, with a **+8.5% target** for each. You decide when to sell.

It scans the **Nifty 100 + Nifty Midcap 150** (about 250 stocks) on **daily candles**.

> Not investment advice. This is a personal research tool. All results below are backtests, and live results can differ.

---

## What it does

| Tab | What you get |
|---|---|
| 📋 **Shortlist** | Today's top 15 dips with a score out of 100, price → +8.5% target, an AI "why it dropped" line, a "Today at a glance" box, and a 🔥 **weak-market banner** in weeks when dip-buying has historically worked best |
| 🧪 **Tracked picks** (inside Shortlist) | New dip rankings recorded daily next to the live score, so they can be compared on real data |
| 💰 **Mutual Funds** | Compare any AMFI fund, returns calculator, exit loads, fund overlap check |
| 🧭 **Portfolio Analyzer** | Mutual-fund portfolio check-up, next-investment plan, AI review |
| 🎯 **Custom Analysis** | Score any NSE stock on demand, with an AI write-up |
| 🤖 **ML Predictions** | Experimental models and the safety check card: live score vs the tracked alternatives |

## How the score works (out of 100)

| Part | Max points | What it rewards |
|---|---|---|
| MACD turning up | 30 | Momentum turning back up after the fall |
| Swing potential | 30 | Stocks that have recently swung 7.5%+ (room to reach the target) |
| RSI recovering | 25 | Oversold (RSI ≤ 35) and starting to recover |
| Fibonacci level | 10 | Price near a key retracement level |
| Sector tailwind | 5 | Sector moving up |

The full formula, every setting and the KPIs are in [APP_DOCUMENTATION.md](APP_DOCUMENTATION.md).

## What the 10-year tests found (2016 – 2026)

All tests used the real index members on each date (no survivor bias) and the same trade rules: buy at the next open, sell at +8% or after 63 sessions, 0.45% charges. Figures are per 100 trades of ₹10,000, on years the models never saw (2018 – Sep 2026).

| | ₹ per 100 trades | Winners per 100 |
|---|---|---|
| Live score (the Shortlist) | 10,834 | 65 |
| Random dips | 8,179 | 65 |
| **New ranking: trees + earnings surprise** (tracked) | **18,470** | **69** |

### ✅ Worked (in the app)
- **Buy more in weak-market weeks.** When fewer than 40% of the stocks are above their 200-day average, dips made about **₹45,000 per 100 trades** against about ₹12,000 in normal weeks; twice the money in those weeks added about ₹5.9 lakh, better in every period. The Shortlist shows a 🔥 banner then.
- **Max 3 picks per sector:** +₹1,072 per 100 trades; the worst week softened from −32.6% to −27.3%.
- **Skip stocks listed under 2 years ago** (new listings, demergers): +₹1,296 per 100 trades, also better in the unused 2016–17 years.

### 🧪 Promising (tracked live, not yet used)
- **Trees + earnings surprise ranking:** ₹18,470 vs ₹10,834 per 100 trades; failed the bar only because of 2018.

### ❌ Didn't work
4-hour candles, skipping results weeks, averaging rankings, training on Nifty 500, skipping weak weeks, analyst ratings (no data), news and promoter pledges, sector-wide dips, sliding position sizes, bounce-back record, crash-risk filter, fastest-profit ranking, P/E vs own history, index exits, India VIX, monthly retraining, global sell-offs.

The full scorecard is in section 10E of [APP_DOCUMENTATION.md](APP_DOCUMENTATION.md).

## Run it locally

Requires Python 3.11+.

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env           # then fill in LLM_API_KEY
streamlit run app.py
```

### Settings (`.env` locally, Streamlit secrets online)

| Setting | Needed? | What it is |
|---|---|---|
| `LLM_API_KEY` | For AI write-ups | A free key from [console.groq.com](https://console.groq.com/keys) |
| `LLM_API_URL` | Optional | Defaults to Groq's chat completions URL |
| `LLM_MODEL` | Optional | Defaults to `openai/gpt-oss-120b` (if a model is retired, the app retries with this one) |
| `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` | Optional | Cloud database, so data survives Streamlit Cloud restarts; blank = local SQLite |
| `AUTH_ENABLED`, `AUTH_MAX_USERS`, `AUTH_ADMIN_EMAILS` | Optional | Google sign-in; see `.env.example` and `.streamlit/secrets.toml.example` |

The stock shortlist works without an AI key; only the AI write-ups need it.

## Hands-free running (GitHub Actions)

| Workflow | What it does |
|---|---|
| `daily-scan.yml` | Runs the scan, AI commentary and tracking each trading day (`python daily_job.py`) |
| `weekly-backup.yml` | Backs up trading tables (no tables holding emails) |
| `weekly-parity.yml` | Checks the tracked trees + surprise list matches the backtest code |
| `monthly-verdict.yml` | Monthly safety check of trees + surprise vs the live score |

They need the same settings added as repository secrets.

## Project layout

| File / folder | Purpose |
|---|---|
| `app.py` | The Streamlit app (all tabs) |
| `scheduler.py` | Scan pipeline: scan → score → AI → save, then background tracking |
| `ta_engine.py` | Price download (Yahoo Finance) and indicators |
| `strategy.py` | The score and the shortlist (max 3 per sector, skips recent listings) |
| `listing.py`, `listing_dates.json` | First trading dates for the recent-listing rule |
| `config.py` | All settings and the stock universe |
| `ai_analyst.py` | AI write-ups (any OpenAI-compatible API) |
| `db_handler.py` | SQLite / Turso storage |
| `daily_job.py` | Command-line jobs for GitHub Actions (scan, backup, verdict, parity) |
| `mutual_funds.py`, `mf_portfolio.py`, `mf_holdings.py` | Mutual Funds and Portfolio Analyzer |
| `ml/dip_rank.py` | The new dip rankings (weighted, trees + earnings surprise) and market breadth |
| `ml/shadow_picks.py` | Daily tracking of the alternative lists and their results |
| `ml/models/` | Trained models |
| `APP_DOCUMENTATION.md` | Full documentation: formula, KPIs, every test and its result |

## Retraining the dip rankings

The models were trained on data up to September 2026 and should be retrained about once a year:

```bash
python -m ml.dip_rank --train <rows.pkl>
```

The rows file comes from the 10-year research scripts described in section 10D of [APP_DOCUMENTATION.md](APP_DOCUMENTATION.md).
