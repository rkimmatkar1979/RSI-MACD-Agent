# SwingEdge – Full App Documentation

*Last updated: 14 December 2026*

> **For an AI assistant reading this:** this file is a complete briefing on the SwingEdge app. It covers the owner's goal, how the app works, the exact scoring formula, the current performance numbers (KPIs) and what has already been tested. Read section 1 first: it lists the rules the owner cares about most. Explain things to the owner in **plain words**, with examples and rupee amounts. Avoid jargon. If you must use a technical term, explain it.

---

## Contents

1. [The owner's objective and ground rules](#1-the-owners-objective-and-ground-rules)
2. [What the app is](#2-what-the-app-is)
3. [Which stocks it scans](#3-which-stocks-it-scans)
4. [How a scan works, step by step](#4-how-a-scan-works-step-by-step)
5. [The scoring formula (out of 100)](#5-the-scoring-formula-out-of-100)
6. [How the top 15 shortlist is made](#6-how-the-top-15-shortlist-is-made)
7. [The app's screens (tabs) and features](#7-the-apps-screens-tabs-and-features)
    - [7B. Hands-free running (GitHub Actions)](#7b-hands-free-running-github-actions)
8. [Current KPIs: how well the method performs](#8-current-kpis-how-well-the-method-performs)
9. [How the KPIs were measured](#9-how-the-kpis-were-measured)
10. [What has already been tested (don't re-suggest these)](#10-what-has-already-been-tested-dont-re-suggest-these)
    - [10B. ML and combined-score tests](#10b-ml-and-combined-score-tests-december-2026)
    - [10C. Current state](#10c-current-state-9-december-2026)
    - [10D. 10-year tests and new dip rankings](#10d-10-year-tests-and-new-dip-rankings-december-2026)
    - [10E. Scorecard: what worked and what didn't](#10e-scorecard-what-worked-and-what-didnt-december-2026)
11. [Settings reference](#11-settings-reference)
12. [Files and code map](#12-files-and-code-map)
13. [Known limitations and small issues](#13-known-limitations-and-small-issues)
14. [Glossary](#14-glossary)

---

## 1. The owner's objective and ground rules

### The objective

SwingEdge is a **dip-buying entry screen** for Indian stocks (NSE).

- It finds stocks that have **fallen from a recent high and are starting to turn back up**.
- It tells the owner **what to buy**. The owner decides **when to sell**.
- The target is roughly **+8% to +9% per trade**.
- **There is no fixed holding period.** Reaching the target can take 3 weeks or 4–5 months, depending on the stock.

### Ground rules (important)

1. **Never change what the app is for.** It is a dip-buying app.
   - Do **not** suggest turning it into a momentum or trend-following app (buying stocks that are already running up).
   - Do **not** add signals that reward stocks for already outperforming.
2. **Use daily candles only.** No weekly or intraday timeframes.
3. **Signals are read together.** A good dip is one where several things line up at once:
   - RSI is low and recovering;
   - MACD is turning up;
   - there is room to climb;
   - the sector is helping.

   Fibonacci matters least. Never judge or drop a part of the score just because it looks slightly weak on its own.
4. **Don't fix one holding period.** When judging results, look at whether and how fast stocks reach +8%, not at a single fixed date.
5. **Reply properly before acting.** When the owner explains a view, answer it first. Don't run tests or change code unless asked.
6. **Explain in plain language.** Use examples, "out of 100" counts and rupee amounts (for example "₹10,000 per trade"). Say what every number means and where it comes from.
7. **Any change to the score must be tested** with the same method as section 9, including a check on the later period (2025–2026), before it goes into the app.

---

## 2. What the app is

| Item | Detail |
|---|---|
| Type | Web app (dashboard) |
| Built with | Python + **Streamlit** |
| Price data | **Yahoo Finance** (`yfinance`): daily candles, last 1 year per stock |
| Indicators | RSI, MACD, Fibonacci levels, swing size, sector trend, all calculated in the app |
| AI write-ups | Any OpenAI-compatible LLM API (default: Groq, model `openai/gpt-oss-120b`) |
| Storage | SQLite file (`trading_agent.db`) locally, or **Turso** cloud database when its settings are present |
| Login | Optional Google login. Admin emails get extra tabs. |
| Hosting | Streamlit Community Cloud, deployed from the `main` branch on GitHub (`rkimmatkar1979/RSI-MACD-Agent`) |
| Code changes | Made on a branch, then merged into `main` with a pull request. The website updates from `main`. |

---

## 3. Which stocks it scans

| Group | How many | Notes |
|---|---|---|
| Nifty 100 | 100 | The 100 largest NSE companies – minus any priced under ₹100 |
| Nifty Midcap 150 | 150 | The next 150 by size – minus any priced under ₹100 |
| Nifty Smallcap 50 (fill-ins) | as many as were removed | Replace the under-₹100 stocks, largest company first |
| Gold ETF – `TATAGOLD.NS` | 1 | Always shown on the shortlist |
| Silver ETF – `TATSILV.NS` | 1 | Always shown on the shortlist |
| **Total** | **252** | |

- The stock lists match NSE's official files as of **8 December 2026**, and have to be updated by hand when NSE changes an index.
- Every stock is mapped to a sector (Banking, IT, Pharma and so on) in `SECTOR_MAP` in `config.py`.
- The owner decided to stay at 250 stocks for now.
- **Under-₹100 rule** (`SCAN_MIN_PRICE = 100`, owner's rule since 16 December 2026): at every full scan, Nifty 100 / Midcap 150 stocks whose last close is under ₹100 are taken out of the scan list, and the same number of Nifty Smallcap 50 stocks take their place: the first ones in `SMALLCAP_FILL_ORDER` (largest market cap first, as of 16 Dec 2026) that are themselves ₹100 or more. The list stays at 250 stocks + Gold/Silver. Gold and Silver ETFs are never removed. It's checked on each scan's prices, so a stock that crosses back over ₹100 returns by itself. A full scan therefore downloads 298 tickers (`SCAN_CANDIDATES`: the 252 + the 46 Smallcap 50 reserve) and keeps 252. The removed stocks also leave the sector averages. On 16 Dec 2026, 13 stocks were under ₹100 (IDEA, YESBANK, IOB, SUZLON, NMDC, NHPC, IRFC, BAJAJHFL, VMM, NTPCGREEN, IDFCFIRSTB, GMRAIRPORT, MAHABANK).

---

## 4. How a scan works, step by step

A scan runs in one of four ways. **Automatic scans are currently switched OFF** (`DAILY_AUTO_SCAN = False` in `config.py`): the owner scans by hand. Set it to `True` to turn the first two back on.
- **scheduled, every weekday at about 16:30 IST**, by a GitHub Actions job (`.github/workflows/daily-scan.yml` → `python daily_job.py scan`). Nobody needs to open the app. See section 7B.
- **as a fallback**, when someone opens the app after 18:00 IST on a trading day and no scan exists for that date yet. It never auto-scans during market hours, so a morning visit can't save an intraday scan in place of the closing one.
- **by hand**, with the **🔍 Run Full Scan Now** button in the sidebar;
- **from the command line**, with `python scheduler.py`.

Only one scan runs at a time: a 2-minute lock file stops a double page refresh from starting two automatic scans, and a second scan request while one is running is refused. Each stock's download is tried twice with a short pause, and one stock failing never stops the scan.

The steps:

1. **Download prices.** The last 1 year of daily candles for all 252 tickers.
2. **Calculate indicators** for every stock (`ta_engine.analyze_ticker`): RSI(14), MACD(12, 26, 9), Fibonacci levels over 90 days, swing sizes, 10-day return, volume and more.
3. **Sector trend.** For each sector, the average 10-day return of all its stocks in the scan.
4. **Score every stock out of 100** (`strategy.score_setup`). See section 5.
5. **Build the shortlist.** The top 15 scores, plus Gold and Silver. See section 6. Stocks with equal scores keep the scan list's order, so the same prices always give the same list. (Before 17 Dec 2026 a tie went to whichever stock's download finished first, so a tie at 15th place could flip between two scans.)
6. **AI commentary.** The LLM writes a short plan (entry, stop-loss, target) for each of the top 15. It uses the technical numbers, recent news headlines and company basics (promoter holding, revenue and profit trend). The sector outlook is written at the same time, not after it.
7. **Save** the results to the database. Only the last 5 scan dates are kept.

### Speed (measured 17 December 2026)

| Part | Time | Notes |
|---|---|---|
| Price downloads + indicators, ~300 stocks | 16–26 s | Yahoo's speed sets this, and it varies a lot between runs. One bulk download and chunked downloads were both tried: no faster, so not used |
| AI write-ups + sector outlook | ~15 s | Run side by side (was 11.5 s + 4.9 s one after the other) |
| Earnings dates for the 250 (tracked lists; Score v2 when on) | ~63 s first time, ~2 s again the same day | Kept for 6 hours (`ml/dip_rank.py`). More threads don't help: Yahoo limits it |
| Page, first open after the app wakes up | ~5 s (was ~17 s) | Its slow look-ups (index, results dates, NSE price bands, the top stock's prices and company basics) now start together when the scan loads (`_warm_page_data` in `app.py`), and scikit-learn only loads when ML code needs it |
| Page, later opens and clicks | ~1–3 s | Everything is cached |

---

## 5. The scoring formula (out of 100)

Every stock gets points from five checks. All the numbers come from `config.py`, and the code is in `strategy.score_setup()`.

| # | Check | Max points | Setting name |
|---|---|---|---|
| 1 | MACD turning up | **30** | `SCORE_MACD_PROXIMITY` (early sign: `SCORE_MACD_EARLY` = 15) |
| 2 | Swing potential | **30** | `SCORE_SWING_POTENTIAL` |
| 3 | RSI recovering | **25** | `SCORE_RSI_EXTREME` |
| 4 | Fibonacci level | **10** | `SCORE_FIB_KEY_LEVEL` (other levels: `SCORE_FIB_OTHER_LEVEL` = 5) |
| 5 | Sector tailwind | **5** | `SCORE_SECTOR_TREND` |
| | **Total** | **100** | |

### 5.1 MACD turning up (max 30)

MACD compares a fast moving average of the price with a slow one. When the MACD line crosses **above** its signal line, a fall is usually ending.

- **Crossed above in the last 10 days:**
  > points = 30 × (1 − days since cross ÷ 10) × extension factor

  So a cross today gives 30, 2 days ago gives 24, 5 days ago gives 15, and 10 days or more gives 0.
- **Extension factor:** if the MACD line is already above zero, the stock may already be mid-rally, so points are cut.
  > extension factor = 1 − (MACD line ÷ the stock's typical histogram size), kept between 0 and 1

  If the MACD line is at or below zero, there is no cut.
- **No cross yet, but the histogram is below zero and has risen over the last 5 sessions** (an early sign): **15 points**.
- **Otherwise:** 0.

### 5.2 Swing potential (max 30)

Asks: can this stock realistically climb about 8% from here?

- **Room to climb** = (90-day high − today's price) ÷ today's price.
- **Track record** = the median size of this stock's up-moves over the last 63 sessions. An up-move counts once the price turns by at least 4% (a "zigzag" scan).
- **Swing number** = 0.6 × room to climb + 0.4 × track record.
- **Points** = 30 × swing number ÷ 7.5%, capped at 30. So a swing number of 7.5% or more gives the full 30.

### 5.3 RSI recovering (max 25)

RSI(14) runs from 0 to 100.

- **Gate:** RSI must be **below 50 AND higher than yesterday**. If it's low but still falling, or 50 and above: 0.
- **Points once through the gate:**
  - RSI ≤ 35: 25.
  - RSI between 35 and 50: 25 × (50 − RSI) ÷ 15. For example, RSI 40 gives 16.7 and RSI 45 gives 8.3.

### 5.4 Fibonacci level (max 10)

Uses the lowest low and highest high of the last **90 sessions**. The levels are 23.6%, 38.2%, 50% and 61.8% of the way down from the high (plus 0% and 100%).

- Price within **1%** of the **50% or 61.8%** level: **10**.
- Price within 1% of any other level: **5**.
- **Only a real pullback scores.** The 90-day low must have come **before** the 90-day high, meaning the stock went up first and is now pulling back, so the level is support.
  - If the high came first, the stock has been falling, and the level is a ceiling for any bounce. It scores **0**, and the reasons explain why.
  - This rule was added on 8 December 2026 after testing.
- **What the data says (re-checked 17 Dec 2026, dips 5%+ below the 90-day high, 2018 – Sep 2026, per 100 trades of ₹10,000):** near the 50% / 61.8% level ₹6,195 (61 winners); near another level ₹13,484 (66); not near any level ₹11,548 (67). Deep losers about the same (9–10 per 100). Mixed by period: better in 2021–24, worse in 2019–20 and 2025–26. Taking the Fib points out of the Score entirely would have made +₹716 per 100 trades (19% of picks change), well under the +₹2,000 pass bar, so the part stays at its small weight. The usual idea (buyers step in where earlier rallies paused) doesn't show up in this data; a 61.8% pullback is the deepest level, so it often means the rally itself is failing.

### 5.5 Sector tailwind (max 5)

- The sector's average 10-day return must be **≥ +1.5%**, **and** the stock must already show a turn: RSI points, a MACD cross or the MACD early sign.
- If both are true: **5**. Otherwise 0.

### 5.5b Bad fundamentals (points off: −10 each, since 18 Dec 2026)

The owner's rule: discourage companies with weak fundamentals. **10 points come off the Score for each** of these (`SCORE_FUND_PENALTY = 10`):
- **High debt:** debt more than 1.5× the company's own money (equity) (`FUND_MAX_DEBT_EQUITY`). Not applied to Banking / Financial Services, where borrowing is the business.
- **Loss-making:** a net loss over the last 12 months.
- **Expensive:** P/E more than 2× the median P/E of its sector among the stocks scanned that day (`FUND_MAX_PE_VS_SECTOR`). Not counted on top of a loss (a loss has no P/E).

Data is Yahoo's (trailing P/E, debt/equity, last-12-month profit), looked up once a day for every scanned stock (~12 s, after the prices) and cached; a stock with no data loses no points. On 18 Dec 2026, 65 of 296 stocks lost points (46 expensive, 14 high debt, 9 loss-making; 4 lost 20), and 4 of the top 15 changed (ADANIGREEN, JUBLFOOD, JSWENERGY and PAYTM made way for SUPREMEIND, UPL, INDUSTOWER and INFY). The stock panel says how many points came off and why, the Heads-up column shows `⚠️ −10`, and the score breakdown chart draws the points off as a grey bar left of zero.

**Why:** on 10 years of yearly results (2016 – Sep 2026, section 10D), dips with any of the three made less money (₹13,068 vs ₹15,851 per 100 trades) and lost more than 15% more often (10.4 vs 8.5 per 100). They were **not** slower to reach +8% (33 days vs 35 on average). About 1 in 3 picks of any kind isn't out by day 63. On the top 15 the rule added **+₹1,283 per 100 trades** (z 1.60) and cut deep losers 8.5 → 8.0, below the +₹2,000 pass bar; adopted as the owner's rule. Score v2 (off) gets the same points off its 0-100 place.

### 5.6 Volume

Volume is shown on screen but **adds no points**. Adding it was tested, and it didn't help.

### 5.7 Worked example

| Check | Stock data | Points |
|---|---|---|
| MACD | Crossed 2 days ago; MACD line below zero | 30 × 0.8 = **24** |
| Swing | 6% below its 90-day high; usual up-move 9% → 0.6×6 + 0.4×9 = 7.2% | 30 × 7.2/7.5 = **28.8** |
| RSI | 40 and rising | 25 × 10/15 = **16.7** |
| Fibonacci | 0.5% from the 61.8% level; the low came before the high | **10** |
| Sector | Sector +2% in 10 days, and the stock is turning | **5** |
| **Total** | | **84.5** |

---

## 6. How the top 15 shortlist is made

1. Score all 250 stocks (stocks under ₹100 are already out of the list and replaced by Smallcap 50 stocks, see section 3).
2. Remove any stock scoring **below 20** (`SHORTLIST_MIN_SCORE`).
3. Sort from highest to lowest score.
4. Keep the **top 15** (`SHORTLIST_MAX_SIZE = 15`), with **at most 3 from any one sector** (`SHORTLIST_MAX_PER_SECTOR = 3`, since 14 December 2026): a 4th stock from a full sector is skipped and the next best stock from another sector takes its place. Scores are unchanged. On the 10-year test (2018 – Sep 2026) the cap added about ₹1,072 per 100 trades of ₹10,000 (z 1.94, better in 4 of 5 periods) and softened the worst week from −32.6% to −27.3%; before it, 55% of weeks had more than 3 picks from one sector. The shadow-tracked "live" list uses the same cap.
5. **Skip recent listings** (`SHORTLIST_SKIP_LISTED_UNDER_DAYS = 730`, since 14 December 2026): stocks first traded under 2 years ago (new listings and demergers, from `listing_dates.json` via `listing.py`) are left out and the next best stock takes their place. Their dips did worse, also in the unused 2016–17 years; with the sector cap, skipping them added about ₹1,296 per 100 trades (z 2.53, better in 4 of 5 periods). The shadow-tracked "live" list uses the same rule.
6. **Always add Gold and Silver**, whatever their score or price.
7. The AI writes a plan for each of the top 15 (`AI_TOP_PICKS_COUNT = 15`).

In past data, the 15 picks typically scored **60 to 70** (lowest about 42, highest about 90).

### Score v2 (built 17 December 2026, switched OFF)

`SCORE_V2_ENABLED = False` in `config.py`; the code is in `score_v2.py`. When switched on, the Score becomes the **trees + surprise** model's place among today's dips, as 0–100 (100 = the model's best dip today). It is the same model as the "New: trees + surprise" test list (`ml/dip_rank.py`).
- Only stocks at least 5% below their 90-day high get a Score v2 (the dips the model was trained on), so only they can make the Shortlist.
- All Shortlist rules stay: under-₹100 swap, score ≥ 20, skip new listings, max 3 per sector, top 15, Gold/Silver always shown, sell at +8% within about 3 months.
- The page still shows one Score, ranked by it. The stock panel adds a line like "Score v2: #4 of today's 175 dips · old Score 30/100". The plain reasons and the breakdown bars still show the old Score's RSI / MACD / Fib / swing / sector points, so the setup can still be read.
- **Safety:** if the model, the earnings data (needed for at least half the stocks) or anything else fails, the scan uses the normal Score by itself.
- **Why:** 10-year backtest 2018 – Sep 2026: ₹18,470 vs ₹13,631 per 100 trades of ₹10,000 for the current Shortlist, with more winners (69 vs 65 per 100). It lost in 2018, its first test year.
- **Decision rule (changed 20 Dec 2026; replaces the March 2027 "75 trades" race):** whether to switch rests on the **9-year backtest** (about 430 weeks), because a few months of live trades can't settle it: the old rule (switch if trees + surprise made more money with no more deep losers after 75 live trades) picked the truly better list only 44% of the time, and a third of the time it would have picked a list with no edge (`research/reports/phase4_verdict_power.md`). Live tracking is now a **safety check** only, with two parts:
  1. **Weekly match check** (`weekly-parity.yml`, Saturday): the last 4 weeks' tracked trees + surprise lists are rebuilt from price history the way the backtest does it. At least 12 of the 15 picks must match, or the run fails and GitHub emails you. First run (17 Dec 2026 list): 14 of 15 matched.
  2. **Disaster stop** (ML tab card and the monthly issue): once trees + surprise has 20 finished weeks, if over the last 20 it trails the live score by more than **₹4,900 per 100 trades** or has **3+ more deep losers per 100 trades**, switch back to the live score (`SCORE_V2_ENABLED = False`) until it is checked. Results that bad came in fewer than 1 in 10 of the 20-week spells in 2018 – Sep 2026.
  - Latest backtest (Phase 2, all data fixes, +8.5% exit): ₹17,601 vs ₹10,871 per 100 trades for the live score, fewer deep losers (9.0 vs 10.2 per 100), ahead in 4 of 5 periods but behind in 2018; z 2.59, under the 3.05 pass bar. To switch: set `SCORE_V2_ENABLED = True` and push.
- **First check (17 Dec 2026):** one real scan with it on ranked 175 dips with earnings data for 97% of stocks. 12 of its 15 picks matched the tracked trees + surprise list; the other 3 differ only because of the Shortlist rules. It shared just 1 stock with the normal Score's list that day.

---

## 7. The app's screens (tabs) and features

### Sidebar
- **🔍 Run Full Scan Now** button.
- A date picker to view earlier scans (the last 5 are kept).
- A **Strategy Parameters** box that shows the current settings.
- Log in and log out, when login is turned on.

### Context bar, above the tabs
Shows the overall market mood: **Risk-On, Risk-Off or Mixed**. It's based on the Nifty 50's 5-day move (threshold 0.5%) and how many sectors are moving the same way.

### 📋 Shortlist tab (main screen, everyone sees it)
Laid out for quick daily use, including on a phone. Top to bottom:

1. **Health bar:** `Last scan: <time> | Loaded: <X>/<total> stocks | ML-2: ✅ Ready / ⏳ Computing`. It turns into a yellow warning if more than 5 stocks didn't load or ML-2 failed.
   - **Data check** (18 Dec 2026): after every scan the app notes each stock's newest price date and its last day's move. The health bar adds `Prices up to <date>: all current` (or `: N old`, `N odd jumps`); a **🔎 Data check details** box lists stocks whose newest price is older than the rest (Yahoo missed a session or stopped updating, as happened to Tata Motors), stocks that moved more than 20% in a day (`DATA_JUMP_PCT`; NSE caps most stocks at 20%, so usually a data error), and stocks that didn't load. More than 5 old prices turns the bar yellow. Information only: these stocks are still scored. Saved with the scan (`scans.data_issues`).
   - **🔥 Weak-market banner** (only in weak weeks): when fewer than 40% of the scanned stocks are above their 200-day average, a green banner says it is a good week to buy more dips, with the 10-year numbers (section 10D). It is worked out by the background job after each full scan (`market_state` table) and disappears in normal weeks. Information only: the list is ranked the same.
   - **☀️ Today at a glance** box, for a quick morning check with no scrolling: the market mood with the strongest and weakest sector, the **top 3 dips** (by score) with price → +8.5% target and their 📰 line, **Needs attention** (the heads-up flags and sector crowding, up to 6) and your ⭐ pinned stocks. Information only: it repeats numbers shown elsewhere.
2. **Search, sector filter and three switches:** 🖥️ **Split view** (on by default), 📱 **Card view**, **Show all columns**.
   - A **⚖️ heads-up line** appears when 4 or more shortlisted stocks share a sector.
3. **Shortlist table** of the top 15 plus Gold and Silver. Columns:
   - **Ticker** and **Score** come first and stay in place while the table scrolls sideways. Score is drawn as a 0–100 bar with the number, so stocks can be compared at a glance (17 Dec 2026: in the narrow split view, Score used to be the 4th column, off-screen to the right).
   - **Heads-up** (information only, never changes a score): `📅 4d` quarterly results in 4 days (`📅 out` just announced; since 18 Dec 2026 the dates come from the company's results board-meeting notices on BSE, which are exact, and Yahoo's calendar only fills gaps, marked as its estimate), `⚠️ old price` / `⚠️ check price` from the data check, `🛑 NSE` under NSE surveillance, `🔒 band` a daily price limit of 5% or less, `🔒 limit` hit its price limit on the last session, `⚠️ −10` points taken off the Score for bad fundamentals (section 5.5b; this one *does* change the Score). Results dates come from Yahoo; price limits from NSE's public list (`sec_list.csv`).
   - Price, **+8.5% Target** (price × 1.085, for a GTT sell order), RSI, MACD, Fib level and distance. More columns with "Show all columns".
   - **Row order:** pinned ⭐ stocks first, then by **Score**, highest first. The Score alone decides the order and which 15 stocks are on the shortlist (owner's choice, 16 Dec 2026: one number, no second ranking on the page).
4. **Selected stock.** In split view it sits to the right of the table; on a phone it stacks below.
   - Header `<Ticker> (<Sector>) — Live Score <X>/100`, and the ☆ Pin button.
   - A blue **"📰 Why it dropped (AI, from recent news)"** line: one sentence on whether the fall looks like company news, the whole sector falling, or no clear reason (broad market). Written by the LLM once per scan for all shortlisted stocks on a background thread, from each stock's recent headlines and its own BSE filings (since 18 Dec 2026), plus its distance from the 90-day and 52-week highs and its sector's 10-day move. Hidden when no LLM key is set or the call fails. **Information only: it never changes a score or the shortlist.**
   - A yellow **"Before buying"** box with the full heads-up sentences, when there are any.
   - **Quick execution strip:** Last Close, **GTT Sell Target (+8.5%)**, **63-Day Review Date** (scan date + 90 calendar days).
   - **🧭 What to expect** (19 Dec 2026): how past Shortlist picks bought in the same kind of week turned out (10-year backtest, today's rules; `expectations.json`). Normal week: 63 of 100 reached +8.5%, half of those within 18 trading days; 37 of 100 hadn't by the 3-month review (down ~10% on average then); 8 of 100 fell more than 15%. Weak-market week: 80 of 100, typically within 12 trading days; 5 of 100 fell more than 15%. Shown by market state, not by Score, because a higher Score didn't mean a better outcome (section 10D).
   - Nearest Fib, 52W High, Vol vs 20D Avg, Buy % / Sell %, Sector Trend (10D), then the plain-word reasons.
5. **Company basics** for the selected stock: a short **About** description of what the company does (screener.in, else Yahoo), 8 key numbers (market cap, P/E, P/B, EPS, ROE, **debt / equity**, profit margin, dividend yield), the **quarterly P&L** and the **shareholding pattern**, each for the last 4 quarters. In split view they fill the space under the table; otherwise they sit above the chart. They're pre-loaded for the shortlist after each scan so they open instantly.
   - **Debt / equity** is shown as a plain multiple (e.g. 0.45×): borrowings ÷ shareholders' equity from the latest balance sheet on screener.in, else Yahoo's figure ÷ 100 (Yahoo gives it ×100). For banks it counts borrowings only, not customer deposits, and says so under the number. ROE, P/E, market cap and dividend yield missing on Yahoo are filled from screener.in.
   - screener.in stops answering when asked for many pages at once, so the app asks for at most two at a time, never stores a failed lookup (it used to show "not available" for a week after one failure), and if the site doesn't answer it skips it for 10 minutes and shows Yahoo's figures straight away.
6. **Chart analysis**, full page width: a 3-month candle chart with volume, RSI, MACD and Fibonacci levels.
7. **AI commentary:** an entry, stop-loss and target plan for each top-15 stock. It can be regenerated.
   - **📰 News & company filings** (added 18 Dec 2026), under the AI commentary: the last 14 days of **headlines** naming the company (Google News and Bing News, which pick up Economic Times, Moneycontrol, Business Standard, Mint, CNBC-TV18 and others; Yahoo only when those two find few, as its NSE news has been down since Dec 2026), each linked to the article, and the company's own **filings to BSE** (results, orders, acquisitions, resignations, penalties, rating changes...) linked to the filing PDF. Routine paperwork is left out (trading-window notices, lost share certificates, compliance certificates, newspaper ads, postal-ballot papers), and so are quote pages, price "predictions" and stock lists. Code in `news.py`; BSE codes in `bse_codes.json` (293 of 296 stocks; BSE Ltd, CDSL and Embassy REIT aren't on BSE's equity list, so they show headlines only). Cached 1 hour. **Information only: news never changes the Score** (three tests on 5 years of filings, section 10D).
8. **🧪 Test lists** (collapsed; tracked in the background, they don't change your Score or Shortlist): a switch between three alternative top 15s, each marked ✅ if also on the Shortlist. **Read-only.**
   - **Live 70% + ML 30%:** 70% live score + 30% ML-2 rank (see section 10B).
   - **New: weighted** and **New: trees + surprise:** the two new dip rankings from the 10-year tests (see section 10D), with price and +8.5% target.
9. **Compare stocks** side by side, the "📉 Dropped from the shortlist" line, and "ℹ️ Reading the table".
10. Further down: the **score breakdown chart**, **Sector Intelligence** (sector outlook, heatmap, AI sector rotation view), the **Excel export** and the **score explanation box**.

- **Auto-refresh:** right after a scan, while ML-2 is still computing, this part of the page refreshes itself every 3 seconds until the 📰 "Why it dropped" lines and the test lists arrive, then stops. The selected stock stays selected even when the rows re-sort.
- **Watchlist:** pin stocks with ⭐ (saved per user).
- **Card view:** one compact card per stock (ticker, score, close and +8.5% target, heads-up flags) with a Details button, no sideways scrolling.

### 💼 My Trades tab (everyone sees it; added 19 Dec 2026)
Tracks the stocks you actually bought to the app's fixed exit. Information only: it never changes a score or the Shortlist.

- **Add a stock you bought:** pick the stock (or type any NSE symbol), buy date, buy price (defaults to the last close; change it to your fill) and quantity. It shows the money invested, the **+8.5% target** and the **review date** (buy date + 90 days, about 63 trading days).
- **Summary:** open trades, money in them, open profit / loss, and booked profit / loss with how many sold at a profit.
- **Open trades table** (Stock pinned): status, price now, % still to the target, profit / loss in ₹ and %, days held, review date, buy details, the target, and "Also": `📅 results <date>` within 14 days (BSE dates) and the stock's place and Score if it's in today's Shortlist. Status is one of:
  - 🎯 **Target reached <date>**: a day's high after the buy date touched buy × 1.085, so a GTT sell order would have filled; mark it sold.
  - ⏰ **Past its review date** without reaching the target (the backtest closes these at the review date).
  - ⏳ **Waiting**: % to go and days to the review.
- **Mark a trade sold** (date and price default to the day the target was hit and the target price) or **remove** a trade entered by mistake (needs a tick to confirm).
- **Sold trades:** profit / loss and days held; brokerage and taxes aren't included.
- Saved per login in the `my_trades` table, which is **not** in the public backup (it holds emails). Code: `my_trades.py`.

### 💰 Mutual Funds tab (everyone sees it)
Completely separate from the stock screen: nothing here touches the score or the Shortlist. Direct plan, growth option only.

- **Two views:** 📈 **Mutual funds**, with a category picker (Large Cap, Large & Mid Cap, Flexi Cap, Multi Cap, Mid Cap, Small Cap, Focused, Value / Contra, ELSS (Tax Saver), Index (Nifty 50), Aggressive Hybrid, Balanced Advantage), and 💧 **Liquid funds** as their own category.
- **Every fund, not a hand-picked few:** the list is every open-ended, direct-plan, growth-option fund in each category, read daily from AMFI's official scheme list (`NAVAll.txt`), about 460 funds in all (e.g. 34 large cap, 46 flexi cap, 48 liquid). Sorted **biggest first** (fund size in ₹ crore), so the well-known funds are at the top. A **🔍 Find a fund** box narrows the table. Sectoral/thematic funds aren't included.
- **Side-by-side table:** fund size, returns over 1M / 6M / 1Y / 3Y CAGR / 5Y CAGR (liquid funds: 7D / 1M / 3M scaled to a yearly rate, plus 1Y), expense ratio, exit load and NAV date. The best value in each column (across the whole category) is shaded green.
- **📱 Card view (phone-friendly)** switch: one card per fund instead of the wide table (the first 15, the rest behind "Show all"). It starts out matching the Shortlist's card-view choice. The calculator results and the Portfolio Analyzer tables switch too.
- **Calculator: "which fund leaves you with the most money?"** Enter a lump sum or a monthly SIP and how long you'll hold (liquid funds: lump sum, in days). Every fund is ranked by the ₹ you'd get back after exit load, and the winner and its lead over second place are shown.
  - Example: ₹1,00,000 lump sum for 3 years in Large Cap → the top fund projects about ₹1.5 lakh.
  - **Projection** = the fund's own past yearly return carried forward: 5-year CAGR for holds of 3 years or more (3-year if the fund is younger), 3-year CAGR for shorter holds, 1-year for liquid funds. **Past returns don't guarantee future ones** - it's a comparison, not a promise.
  - **Expense ratio** is not subtracted again: it is already taken out of the daily NAV, so past returns include it.
  - **Exit load** is charged on units sold inside their load period. In a SIP, each instalment has its own holding period.
  - **ELSS** shows as locked when held under 3 years (each SIP instalment has its own 3-year lock-in).
  - **Not included:** tax on gains and stamp duty.
  - Equity funds under 3 years old aren't projected ("Too new to project"): one good year says little.
- **Data:** fund list from AMFI (cached 24 hours); NAVs from AMFI via `api.mfapi.in` (last 5 years, cached 6 hours); expense ratios and fund size from Kuvera's data via `mf.captnemo.in` (cached 24 hours). **Exit loads:** no free source has them. 64 funds (the biggest ~5 in each category) were checked by hand against their fund pages (`config.MUTUAL_FUNDS`, Dec 2026), including SBI's newer 0.25% / 0.10% tiers and the share of units some funds let go free each year ("first 10% of units free"; the calculator ignores that allowance, to stay on the safe side). Every other fund shows its category's usual load marked "~ … (typical)" (`config.MF_TYPICAL_EXIT_LOAD`: 1% within a year for active equity and hybrid funds, nil for Nifty 50 index funds; liquid funds all share SEBI's fixed load, so theirs is exact).
- **Speed:** each category is saved in the database (table `mf_category_data`) after it loads, so the tabs open instantly, even after the app restarts. A saved copy older than 6 hours is shown straight away and refreshed in the background (a copy is only replaced when at least 80% of its NAVs came through). Only a category never loaded before waits for the download (about 10-30 seconds). `python daily_job.py funds` refreshes every category by hand; nothing schedules it.

### 🧭 Portfolio Analyzer tab (everyone sees it; after ML Predictions)
A check-up for the mutual funds someone already holds, and where their next money should go. Also separate from the stock screen. A rule-based guide using past returns, not advice from a SEBI-registered adviser.

1. **Your funds:** an editable table. Pick each fund from the full list (about 460 funds, A–Z; or "Other <category> fund" for one not listed, which still counts in the mix) and enter today's value. A fund under its category's record length shows "ℹ️ too new to judge"; a small one "ℹ️ small fund".
2. **Your goal and next investment:** how much ups and downs you can live with (🛡️ Safe / ⚖️ Balanced / 🚀 Aggressive), when you'll need the money, an optional "save tax under 80C" tick, and the next monthly SIP or one-time amount. **💾 Save my portfolio** keeps all of it per user (table `mf_portfolios`), so it reloads next time.
3. **Check-up:** portfolio value, share in equity, average expense ratio, yearly fees in ₹, average past return; a **mix vs target** chart; and each fund marked ✅ fine or ⚠️ **lagging** (2%+ a year behind the best fund in its category) / **costly** (expense ratio 0.30%+ above the cheapest).
4. **What to invest in next:** the amount split across funds, e.g. *₹20,000 SIP → ₹4,100 Axis Liquid, ₹10,500 HDFC Flexi Cap, ₹5,400 HDFC Mid Cap*. Money goes to the parts furthest below target, so the mix is fixed by adding, not selling. A fund already held is reused when it's doing fine; otherwise the best fund on the list for that part.
5. **Course of action:** numbered steps, e.g. build a liquid-fund safety cushion, pause new money into an over-weight part, too many funds in one part, weak funds to stop SIPs in (with the exit-load and tax reminder before moving money), ELSS lock-in, too much equity for a short goal.
   - **🔗 What your funds actually own:** each pair of funds with its **overlap** (how much of the two funds' money sits in the same companies; 🔴 50%+ mostly the same, 🟡 30%+ some overlap, 🟢 different) and the biggest shared companies, plus **Where your money really goes**: the 10 biggest companies across all your funds in ₹ and % of the portfolio. Two funds sharing 50%+, or one company being 8%+ of your money through 2+ funds, also adds a step to the course of action. Example: SBI Large Cap and UTI Nifty 50 Index share about 52%, so owning both adds little spread. Holdings come from the fund houses' monthly disclosures via Capital Friends' open data (CC BY 4.0, credited under the table; `mf_holdings.py`, cached 24 hours). Funds it doesn't cover are listed.
6. **🤖 AI review** (button): the LLM explains the check-up in plain words. It is given only the numbers and plan above and told not to name other funds or promise returns; it doesn't change the plan.

**The rules** (`mf_portfolio.py`):
- Five parts: Liquid (safety), Large cap (core: large-cap + Nifty 50 index), Flexi / ELSS, Mid cap, Small cap.
- Targets for money kept 3+ years: Safe 20/45/25/10/0, Balanced 10/35/25/18/12, Aggressive 5/25/25/25/20 (%, in that order). Needed within 1 year: all liquid. Within 3 years: 50% liquid, 35% large cap, 15% flexi (and no ELSS, because of its 3-year lock-in).
- Pieces under ₹500 are folded into the biggest piece.
- Not included: tax on gains, other savings (FDs, PF, stocks).

### 🎯 Custom Analysis tab (admins, or everyone when login is off)
Pick 5–15 stocks of your choice and get the same AI write-up for them. Past analyses can be reopened or deleted.

### 🤖 ML Predictions tab (experimental, admins only)
- **🏁 Safety check card at the top** (since 20 Dec 2026; it replaced the verdict card), from the live shadow-tracking log: finished weeks out of 20, the disaster-stop result for trees + surprise (section 6, Score v2), and for every tracked list the net profit per 100 trades of ₹10,000 and the number of **deep losers** (finished more than 15% down). Until 20 weeks have finished it says "⏳ Safety check starts after 20 finished weeks"; then ✅ within its normal range, or 🛑 disaster stop.
- A separate machine-learning model that predicts each stock's chance of rising.
- It is **not part of the score** and doesn't affect the shortlist.
- It has a live paper-trading log to check whether its predictions come true.

### 🧪 Shadow tracking (recorder; results inside the ML Predictions tab)
- After every full scan, six top-15 lists are recorded in the background, in the database table `shadow_picks`:
  1. **Live score**, exactly what the Shortlist shows.
  2. **Live 70% + ML-2 30%.**
  3. **Live 50% + ML-2 50%.**
  4. **Percentile scoring:** the same five parts and points, but each stock is scored by its rank against the others that day.
  5. **New dip ranking: weighted** and 6. **New dip ranking: trees + earnings surprise** (since December 2026; section 10D). They also fetch each stock's quarterly-results dates and earnings surprises from Yahoo (needs the `lxml` package), which adds about a minute to the background run. If they fail, the other four lists are still recorded.
- **ML-2** is a small tree-based model (`ml/models/shadow_ml2_trees.json`) trained on the 2022–2026 backtest to predict each dip's money result. It only ranks stocks at least 5% below their 90-day high.
- **Why:** these versions looked promising in backtests but weren't proven. Tracking them on new data settles it.
- **The Shortlist is not affected.** The 70/30 list and the two new rankings are shown read-only in the Shortlist tab's "Tracked picks" box. The ML tab's safety check card has a column for each; only trees + surprise is checked against the disaster-stop limits.
- **Results:** the "Load shadow-tracking results" button, or `python -m ml.shadow_picks --report`. Judge on the "finished" trades, those whose full 63-day window has passed.
- Code: `ml/shadow_picks.py`, hooked in `scheduler.run_pipeline`.

### 7B. Hands-free running (GitHub Actions)
Four scheduled jobs in `.github/workflows/`, all running `daily_job.py`. The daily scan only runs on its schedule when `DAILY_AUTO_SCAN = True` in `config.py` (currently **False**); its "Run workflow" button always works. The backup, match check and safety check jobs aren't affected by the switch. A job that finds a problem fails, and GitHub emails the repository owner about the failed run.

| Job | When | What it does |
|---|---|---|
| **Daily scan** (`daily-scan.yml`) | Mon–Fri, about 16:30 IST | Runs the full scan, exactly like "Run Full Scan Now", and waits for the ML tracking to finish. **Fails (→ email)** if fewer than 245 of 252 stocks load, ML-2 doesn't finish, or the shortlist is empty. The run's page shows today's top 15 with close, +8.5% target and Combined #. Can also be started by hand ("Run workflow"). |
| **Weekly backup** (`weekly-backup.yml`) | Sunday 09:00 IST | Copies the trading-data tables (scans, signals, sector trends, AI text, ML predictions, shadow tracking) to CSV files, kept 90 days. Download from the run's page under "Artifacts". Tables are read 500 rows at a time; if one table fails, the others are still saved and the run page names the failed table and its error. Tables with email addresses (logins, usage events, watchlists, custom analyses) are left out, because the repository is public. |
| **Weekly match check** (`weekly-parity.yml`) | Saturday 09:30 IST | Rebuilds the last 4 weeks' tracked trees + surprise lists the way the backtest does it. **Fails (→ email)** if fewer than 12 of 15 picks match on any of those days. |
| **Monthly ML safety check** (`monthly-verdict.yml`) | 1st of the month | Posts the safety-check card's numbers (disaster stop, every tracked list) as a new GitHub issue, which GitHub emails to you. |

**Needs, in GitHub → Settings → Secrets and variables → Actions:** `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` (required: the jobs refuse to run without the cloud database, since a local file would vanish after the run), plus `LLM_API_KEY`, `LLM_API_URL` and `LLM_MODEL` for the AI write-ups (optional). The online app must use the same Turso database to see the results.

### 👑 Admin tab (admin emails only)
Manage which Google accounts can use the app (default limit: 10 users).

### 📊 Analytics tab
Usage statistics. **Currently switched off.**

---

## 8. Current KPIs: how well the method performs

These numbers are for the **current live score**, including the Fibonacci fix, picking the **top 15**. They come from past data: **185 weekly dates from December 2022 to September 2026, 2,775 trades**. Section 9 explains the test.

### 8.1 Headline KPIs

| KPI | Value | Meaning |
|---|---|---|
| **Hit rate, 3 months** | **63.3%** | 63 out of 100 picks went 8% above the buy price within 63 trading days |
| Hit rate, 2 months | 53.4% | Reached +8% within 42 trading days |
| Hit rate, 1 month | 35.9% | Reached +8% within 21 trading days |
| **Typical time to +8%** | **18 trading days** (about 3½ weeks) | For the picks that got there |
| **Fell −8% first** | **41.9%** | Dropped 8% below the buy price at some point before reaching +8%. Some still recovered later. |
| Average worst drop while holding | −8.5% | The average lowest point before reaching +8% (or before the 3-month cut-off) |
| **Average result per trade** | **+1.63%** after charges | About **₹163 profit per ₹10,000 trade** |
| **Money on 100 trades of ₹10,000** | **about +₹16,300** | |
| Average time money is in a trade | about 37 trading days (about 2 months) | |
| Break-even hit rate | about 53% | Below this, the method loses money |

### 8.2 Where the money comes from (100 trades of ₹10,000)

| Out of 100 | What happened | Money |
|---|---|---|
| 63 | Reached +8%, sold at +7.55% after charges | about +₹47,800 |
| 6 | Never reached +8%, ended with a small profit | small gain |
| 8 | Ended 0–5% down | small loss |
| 9 | Ended 5–10% down | loss |
| 11 | Ended 10–20% down | bigger loss |
| 3 | Ended more than 20% down (worst: −65%) | big loss |
| **37 losers together** | about −8.6% each on average | about −₹31,600 |
| **Total** | | **about +₹16,300** |

**Key point:** an average loser loses more (about ₹860) than a winner gains (₹755). The method works only because about 63 out of 100 trades win.

### 8.3 Year by year

| Year | Trades | Hit rate (3 months) | Fell −8% first | Average per trade |
|---|---|---|---|---|
| Dec 2022 | 45 | 44% | 67% | −5.4% |
| 2023 | 735 | 73% | 28% | +4.0% |
| 2024 | 750 | 63% | 47% | +0.9% |
| 2025 | 735 | 59% | 44% | +1.1% |
| 2026 (to Sep) | 510 | 59% | 50% | +0.7% |

- **2022–2024:** 67.0% hit rate, +2.2% per trade.
- **2025–2026:** 58.8% hit rate, +0.9% per trade.

2023 was a very strong market and carries a lot of the profit. In a normal year, expect about **+0.7% to +1.1% per trade**.

### 8.4 Compared with no app

| | App's top 15 | Random dip (any stock ≥8% below its 90-day high) | Any stock |
|---|---|---|---|
| Hit rate, 3 months | 63.3% | 63.9% | 63.2% |
| Hit rate, 1 month | 35.9% | 38.3% | — |
| Fell −8% first | **41.9%** | 45.7% | 43.4% |
| Average per trade | **+1.63%** | +1.33% | +1.44% |

**What this means in plain words:**
- The app does **not** find more winners than picking a random dip. The hit rates are about the same.
- Its real value is **avoiding bad dips**: its picks fall 8% below the buy price less often. That's why it makes a bit more per trade (+1.63% against +1.33%).

---

## 9. How the KPIs were measured

The backtest was a simulation on past data.

1. **Dates:** every 5th trading day from December 2022 to September 2026, 185 dates in total.
2. **Stocks:** only the stocks that were **really** in the Nifty 100 or Midcap 150 on each date, including companies that later left the index. This avoids the bias of looking only at today's survivors. Membership history came from the open-source `marketcalls/india-index-pit-universe` dataset.
3. **No future data:** each stock was scored using only the 1 year of prices available up to that date, with the app's real code (`analyze_ticker` and `score_setup`).
4. **Picks:** the top 15 by score, with a minimum score of 20.
5. **Buy:** at the **next day's opening price**.
6. **Sell:** as soon as the price reaches **+8%**. Net profit is +7.55% after about 0.45% round-trip charges (brokerage, STT, stamp duty, exchange fees, GST and slippage).
7. **If +8% is never reached within 63 trading days** (about 3 months), sell at the closing price on day 63. This cut-off only exists so the test ends. It is not a trading rule.
8. **"Fell −8% first":** the day's low went 8% below the buy price on or before the day +8% was reached. A same-day tie counts as falling first.
9. **Fair comparison of changes:**
   - Every stock is rescored with the new formula and a fresh top 15 is taken.
   - Changes are chosen using **2022–2024** only, then checked on **2025–2026**.
   - Margins of error use a block bootstrap, because picks on nearby dates overlap in time.

The test scripts are not part of the app; they were run separately.

---

## 10. What has already been tested (don't re-suggest these)

All of these were tested with the method in section 9. Each result is the change in money made on 100 trades of ₹10,000, compared with the score in use at the time.

| Idea | Result | Decision |
|---|---|---|
| Old weights (Fib 30 / RSI 20 / MACD 28 / Swing 20 / Sector 7) | Worse | Replaced by the current weights |
| About 14 other weight mixes (no Fib, swing-heavy, equal weights and so on) | Rankings flipped depending on the period, so no reliable winner | Kept the current weights |
| "Swing only" score with longer holding | Looked good only when the test used today's index members; lost money once past members were included | Rejected |
| Bullish divergence (daily) | −₹2,300 | Rejected |
| Volume behaviour: up-day vs down-day volume, volume jump, selling drying up | −₹1,100. "Selling drying up" was clearly harmful. | Rejected |
| Divergence + volume together | About 1 more winner per 100, but −₹1,200 | Rejected |
| Weekly-candle signals | The owner wants daily candles only | Rejected |
| **Filters on the top 15:** skip stocks below a falling 200-day average, skip a recent −6% crash day, normal volatility only, max 3 per sector, skip near-duplicate stocks | Helped in 2022–24, then worse in 2025–26 | Rejected |
| Higher minimum score (40, 50 or 60) | Fewer picks and less money | Rejected |
| RSI 50–58 counts after a fresh MACD cross | Worse in both periods | Rejected |
| RSI rising 2 days in a row; bounce-candle confirmation; dip "sweet spot" 7–16% for swing; sector measured against Nifty | Each helped in 2022–24, then worse in 2025–26. All together: −₹8,700 in 2025–26. | Rejected |
| **Fibonacci only on real pullbacks** | +₹900 in 2022–24, +₹100 in 2025–26 | **Adopted (live)** |
| Bollinger band re-entry, RSI(2) snap-back, stretch below the 20-day average, higher low forming | Mixed. Bollinger + higher low was +₹800 in both periods combined, but within the margin of error. | Rejected by the owner (too small to trust) |
| Momentum / "buy the strongest stocks" | Goes against the app's purpose | Never to be added |

**Overall lesson:** after about 25 tested changes, the current score is still the best. Many changes looked good on 2022–2024 and then failed on 2025–2026. Any new idea must pass the 2025–2026 check.

**ML and percentile scoring** have since been tested too; see section 10B.

---

## 10B. ML and combined-score tests (December 2026)

**Setup for all ML tests:**
- Only stocks in a dip (at least 5% below the 90-day high) are ranked.
- No momentum inputs are used.
- There are 18 inputs: the score's own parts, plus volatility, drop size, volume and closing strength.
- The model is retrained every quarter, using only trades whose results were already known, with a 3-month gap before each test week.
- Test period: **Jul 2024 – Sep 2026 (109 weekly dates)**, which the models never learned from.
- Same trade rules as section 9.

### Results: 100 trades of ₹10,000, Jul 2024 – Sep 2026

| Version | Winners (out of 100) | Fell −8% first (out of 100) | Money made | vs live score |
|---|---|---|---|---|
| **Live score alone (the app)** | 56.5 | 48.3 | **₹1,139** | — |
| ML-1 simple model (hit/miss), alone | 62.3 | 53.8 | −₹4,184 | −₹5,323 |
| Live 50% + ML-1 50% | 61.8 | 52.4 | −₹651 | −₹1,790 |
| ML-4 simple model (money result), alone | 55.2 | 46.7 | −₹807 | −₹1,946 |
| Live 50% + ML-4 50% | 55.4 | 48.1 | ₹313 | −₹826 |
| ML-2 tree model (money result), alone | 59.2 | 47.8 | ₹4,499 | +₹3,359 |
| **Live 50% + ML-2 50%** | 58.5 | 48.3 | **₹4,213** | **+₹3,073** |
| **Live 70% + ML-2 30%** | 57.3 | 48.4 | **₹3,660** | **+₹2,521** |
| ML-3 ranker, alone | 63.7 | 50.7 | ₹159 | −₹980 |
| Live 50% + ML-3 50% | 62.3 | 51.6 | ₹1,406 | +₹266 |
| ML-5 market-mood model, alone | 55.7 | 47.7 | −₹1,090 | −₹2,230 |
| Live 50% + ML-5 50% | 54.7 | 49.3 | −₹1,982 | −₹3,121 |

The ML-2 versions, split in half:

| | Jul 2024 – Aug 2025 | Sep 2025 – Sep 2026 | Weeks better than live | Margin of error vs live |
|---|---|---|---|---|
| Live score alone | ₹7,637 | −₹6,528 | — | — |
| Live 70% + ML-2 30% | ₹7,044 | −₹334 | 53% | −₹1,900 to +₹8,000 |
| Live 50% + ML-2 50% | ₹4,545 | ₹3,820 | 49% | −₹3,200 to +₹11,400 |

Percentile scoring (rule-based) over the whole backtest:
- Winners went from 63.3 to **65.4** out of 100, higher in both 2022–24 and 2025–26.
- Money: ₹16,940 against ₹16,264, only **+₹677**, so it missed the ₹2,000 bar.

### Key findings
1. **Only the tree model (ML-2) helped when combined with the live score:** about +₹2,500 to +₹3,100 per 100 trades.
2. **The gain comes from losing less in weak markets, not from more winners.** Winners rose by only 1–2 per 100. In the bad stretch (Sep 2025 – Sep 2026) the live score lost ₹6,528; 70/30 lost ₹334 and 50/50 made ₹3,820.
3. **70/30 is the safer blend.** It kept nearly all of the live score's profit in the good stretch.
4. **Models that chase hit rate fail** (ML-1, ML-3). They pick wild stocks (4% daily moves against 2.6%) that crash harder when they miss. This is the "volatility trap".
5. **Not proven:** the blends beat the live score in only about half the weeks, and the margin of error includes being worse. Pass bar used: at least +₹2,000 per 100 trades **and** better in both halves. Nothing fully passed.
6. Yahoo's history of quarterly-results dates needs the `lxml` package, so that idea is untested.

### Status of the first improvement playbook's 6 ideas

| # | Idea | Result | Status |
|---|---|---|---|
| 1 | Filters on the top 15 (downtrend skip, crash-day skip, volatility band, sector cap, de-duplication, higher minimum score) | Helped in 2022–24, then worse in 2025–26 | Rejected |
| 2 | Rebuilt rule parts (RSI 50–58, 2-day RSI rise, bounce candle, dip sweet spot, sector vs Nifty, Fib direction) | Only the Fib direction fix held up in both periods | **Fib fix adopted**, rest rejected |
| 3 | Percentile scoring | +2 winners per 100, only +₹677 | Being tracked live |
| 4 | Logistic regression (ML-1) | More winners, lost money | Rejected |
| 5 | Tree models and ranker (ML-2 / ML-3) | ML-2 best overall; ranker lost money | ML-2 being tracked live |
| 6 | Rule + ML blend | Live + ML-2 at 70/30 and 50/50 made the most | **Being tracked live** in the "🧪 Test lists" section |

---

## 10C. Current state (9 December 2026)

| Item | Status |
|---|---|
| Live score | Current weights (MACD 30 / Swing 30 / RSI 25 / Fib 10 / Sector 5) **with the Fib direction fix**. Top 15 + Gold/Silver. Unchanged by ML. |
| Stock universe | Nifty 100 + Midcap 150 (NSE lists as of 8 Dec 2026) |
| Tracked picks box | Shortlist tab, read-only: Live 70% + ML-2 30%, New: weighted and New: trees + surprise top 15s next to the Shortlist |
| Shadow tracking | Records live, 70/30, 50/50, percentile and the two new dip rankings' top 15s after each full scan, plus the full 70/30 ranking (`shadow_ranks`) and each run's status (`shadow_runs`); results in the ML tab's safety check card and expander |
| Running | Automatic daily scans **switched off** (`DAILY_AUTO_SCAN = False`); the owner scans by hand. Weekly backup and monthly verdict run via GitHub Actions (section 7B) |
| Decision point | After about 3–6 months of finished trades, compare live vs 70/30 vs 50/50 vs percentile vs the two new dip rankings on the "finished" columns. Switch the Shortlist only if one is clearly ahead. |

---

## 10D. 10-year tests and new dip rankings (December 2026)

**Setup:** the same trade rules as section 9, over **April 2016 – September 2026** (516 dates, about 125,000 stock-days), using only stocks really in the Nifty 100 or Midcap 150 on each date. Prices cover 92–100% of members; 27 companies have no Yahoo prices (mostly merged banks, plus collapses like DHFL and Reliance Capital), which flatters 2016–19 slightly for every version.

**Pass bar (set before testing):** at least +₹2,000 per 100 trades of ₹10,000, better in **all five** two-year periods (2016–18, 2019–20, 2021–22, 2023–24, 2025–26), and a luck check of z ≥ 2.9. The usual bar is 2; it's raised because about 25 ideas had already been tried. Trades that overlap in time are grouped when working out the margin of error.

### The live score over 10 years

| ₹ per 100 trades of ₹10,000 | Whole period | 2016–18 | 2019–20 | 2021–22 | 2023–24 | 2025–26 |
|---|---|---|---|---|---|---|
| Live score top 15 (the app) | 13,806 | 15,917 | 8,806 | 13,724 | 24,627 | 3,754 |
| 15 random dips (8%+ below 90-day high) | 13,863 | 14,818 | 5,640 | 14,667 | 23,292 | 10,059 |
| All index stocks | 14,704 | 16,729 | 10,910 | 15,008 | 22,426 | 6,629 |

- **The live score is no better than a random dip** over 10 years (−₹57 per 100 trades). Its "fewer −8% falls first" edge is small (41.8 against 42.8 per 100) and was reversed in 2025–26.
- Among dips, the RSI part scoring goes with better results (₹16,330 against ₹13,499), and so does the sector part (₹16,693 against ₹13,588). The Fib part goes with worse results (₹12,714 against ₹14,547).

### Other ideas tested

| Idea | Result | Decision |
|---|---|---|
| Score on **4H candles** instead of daily (Jul 2024 – Aug 2026) | ₹916 against ₹1,190 per 100 trades for daily; only ~3 of 15 picks shared | Rejected: the app stays on daily candles |
| Skip dips that **fell 4%+ on quarterly results** in the last 20 trading days | Those dips do worse (₹11,421 against ₹14,290), but skipping them from the live picks added only +₹75 | Rejected |
| Skip stocks with **results due within 5 trading days** | −₹141 | Rejected |
| **News vs no-news dips** (NSE company announcements) | Not tested: reading NSE's announcement archive needs a browser-style session, which was refused | Open |
| **Both new rankings averaged 50/50** | ₹17,036 per 100 trades (+₹6,202 vs live), lost in 2018; no better than the weighted ranking alone | Rejected |
| **Earnings surprise** (reported EPS vs forecast, Yahoo, ~99% coverage since 2017) added to the rankings | Among dips, a **beat** made ₹17,499 per 100 trades against ₹13,279 after a **miss**; EPS growth made no difference. Added to the tree ranking: +₹1,459, better in all five periods. Added to the weighted ranking: −₹1,403 | **Tree ranking now uses it** (tracked, not adopted) |

### New dip rankings (being tracked, not adopted)
Two new rankings of stocks at least 5% below their 90-day high, each predicting the trade's money result from 29 inputs. The inputs are the score and its parts, dip depth, RSI, distance from the 50- and 200-day averages, volatility, volume, sector moves and quarterly-results reactions. The tree version adds 3 market-wide inputs.

Each was retrained every January using only earlier years (with a 100-day gap), then tested on the following year, so every year from 2018 to September 2026 is unseen. The inputs for this test were built with the same code the app uses live (`ml/dip_rank.py`).

| 2018 – Sep 2026 | Winners /100 | Fell −8% first /100 | ₹ per 100 trades | vs live score | Luck check (z) | Losing period |
|---|---|---|---|---|---|---|
| Live score (the app) | 65.3 | 43.4 | 10,834 | — | — | — |
| Random dips | 64.9 | 46.5 | 8,179 | — | — | — |
| **New: weighted** (ridge) | 67.2 | 41.3 | **18,182** | +₹7,348 | 2.62 | 2018 (−₹244), 2025–26 (−₹308) |
| New: trees (shallow XGBoost), first version | 67.9 | 43.4 | 17,011 | +₹6,177 | 2.41 | 2018 (−₹8,209) |
| **New: trees + earnings surprise** (tracked since 12 Dec 2026) | 69.2 | 42.5 | **18,470** | +₹7,636 | **3.26** | 2018 (−₹5,073) |
| 70% live + 30% trees | 65.8 | 42.7 | 12,904 | +₹2,070 | 1.61 | 2018 |

- **Against random dips both pass the luck check** (z 3.6 and 3.7), which the live score has never done. **Trees + surprise is the first version to clear the strict luck check against the live score itself** (z 3.26); it fails only because of 2018, whose model had just ~1½ years of training data.
- **They don't pick wilder stocks** (the weighted version's picks swing 1.84% a day against 1.96% for the live score).
- **What they learned:** buy pullbacks in stocks still in an uptrend. That means a fair dip from the 90-day high but not far below the 52-week high, above the 200-day average, in a strong sector; stocks that fell on results do a little worse.
- **Not adopted:** each lost in at least one period, so neither passed the bar. The weighted version and trees + surprise are **shadow-tracked** (section 7) and shown in the Shortlist's "Tracked picks" box. Trees + surprise replaced the plain tree version on 12 December 2026, before it had any finished trades. The final models were trained on all 10 years (93,333 dip rows); the surprise inputs live match the tested ones exactly.
- **Learning from all Nifty 500 stocks** (about twice as many past dips; results on the 250 only): trees + surprise ₹20,049 per 100 trades (+₹1,579 over learning from the 250, z 0.99), but worse in 2023–24 and 2025–26, still lost in 2018; the weighted version got worse. **Not adopted:** both tracked rankings learn from the 250 only.
- Retrain: `python -m ml.dip_rank --train <rows.pkl>`. The research scripts (10-year download, backtest, inputs, year-by-year test) were run outside the repo.

### Weak-market weeks (December 2026): buy more, don't stop
A week is **weak** when fewer than 40% of the 250 stocks are above their 200-day average (87 of 429 weeks, 2018 – Sep 2026, in about 8–10 separate sell-offs). Rules were fixed before each test; results on the 250 only.

| Per 100 trades of ₹10,000 | Normal weeks | **Weak weeks** |
|---|---|---|
| Live score picks | ₹2,768 | **₹42,541** |
| Trees + surprise picks | ₹11,671 | **₹45,196** |

- **Skipping weak weeks** (three rules: under 40% breadth, market down over 20 days, market down over 5%) **lost money in every period** for both lists. Rejected.
- **Buying more in weak weeks passes the full bar.** With trees + surprise, ₹20,000 per trade in weak weeks instead of ₹10,000 added **₹5.9 lakh** over 2018 – Sep 2026 (z 3.56, higher in all five periods); profit per ₹10,000 invested rose from ₹185 to ₹230 and the worst 12 months improved from −₹1.59 lakh to −₹0.90 lakh. Live score picks: +₹5.55 lakh (z 3.43). Buying the top 30 instead of the top 15 in weak weeks did almost as well (picks 16–30 made ₹43,228 per 100 trades).
- It was not just the 2020 crash: weak weeks made money in 16 of 17 quarters that had them (₹40,873 per 100 trades without Feb – Jul 2020), and only 10 of 87 weak weeks lost money.
- **Catch:** the most money tied up at once rises from about ₹15 lakh to ₹26 lakh, because weak weeks cluster. With a fixed amount of money it does not help; it needs spare cash kept for sell-offs.
- **In the app:** the Shortlist shows the 🔥 weak-market banner (section 7) in those weeks. The live breadth matches the backtest's exactly. The Shortlist ranking is unchanged.
- **Analyst upgrades/downgrades** could not be tested: Yahoo has no rating-change history for Indian stocks.
- **News and promoter pledges** (5 years of BSE filings, Jan 2022 – Sep 2026, 225,795 filings; 33,283 dips at least 8% below the 90-day high). Per 100 trades of ₹10,000: no news in 7 days ₹11,088 vs company news ₹12,088 (no real difference); management resignation in 30 days ₹8,991; credit rating filing ₹17,002; **promoter pledge filing in 90 days ₹17,653 vs ₹11,134 without** (pledge filings did *better*). Filters on the trees + surprise picks: skipping resignations +₹343 (z 0.49), clarifications ±0, pledge filings −₹1,131 (z −2.35), company news −₹2,749, no-news-only −₹2,026. **None helps; rejected.**
- **News round 2** (same filings, rules fixed beforehand). Among dips, per 100 trades: buyback in 90 days ₹22,459; heavy pledging (3+ filings in 90 days) ₹27,227; trouble filings (raid, penalty, fraud, strike) ₹10,802; order win ₹9,108; fell 4%+ on a day with a filing ₹38,175 (290 dips) vs ₹19,300 without. On the trees + surprise picks: prefer buybacks +₹520 (z 1.85) and prefer order wins +₹424 (z 0.95), both better in all three periods but too small to pass; skipping trouble −₹624, heavy pledging −₹1,139, top-management exits −₹303; preferring big-holder filings −₹295. **None passes; rejected.** Pledge filings don't say whether a pledge was created or released.
- **Discouraging bad fundamentals** (18 Dec 2026, owner's request: picks with a bad P/E or debt seemed slow to reach +8%; yearly results, rules fixed beforehand; Apr 2016 – Sep 2026). "Bad" = debt/equity over 1.5 (not banks / finance), P/E over 2× its sector's median, or loss-making. **Bad-fundamental dips are not slower:** they reach +8% a little faster (33 days of money tied up vs 35; 69 winners vs 66 per 100), but they lose big more often (10.4 deep losers vs 8.5) and make less (₹13,068 vs ₹15,851 per 100 trades). About 1 in 3 of all picks isn't out by day 63, bad fundamentals or not. On the Shortlist top 15 (now ₹15,664, 8.5 deep losers): −10 points per bad thing **+₹1,283 (z 1.60), deep losers 8.0**, days tied up unchanged, worse in 2 of 6 periods; −5 points +₹899 (z 1.64); skip any bad thing +₹823 (z 1.02); skip loss-making only +₹490. Below the pass bar; **adopted anyway as the owner's rule (−10 per bad thing, section 5.5b)**.
- **Five new ideas** (18 Dec 2026, rules fixed beforehand; Shortlist with today's rules incl. the −10 bad-fundamentals points, ₹16,801 per 100 trades; +10 points for each idea). None passes:
  - *Fast fall* (8%+ below the 90-day high within 10 trading days): such dips made ₹20,260 per 100 trades vs ₹15,437 for slow slides, but they are only 4% of dips; +10 points: +₹90 (z 0.29).
  - *Dividend yield 2%+:* ₹16,755 vs ₹15,772, slightly fewer deep losers (7.5 vs 8.7); +10 points: +₹142 (z 0.22).
  - *Size / government:* direction picked on 2016–18 (Midcap 150 and private both better), judged on 2019 – Sep 2026: favour midcaps −₹455; favour private +₹815 (z 1.20). PSU dips made ₹10,472 vs ₹16,536 for private ones, with more deep losers (10.7 vs 8.2).
  - *Cash-rich* (almost no debt, investments ≥ borrowings): did *worse* (₹13,058 vs ₹16,947); +10 points −₹1,322.
  - *March buying* (2× money on March dates, the year-end selling idea): March buys made ₹38,284 per 100 trades vs ₹14,996 on other dates, better in 8 of 10 years (z 2.20; trees + surprise z 2.94), but worse in 2017 and badly in March 2020 (−₹56,198 vs other dates). 14 of the 40 March dates were already weak-market weeks; in normal weeks only, z 0.33. Below the bar. Seen while checking, not a rule: buys in **December – February** were the weakest months on both lists (−₹4,000 to −₹17,000 per 100 trades in normal weeks).
- **Does a higher Score mean a better pick?** (19 Dec 2026, information; Shortlist with today's rules, 2016 – Sep 2026). Comparing ranks on the **same day**: the Score's top 5 made ₹15,827 per 100 trades, ranks 6–10 ₹15,681, ranks 11–15 ₹18,895 (top 5 behind ranks 11–15 in 4 of 6 periods). By Score band, picks scoring 70+ in normal weeks did worst (₹4,851, 60 of 100 reached +8%). **The Score doesn't rank the dips it picks.** Trees + surprise does: its top 10 made ~₹20,300 vs ₹15,923 for its ranks 11–15 (normal weeks ₹13,400 vs ₹6,621), top 5 ahead in 4 of 5 periods (not 2018). Another reason to weigh the Score v2 decision (section 6).
- **Insider buying** (19 Dec 2026): not testable. BSE's company filings record big holders crossing 5% / 2% thresholds (SEBI SAST Reg. 29) but not whether they bought or sold, and BSE's insider-trade database only loads inside its website; NSE's has refused automated access. Left open.
- **News round 3** (17 Dec 2026, same BSE filings, routine ones such as trading-window notices left out; rules fixed beforehand). Was a big fall "explained" by a company filing? Among dips 5%+ below the 90-day high, per 100 trades: fell 4%+ on a day **with** a filing ₹18,675 (442 dips); fell 4%+ with **no** filing ₹25,899 (582 dips, 77 winners per 100); all dips ₹11,575; 3+ filings in 7 days ₹14,045 vs none ₹9,261. On the trees + surprise picks: preferring explained falls +₹3 (z 0.02); skipping unexplained falls −₹178; preferring news-heavy stocks −₹2,495 (z −2.30, worse in every period). **None passes; rejected.** Unexplained falls did *better*, the opposite of the idea.
- **Five more tests** (2018 – Sep 2026, your 250; rules fixed beforehand). None passes:
  - *Sector-wide vs lone dips:* lone dips (under 20% of the sector dipping) made only ₹800 per 100 trades, but they are rare (107 of 63,551) and the tree ranking already avoids them; preferring sector-wide dips −₹1,267, skipping lone dips −₹70.
  - *Sliding scale* (3× under 25%, 2× at 25–40%, 1×, 0.5× over 70%): ₹243 per ₹10,000 invested vs ₹230 for the 2× banner, but about the same total profit (z −0.12) and up to ₹34 lakh tied up. **Over 70% weeks were not bad** (trees + surprise ₹31,342 per 100 trades); the weakest weeks were mid-range breadth, 40–70% (−₹847; live score −₹11,468). That pattern was seen afterwards, so it is only something to watch.
  - *Own bounce-back record:* top third ₹13,098 vs bottom third ₹11,089 per 100 trades; skipping the bottom quarter of picks: ±₹0.
  - *Crash-risk model:* the best stock-level skill so far (0.61 at spotting a 15%+ crash, against 0.51 for spotting winners; riskiest 20% crash 13.2 times per 100 vs 9.2), but skipping them added only +₹428 (z 0.79) and lost in 2023–26.
  - *Ranking by profit per day held:* winners come faster (median 10 days vs 14), but profit per ₹10,000 per 30 days held fell from ₹164 to ₹74 and profit per trade from ₹18,470 to ₹7,239.
- **Seven more tests** (2018 – Sep 2026, your 250; rules fixed beforehand). None passes:
  - *P/E vs its own 3-year normal:* cheap dips ₹15,613 per 100 trades, normal ₹12,212, expensive ₹16,531; preferring cheap dips +₹94 (z 0.18). Dips with **no P/E history** (mostly recently listed) made only ₹1,166, and **just-joined** stocks ₹5,295 – seen afterwards, so only something to watch.
  - *Index exits and entries:* exit-pending dips did *better* (₹16,259); skipping them −₹246. Moved up to Nifty 100: ₹26,511 (340 dips).
  - *Breadth turning up / India VIX:* within weak weeks, turning up ₹48,438 vs ₹43,402 and high VIX ₹45,094 vs ₹45,292 – no real difference; 3× sizing on them adds money only because all weak weeks are good (z 2.22 and 2.77, short of the bar).
  - *Recheck of "middle weeks are worst" on unused 2016–17:* middle weeks were the **best** there (₹46,155, 28 weeks) – the pattern did not hold, so it was luck. Not a rule.
  - *Crash risk blended into the ranking:* +₹195 (z 0.13). *Monthly retraining:* +₹1,221 (z 1.04). *Max 3 picks per sector:* +₹65 (z 0.09).
- **Global sell-offs** (S&P 500 down 2%+ in its last session or 4%+ over 5): dips in those weeks that were *not* already weak weeks did badly (trees + surprise −₹13,172 per 100 trades, 12 weeks); doubling up in them lost money. Rejected.
- **Recently listed stocks** (first traded under 2 years before the dip): their dips did worse, also in the unused 2016–17 years (₹17,062 vs ₹32,944 per 100 trades). Live Shortlist picks in them: −₹18,012 vs +₹12,378 (2018 – Sep 2026). Skipping them from the Shortlist (with the sector cap): +₹1,296 per 100 trades (z 2.53, better in 4 of 5 periods, 2018 −₹886; 2016–17 +₹807). Short of the strict bar; the tree ranking already avoids them (skipping there: −₹236). *Added to the Shortlist at the owner's request (section 6).*
- **Entry and exit tests** (₹10,000 budget per pick, unspent money = ₹0): *buying in two halves* (second half 5% lower within 20 days) −₹3,689 per 100 picks on the Shortlist, −₹4,969 on trees + surprise; *a buy order 1% / 2% below the open* filled only 58% / 26% of the time and lost −₹5,053 / −₹9,790 (Shortlist). *Averaging 10 tree models* changed 2–3 picks a week and −₹508. **Holding likely runners to +15%** (a separate model, skill 0.59, flags the top third of picks; their target becomes +15%): trees + surprise **+₹4,310 per 100 picks, z 2.94**, better in 2019–26 but flat in 2018 (−₹1 per pick), so it misses the every-period rule by a hair; on the Shortlist +₹1,258 (z 0.72). Holding longer also ties money up longer. Not adopted; worth revisiting if trees + surprise is ever switched on.
- **Ideas from published research** (15 Dec 2026), same trees + surprise inputs, retrained each year: *XGBoost in rank mode* (learns which stock beats which on the same date, as in learning-to-rank papers) −₹1,674 per 100 picks vs the normal trees model (z −0.86); the *top-15-focused* rank mode −₹7,255. *Training on "hits +8% within 63 days: yes/no"* picked more winners (72.5 vs 68.5 per 100) but **made less money** (−₹3,296, z −1.33): it favours safe, small-bounce dips and misses the big rebounds. None passes; the existing money-target trees model stays best.
- **Luck check across everything tested** (deflated-Sharpe idea): with about 45 ideas tried, the best of 45 useless ideas would typically reach z ≈ 2.2, and a strict 5% bar is z ≈ 3.05. Chance each rule is real: weak-market banner **~91%**, trees + surprise ranking ~85%, skip recent listings ~62%, max 3 per sector ~38%. The sector cap is best seen as a safety rule (smaller worst week), not a profit rule.
- **PRD v2, Phase 1** (15 Dec 2026, rules from the owner's PRD, locked before running): *overnight-gap vs daytime-fall split + 3-day IBS* −₹1,404 on trees + surprise; *beta- and sector-adjusted 10-day dip* +₹78; both together +₹222 (z 0.29). *Sizing by calmness* (₹5k–15k, money ∝ 1 / 20-day volatility) −₹105 on trees + surprise, +₹773 on the Shortlist (z 1.53); it trims money lost in deep losers by ~₹1,000–1,800 per 100 trades but doesn't add profit. **Exit rules** were the largest effect of any test: a *trailing exit* (arm on a close ≥ +8%, sell on a close 3% below the peak, never below +5.5%) +₹8,116 per 100 trades on trees + surprise (z 2.78) and +₹6,236 on the Shortlist; a *4 × ATR target* (6–15%) +₹8,929 (z 3.17) / +₹5,169. Profit per ₹10k per 30 days held also rose (183–189 vs 161). **But both lose badly in falling years:** Shortlist 2018 −₹11,504 (trailing, z −3.37) and −₹9,993 (ATR), with more deep losers every period (e.g. 10.0 vs 8.7 per 100), while the unused 2016–17 years gained +₹10,870 / +₹8,059. In a falling market an intraday +8% touch should be taken. Fails the PRD bar (2018 period, deep losers); not adopted. *Follow-up, rule locked before running:* use the trailing exit only when more than 50% of stocks are above their 200-day average (+8% exit otherwise). This **halved the gain** (Shortlist +₹3,090, z 1.39; trees + surprise +₹3,695, z 1.46), did not fix 2018 and turned 2025–26 negative: 2018's damage came from trades bought while the market still looked healthy, and the weak-market weeks were where letting winners run paid most. Not adopted; no further tuning (it would be fitting the past).
- **PRD v2, Phase 2** (15 Dec 2026, owner-approved downloads: NSE daily delivery files for every trading day Nov 2015 – Sep 2026, NSE F&O files on the 517 test dates, and ~12 years of yearly results from screener.in for 350 of the 411 stocks ever in the 250; rules locked before the data arrived). Added one group at a time to trees + surprise: *delivery % vs own 20-day average + delivered volume on up vs down days* −₹676 (z −1.02); *quality score 0–3* (ROE > 12%, borrowings < 1× equity, cash from operations > 0 with profit growth; each year's figures used only 75 days after the year ends) −₹555; *futures open interest change + short build-up flag* +₹271; all three together +₹394 (z 0.46). As simple Shortlist filters: *skip quality 0–1* +₹811 (z 0.81; deep losers 9.1 → 8.5 per 100), *skip short build-up* +₹41. None passes. On their own the inputs do sort stocks a little – quality 0 dips made ₹8,238 per 100 trades with 12.9 deep losers vs ~₹12,000 and 9.4–10.3 for the rest; deliveries well above a stock's own average came before better bounces (₹13,110 vs ₹9,343 in the bottom fifth); heavy delivery on up days relative to down days came before *worse* ones (₹8,782) – but the trees model already captures what they add. Shareholding changes (DII / promoter) could not be tested: screener.in only shows 12 quarters. *Correction:* the first 1.2 run had Nifty prices only from Dec 2021 (beta missing for 55% of rows); re-run with full history: −₹345 (z −0.39), still nothing.
- **Why they failed, and fixed versions** (16 Dec 2026). *Inputs:* within each date, none of the new inputs is linked to how a dip turns out by more than ±0.03 (z under 1.3; the trees model itself scores 0.032), so there is little for a model to learn from them. Quality even links slightly the wrong way (strong companies bounce less). *Exits:* the trailing exit's whole problem is one kind of trade. Trades that later **close** above +8% gained +₹15,610 per 100 trades (+10.2% instead of +7.6% each), but the 7% of trades that **touch +8% during the day and never close above it** lost −₹9,073 (−6.2% instead of +7.6%): today's +8% sell order would have caught them. Fixed designs, rules locked before running: **C1 – sell half at +8% (as today) and let the other half trail 3% below its best close, never below entry +2%**: Shortlist **+₹2,730 per 100 trades (z 2.93)**, better in 5 of 6 periods including the unused 2016–17 years (+₹2,392), no extra deep losers (9.1 vs 9.1), more profit per ₹10k per 30 days (130 vs 116); on trees + surprise +₹2,180 (z 2.34). 2018 is still slightly negative (−₹2,600 instead of −₹11,000). *C2 – trail the whole position only if Nifty is above its 50-day average when +8% is touched*: +₹3,659 (z 2.38) but 2018 and 2025–26 negative. *C3 – C1 only in that case*: +₹1,982. *C4 – avoid list* (quality 0, low delivery vs own average, heavy up-day delivery, short build-up; 41% of dips): unused 2016–17 +₹2,699 (z 2.42, deep losers 5.4 → 4.8) but only +₹171 in 2018–26. None clears the strict bar, and changing the exit is outside the owner's fixed rule (sell at about +8–10%, hold 2–3 months), so none is used or tracked.

## 10E. Scorecard: what worked and what didn't (December 2026)

> **Fixed principles (owner's rule):** buy dips, sell at about **+8–10%**, hold up to **2–3 months**, daily candles. These are never changed. Improvements are only about **which dips to buy and when** (prediction accuracy within this rule). Other exit rules (trailing exits, ATR targets, selling half) were tested in December 2026 and are listed below only as a record – they are **not options** for the app.

All tests used the real index members on each date, results on the Nifty 100 + Midcap 150 only, years the models never saw, and a pass bar fixed in advance: at least +₹2,000 per 100 trades of ₹10,000 (or a clear gain for sizing rules), better in every period, and a luck check (z) of 2.9 or more. Details of each test are in section 10D.

### ✅ Worked, and in the app

| Change | Result (per 100 trades of ₹10,000 unless noted) | Where |
|---|---|---|
| **Buy more in weak-market weeks** (under 40% of stocks above their 200-day average) | Those weeks made ~₹45,000 vs ~₹12,000; 2× money in them added ₹5.9 lakh over 2018 – Sep 2026, better in every period (z 3.56). Needs up to ~70% more money free at once | 🔥 Shortlist banner |
| **Max 3 picks per sector** (owner's choice) | +₹1,072 (z 1.94, 4 of 5 periods); worst week −32.6% → −27.3% | Shortlist |
| **Stocks under ₹100 out of the scan list, Smallcap 50 fill-ins** (owner's rule, 16 Dec 2026) | Skipping under-₹100 stocks: +₹757 on a top-10 list (z 0.86); fewer deep losers (8.4 → 8.0). Cheap stocks reached +8% more often but fell 15%+ more often (12.0 vs 8.5 per 100). The Smallcap fill-ins weren't in the backtest | Scan list |
| **Skip stocks listed under 2 years ago** (owner's choice) | +₹1,296 (z 2.53, 4 of 5 periods); also better in unused 2016–17 | Shortlist |
| **AI model fallback** | If Groq retires a model, retry with `openai/gpt-oss-120b` | AI write-ups |

### 🧪 Promising, being tracked (not used by the Shortlist)

| Ranking | Result, 2018 – Sep 2026 | Why not adopted |
|---|---|---|
| **Trees + earnings surprise** | ₹18,470 vs ₹10,834 for the live score; 69 winners per 100 vs 65; z 3.26 | Lost in 2018 |
| **Weighted (ridge)** | ₹18,182; z 2.62 | Lost in 2018 and 2025–26 |

Switching is decided on the backtest; the ML tab's safety check card only watches for a broken model (section 6, Score v2).

### ❌ Tested and rejected

| Idea | What happened |
|---|---|
| 4-hour candles instead of daily | +0.09% vs +0.12% per trade |
| Skip dips around results | +₹75 (luck) |
| Average the two new rankings | No better than one |
| Train on all Nifty 500 stocks | +₹1,579, but worse in 2023–26 |
| Skip weak-market weeks | Lost money in every period (the opposite works) |
| Analyst upgrades/downgrades | No history for Indian stocks on Yahoo |
| News vs no-news dips; promoter pledges (BSE filings, 5 years) | No real difference; skipping pledges or "bad news" hurt |
| Explained vs unexplained falls; news-heavy stocks (BSE filings, round 3, 17 Dec 2026) | Explained falls +₹3, skip unexplained −₹178, prefer news-heavy −₹2,495 |
| Buybacks / order wins | +₹520 / +₹424, too small |
| Sector-wide vs lone dips | Lone dips rare; no gain |
| Sliding 3× / 2× / 1× / 0.5× sizing | Same profit as the 2× banner, more money tied up |
| Own bounce-back record | ±₹0 |
| Crash-risk model (filter or blended) | Real skill (0.61) but +₹428 / +₹195 |
| Rank by profit per day held | Much worse |
| P/E vs own history | +₹94 |
| Index exits / entries | Skipping exits −₹246 |
| India VIX, breadth turning up | No difference inside weak weeks |
| "Middle-breadth weeks are worst" | Reversed in unused 2016–17: luck |
| Monthly retraining | +₹1,221 (z 1.04), not proven |
| Global (S&P 500) sell-offs | Bad unless India also sells off |
| Fast falls / dividend yield 2%+ / favour private over PSU / cash-rich companies (18 Dec 2026) | +₹90 / +₹142 / +₹815 / −₹1,322 |
| 2× money on March buy dates | March much better in 8 of 10 years, but z 2.20 and March 2020 lost heavily – not proven |
| Buying in two halves; buy orders below the open | Both lost money: the dips that fall further keep falling, and good dips don't come back down |
| Averaging 10 tree models | No gain |
| Hold likely runners to +15% | Trees + surprise +₹4,310 (z 2.94) – record only; exit rule is fixed by the owner |
| XGBoost "rank mode" (learning to rank) | −₹1,674 / −₹7,255 vs the normal trees model |
| Train on "hits +8%: yes/no" | More winners (72.5 vs 68.5 per 100) but −₹3,296: misses the big rebounds |
| PRD 1.1 overnight/daytime split + 3-day IBS; 1.2 beta-adjusted dip | −₹1,404 / +₹78 |
| PRD 1.3 sizing by calmness | ±₹0 on trees; +₹773 on Shortlist (z 1.53); slightly smaller deep losses |
| PRD 1.4 trailing exit / 4 × ATR target | **+₹6,000–9,000** in rising years, but 2018 −₹10,000–11,500 and more deep losers – record only; exit rule is fixed by the owner |
| Trailing exit only in healthy markets (> 50% above 200-day avg) | Gain halved (+₹3,090, z 1.39); 2018 still negative |
| PRD 2.1 NSE delivery %; 2.3 F&O open interest; 2.2 quality score | −₹676 / +₹271 / −₹555 on trees + surprise; all together +₹394 |
| Skip quality 0–1 on the Shortlist | +₹811 (z 0.81), slightly fewer deep losers – too small |
| Sell half at +8%, trail the other half (C1) | +₹2,730 (z 2.93) – record only; exit rule is fixed by the owner |
| Trail only when Nifty > 50-day avg at sell time (C2) | +₹3,659 (z 2.38); 2018 and 2025–26 negative |
| Avoid list (quality 0, weak delivery, short build-up) | +₹2,699 in unused 2016–17 but +₹171 in 2018–26 – not consistent |
| Buy only once the dip turns up (close above yesterday's high, same day or wait up to 5 days) | −₹3,700 to −₹9,400; waiting halves profit per trade (₹13,218 vs ₹27,381 for the same stocks bought next morning) – the bounce is mostly over by the time it shows. Buy next morning as now |
| Stock's own bounce record (share of its past dips that reached +8%) | Shortlist +₹8, trees +₹151 to +₹246 (z under 0.3). Stocks that bounced often do reach +8% more (69 vs 62 per 100) but also have more deep losers (11.0 vs 9.3) – they are simply jumpier stocks, so the money evens out |
| Bounce record compared only among equally jumpy stocks | Winners up (64 → 68 per 100) with no extra deep losers, but money small and uneven: Shortlist +₹240 (2016–17 −₹2,156), trees +₹278 (z 0.35) |
| Earnings skips on the Shortlist: dips right after a miss / companies beating 0–1 of last 4 results / weakest-earnings sectors / all three | +₹84 / −₹519 / +₹1,041 (z 1.52, fewer deep losers) / −₹152. Trees + surprise with beat streak and sector beat share added: +₹3. The facts themselves matter (dips right after a beat made ₹18,160 vs ₹10,608; 4-of-4 beaters ₹18,394 vs ₹5,764 for 0-of-4), but trees + surprise already uses them – that is where its edge comes from |
| Top-10 Shortlist with P/E and debt points in the score (D/E < 0.5 +5, > 1.5 −5; P/E ≤ sector median +5, > 2× or loss-making −5), and/or skip stocks under ₹100 (actual price, splits undone) | vs top 10 today (₹15,026): P/E & debt points +₹1,338 (z 0.88; 2018 and 2025–26 worse), under-₹100 skip +₹757 (z 0.86), both +₹450. Fewer deep losers (8.4 → 7.8–8.0) but too small and uneven. Under-₹100 dips: more winners (72 vs 66 per 100) but more deep losers (12.0 vs 8.5) |
| PRD v2 (P1–P7, 16 Dec 2026), each on top of trees + surprise (₹17,743 in this retrain) | P1 target floor −20%: −₹1,299; P1 pseudo-Huber loss: −₹1,309 (more winners, 71 vs 69, but more deep losers, 10.0 vs 8.7 – capping the crashes in training hides them from the model). P2 only 9 inputs: −₹376 (fewer inputs didn't help). P3 + beat streak: +₹109. P4 + sector quality rank (ROE, cash flow ÷ profit, debt): −₹302. P6 correlation cap: +₹91 – changed only 0.5% of picks. P5 day-35 exit and P6 −20% stop are sell rules (exit fixed by the owner) – not tested. P7 insider buying / fund stake: no usable history (BSE filings start Oct 2021 without buy/sell detail; NSE insider page refused earlier) |
| PRD v2 second plan (T1–T5, existing data only), each on top of trees + surprise (₹17,743) | T1 demeaned target, no clip: +₹502 (z 0.47, 2018 worse). T2 + downside volatility & jump asymmetry: +₹1,245 (z 1.23, deep losers 8.7 → 8.4). T3 + price-scaled surprise & beat × pullback: +₹278. T4 + ATR 5/20, drop speed, 20-day range position: −₹75. T5 + raw RSI, dip depth, downside vol next to their ranks: +₹1,393 (z 1.26, deep 8.3). None passes. On its own, downside volatility is a strong warning sign (calmest fifth ₹15,099 per 100 trades with 7.3 deep losers; jumpiest fifth ₹4,805 with 13.2), but the model already knows most of it from 20-day volatility |
| T2 + T5 together (chosen after seeing T1–T5) | +₹1,031 (z 1.03): less than either alone; 2019–20 and 2025–26 worse; deep losers 8.7 → 8.5. Not adopted |
| Five more ideas on trees + surprise (17 Dec 2026): falling-knife guard (skip names picked in the last 4 scans that fell further), recent years weighted more, settings tuned each year on the 2 years before, separate panic-week model | −₹1,402 / +₹1,166 (z 1.23) / +₹317 / +₹383; the knife guard on the Shortlist −₹321. None passes |
| Model's ranking by tenths (trees + surprise, info) | Best tenth ₹18,279 per 100 trades, worst ₹1,946 (13.1 deep losers); the top half is fairly flat. The model is better at spotting bad dips than the very best. Top 5 ₹19,697, top 10 ₹17,661, top 15 ₹17,743 |
| Score ranks, model vetoes: skip Shortlist picks in the model's bottom 30% (or 50%) | +₹894 (z 1.06) / +₹1,784 (z 1.45); 2018 worse. Not adopted |

### What the tests taught
1. **The live score picks dips no better than random**; the new rankings mainly avoid the dips that keep sinking.
2. **When you buy matters most:** market-wide panic weeks are the best dip-buying weeks.
3. **Company facts help a little** (earnings surprise); news headlines and pledge filings don't.
4. **More winners is not more money:** a model tuned to hit +8% more often picked more winners but earned less. The model is judged on rupees, not on hit rate.
5. **How sure are we?** After ~45 ideas, the weak-market banner (~91%) and trees + surprise (~85%) are very likely real; skipping recent listings (~62%) and the sector cap (~38%) are closer to a coin toss and were kept as the owner's choice.

## 11. Settings reference

All of these live in `config.py`. Secrets come from `.env` locally or Streamlit secrets online.

| Setting | Value | What it does |
|---|---|---|
| `DATA_PERIOD` / `DATA_INTERVAL` | `1y` / `1d` | 1 year of daily candles |
| `RSI_PERIOD` | 14 | RSI length |
| `RSI_OVERSOLD` / `RSI_OVERBOUGHT` | 35 / 65 | Full RSI points at or below 35. 65 is used only for descriptions. |
| `MACD_FAST/SLOW/SIGNAL` | 12 / 26 / 9 | MACD settings |
| `MACD_CROSSOVER_LOOKBACK_DAYS` | 10 | A cross counts for up to 10 days |
| `FIB_LOOKBACK_DAYS` | 90 | Fibonacci range |
| `FIB_LEVELS` / `FIB_KEY_LEVELS` | 23.6, 38.2, 50, 61.8 / 50, 61.8 | Levels; key levels get 10 points |
| `FIB_PROXIMITY_PCT` | 1% | How close the price must be to a level |
| `SWING_LOOKBACK_DAYS` | 63 | Window for the swing track record |
| `SWING_REVERSAL_PCT` | 4% | Size of a turn that counts as a new swing |
| `SWING_TARGET_PCT` | 7.5% | Swing number needed for full points |
| `SWING_POSSIBILITY_WEIGHT` / `SWING_TRACK_RECORD_WEIGHT` | 0.6 / 0.4 | Swing blend |
| `SECTOR_TREND_LOOKBACK_DAYS` / `SECTOR_TREND_THRESHOLD` | 10 / 1.5% | Sector tailwind rule |
| `SCORE_*` | 10 / 5 / 25 / 30 / 15 / 30 / 5 | Points: Fib key / Fib other / RSI / MACD / MACD early / Swing / Sector |
| `SHORTLIST_MAX_SIZE` | 15 | Top N stocks shown |
| `SHORTLIST_MAX_PER_SECTOR` | 3 | At most this many Shortlist picks from one sector |
| `SCORE_FUND_PENALTY` | 10 | Points off the Score per bad fundamental (high debt, loss-making, expensive P/E); 0 = off |
| `FUND_MAX_DEBT_EQUITY` / `FUND_MAX_PE_VS_SECTOR` | 1.5 / 2.0 | "High debt" and "expensive" lines; `FUND_NO_DEBT_RULE_SECTORS` = Banking, Financial Services |
| `SHORTLIST_SKIP_LISTED_UNDER_DAYS` | 730 | Leave out stocks first traded fewer than this many days ago (0 = off) |
| `SCORE_V2_ENABLED` | False | Score = trees + surprise model's 0–100 place among today's dips (see section 6) |
| `SCAN_MIN_PRICE` | 100 | Nifty 100 / Midcap 150 stocks under this many rupees leave the scan list; the same number of `SMALLCAP_FILL_ORDER` stocks join (0 = off) |
| `SHORTLIST_MIN_SCORE` | 20 | Minimum score to be shown |
| `AI_TOP_PICKS_COUNT` | 15 | Stocks that get an AI write-up |
| `GOLD_SILVER_TICKERS` | TATAGOLD.NS, TATSILV.NS | Always on the shortlist |
| `SCAN_UNIVERSE` | Nifty 100 + Midcap 150 + Gold/Silver | Everything scanned |
| `LLM_API_URL` / `LLM_MODEL` | Groq / `openai/gpt-oss-120b` | AI provider |
| `AUTH_ENABLED`, `AUTH_MAX_USERS`, `AUTH_ADMIN_EMAILS` | from secrets | Login and access |
| `TURSO_DATABASE_URL` / `TURSO_AUTH_TOKEN` | from secrets | Cloud database (required for the scheduled jobs and for data to survive app restarts) |
| `SCAN_LOCK_TTL_SECONDS` (scheduler.py) | 120 | How long the auto-scan lock blocks a duplicate scan |
| `DAILY_AUTO_SCAN` | False | Master switch for automatic scans (scheduled GitHub scan + evening page-load scan). False = scan by hand only |
| `AUTO_SCAN_FALLBACK_AFTER` (scheduler.py) | 18:00 IST | Page-load auto-scan only after this time (when the switch is on) |
| `FETCH_ATTEMPTS` (ta_engine.py) | 2 | Download tries per stock |
| `RESULTS_WARN_DAYS` / `SECTOR_CROWD_MIN` (app.py) | 7 / 4 | Heads-up: results within 7 days; 4+ stocks in one sector |
| `MUTUAL_FUNDS` | 64 funds | Funds whose exit loads were checked by hand (AMFI scheme code, name, exit-load tiers); also the fallback fund list if AMFI can't be reached |
| `MF_TYPICAL_EXIT_LOAD` | 1% within 1 year; nil for Nifty 50 index; SEBI liquid tiers | Exit load assumed for funds not checked by hand (shown as "typical") |
| `MF_UNIVERSE_CACHE_TTL` | 24 h | How long AMFI's fund list is cached |
| `MIN_SIZE_CR` / `MIN_SIZE_CR_LIQUID` (mf_portfolio.py) | ₹1,000 Cr / ₹5,000 Cr | Smallest fund the Portfolio Analyzer recommends or uses as "best in category" |
| `LIQUID_FUND_EXIT_LOAD` / `MF_EXIT_LOADS_CHECKED` | SEBI 6-day tiers / "Dec 2026" | Liquid-fund exit load and when the hand-typed exit loads were last checked |
| `MF_NAV_CACHE_TTL` / `MF_DETAILS_CACHE_TTL` | 6 h / 24 h | How long fund NAVs and expense ratios are cached |

---

## 12. Files and code map

| File | What it does |
|---|---|
| `app.py` | The Streamlit dashboard: all tabs, login, sidebar, charts, Excel export |
| `config.py` | Every setting: weights, thresholds, stock lists, sector map, API settings |
| `ta_engine.py` | Downloads prices and calculates indicators (`analyze_ticker`, `calculate_rsi`, `calculate_macd`, `calculate_fibonacci_levels`, `median_up_swing_pct` and others) |
| `strategy.py` | `score_setup` (the score), `generate_shortlist` (top 15 + Gold/Silver), `compute_market_regime` (Risk-On/Off) |
| `ai_analyst.py` | Builds the LLM prompt and gets the entry/stop-loss/target write-ups |
| `fundamentals.py` | Company basics from yfinance and screener.in: description, ratios, debt / equity, P&L, cash flow, shareholding. `scan_ratios` / `ratios_for`: P/E, debt and profit for the bad-fundamentals points (`strategy.fundamentals_penalty`). Yahoo parts are cached a week only when Yahoo answered (until 18 Dec 2026 a blank answer was kept a week, leaving P/B, EPS and Profit Margin empty); P/B, EPS and Profit Margin fall back to screener.in's price, book value, P/E and last 4 quarters |
| `db_handler.py` | Database: scans, signals, watchlist, users, custom analyses |
| `scheduler.py` | Runs the full pipeline (scan → score → AI → save), the evening fallback auto-scan check and the scan locks |
| `daily_job.py` | Entry point for the scheduled jobs: `scan` (with health check), `backup <dir>`, `verdict <file>` (monthly safety check), `parity` (weekly match check) |
| `.github/workflows/` | The four scheduled jobs (daily scan, weekly backup, weekly match check, monthly ML safety check) |
| `mf_portfolio.py` | Portfolio Analyzer rules: mix vs target, weak/costly fund checks, next-investment split, course of action, and the text summary sent to the AI |
| `mf_holdings.py` | What each fund owns (Capital Friends' monthly disclosure data), the overlap between fund pairs, the look-through to companies, and the overlap warnings for the course of action |
| `mutual_funds.py` | Mutual Funds tab data: the full fund list from AMFI, NAVs, expense ratios, fund size, return windows, the in-process cache and background warm-up, and the "which fund leaves you with the most money" calculator. No Streamlit inside, so it can be tested alone |
| `audit_universe.py` | One-off check of every ticker: Yahoo download, sector mapping, non-null ML-2 features. Last run 8 Dec 2026: all 252 OK |
| `ml/` | The separate, experimental ML model (not used by the score) |
| `ml/shadow_picks.py` | Shadow tracking: records live / combined / percentile / new dip ranking top 15s after each scan and checks their outcomes |
| `ml/dip_rank.py` | The two new dip rankings (section 10D): live inputs (identical to the 10-year backtest's), Yahoo results dates, predictions, and retraining |
| `ml/models/dip_rank_weighted.json`, `dip_rank_trees_eps.json` (+ `_meta.json`) | The new rankings' trained models |
| `company_names.json` | Company name of each stock, used to search Google News and Bing News for headlines |
| `my_trades.py` | The 💼 My Trades tab (status of each trade vs the +8.5% target and 90-day review); table `my_trades` |
| `expectations.json` | "What to expect" numbers for the stock panel (10-year backtest of Shortlist picks by market state and Score band) |
| `news.py`, `bse_codes.json` | Headlines (Google News, Bing News, Yahoo) and the company's BSE filings for the stock panel and the AI lines; information only. Also the results dates for the 📅 heads-up (`bse_results_meetings`, `bse_upcoming_results`) |
| `score_v2.py` | Score v2: turns the trees + surprise model into the 0–100 Score when `SCORE_V2_ENABLED` is on; falls back to the normal Score on any failure |
| `listing.py`, `listing_dates.json` | First trading date of each stock, for the "skip recent listings" rule; a stock missing from the file is looked up once on Yahoo |
| `market_state` table | Market breadth (share above the 200-day average) per scan date, saved by `ml/shadow_picks.py`; drives the weak-market banner |
| `ml/models/shadow_ml2_trees.json` | The ML-2 tree model used in the combined score (with a `_meta.json` describing it) |
| `SCORING_AND_RESULTS.md` | A shorter plain-language guide to the scoring and results |
| `requirements.txt` | Python packages |
| `.streamlit/` | Streamlit theme, plus secrets (secrets are never committed) |

---

## 13. Known limitations and small issues

- **Past results don't guarantee future results.** About 4 years of data, with one very strong year (2023).
- **How losers are handled matters a lot.** The KPIs assume a stock that doesn't reach +8% is sold after 3 months. Real results will differ if losers are cut earlier or held longer.
- **The score doesn't find more winners than a random dip.** Its edge is fewer bad drops, so the profit per trade is thin, especially in normal years.
- **The stock lists need manual updates** when NSE rebalances its indexes (twice a year).
- **Price data depends on Yahoo Finance**, which sometimes drops tickers after corporate actions (for example TATAMOTORS.NS no longer returns data).
- **NSE holidays:** the scheduled scan only skips weekends. On an exchange holiday it re-scans the last session's prices under that day's date; ML tracking isn't duplicated (it's keyed by the price date).
- **Portfolio Analyzer** recommends only established funds (₹1,000 Cr+, ₹5,000 Cr+ for liquid, with a 5-year record where the category has enough such funds). It judges funds on past returns, which can change, and doesn't know about tax, the person's other savings, or when each unit was bought (so exit loads on moving money are a reminder, not a calculation).
- **"Why it dropped"** is the LLM's reading of recent headlines, the company's BSE filings and price numbers. Headlines come from Google News and Bing News (Yahoo only when those find few; its NSE news has been down since December 2026); only headlines naming the company are kept, but a name shared with something else can still let an odd one through. With no headlines it says "No clear company news". Treat it as a hint, not a fact.
- **Fund overlap** uses last month's disclosed holdings, so it lags real portfolios by a few weeks.
- **Mutual fund exit loads:** only 64 of the biggest funds were checked by hand; the rest show a typical value for their category, which can be wrong for a particular fund. The hand-checked ones can also go stale; re-check them now and then and update `MF_EXIT_LOADS_CHECKED`. The NAV and expense-ratio sites are free community services with no guarantee; if one is down, that column shows "—". A few new funds have no expense ratio or size in Kuvera's data, so they sort last.
- **Heads-up data** depends on BSE's board-meeting notices (companies announce results meetings only days to ~2 weeks ahead, so further out the date is Yahoo's estimate or missing) and NSE's public price-band file. If either can't be reached, those flags are simply missing.

---

## 14. Glossary

| Term | Plain meaning |
|---|---|
| **Dip** | A stock that has fallen from its recent high |
| **RSI (Relative Strength Index)** | A 0–100 gauge of recent buying vs selling. Below 50 means sellers have been stronger; 35 or below is "oversold" |
| **MACD** | Compares a fast and a slow moving average of the price. A cross above its signal line suggests a turn up |
| **MACD histogram** | The gap between the MACD line and its signal line. Rising means the turn is building |
| **Fibonacci levels** | Levels between a recent low and high (23.6%, 38.2%, 50%, 61.8%) where pullbacks often pause |
| **Swing** | One up-move or down-move in price |
| **Sector tailwind** | The stock's whole sector is rising |
| **Hit rate** | Out of 100 picks, how many reached +8% |
| **Fell −8% first** | Dropped 8% below the buy price before reaching +8% |
| **Backtest** | Testing the method on past data as if it had been used then |
| **2022–24 / 2025–26 check** | Choose an idea on the earlier years, then confirm it on later years it never saw |
| **Round-trip charges** | All costs of buying and selling once (about 0.45%) |
| **Top 15 / shortlist** | The 15 highest-scoring stocks (plus Gold and Silver) shown in the app |
