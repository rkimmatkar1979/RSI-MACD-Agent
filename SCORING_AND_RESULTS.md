# SwingEdge – Stock Scoring and Top 15 Shortlist

*Last updated: 8 December 2026*

This document explains how the app picks stocks:

- the objective;
- which stocks it looks at;
- how every stock is scored;
- how the top 15 shortlist is made;
- how well this method has worked on past data.

---

## 1. The objective

The app has one job: **find good dips to buy.**

- A **dip** is a stock that has fallen from its recent high and is **starting to turn back up**.
- The app gives the **entry**: which stocks are worth buying right now.
- **You handle the selling yourself.** The aim is roughly **+8% to +9% per trade**.
- **There is no fixed holding time.** Some stocks reach the target in 3 weeks, others take 4–5 months. It depends on the stock.
- The signals are read **together**. A good dip is one where several things line up at the same time:
  - RSI is low and recovering;
  - MACD is turning up;
  - the stock has room to climb back;
  - its sector is moving up.

  Fibonacci matters the least.
- Everything works on **daily candles**: one candle per trading day.

The app is **not** a momentum tool. It does not chase stocks that are already running up.

---

## 2. Which stocks it looks at

| Group | Number | What it is |
|---|---|---|
| Nifty 100 | 100 | The 100 biggest companies on NSE |
| Nifty Midcap 150 | 150 | The next 150 companies by size |
| Gold ETF (TATAGOLD.NS) | 1 | Always shown, whatever its score |
| Silver ETF (TATSILV.NS) | 1 | Always shown, whatever its score |
| **Total** | **252** | |

- The stock lists match NSE's official index lists as of **8 December 2026**.
- Price data is daily candles from Yahoo Finance, about the last 1 year for each stock.

---

## 3. How each stock is scored

Every one of the 250 stocks gets a **score out of 100**. The score is the total of five checks:

| Check | Max points | What it is looking for |
|---|---|---|
| MACD turning up | **30** | The fall is ending and the trend is turning up |
| Swing potential | **30** | The stock has room to climb about 8% |
| RSI recovering | **25** | The stock is oversold and starting to recover |
| Fibonacci level | **10** | Price is sitting on a common support level |
| Sector tailwind | **5** | The stock's whole sector is moving up |
| **Total** | **100** | |

Each check is explained below.

### 3.1 MACD turning up (max 30 points)

**What MACD is:** MACD compares a fast average of the price with a slower one. When the fast one crosses above the slow one (the "signal line"), it usually means a fall is ending and an up-move is starting.

**How points are given:**

| Situation | Points |
|---|---|
| MACD crossed above its signal line **today** | 30 |
| It crossed a few days ago | Fewer points the older the cross: 1 day ago = 27, 2 days = 24, 5 days = 15 |
| It crossed **10 or more days ago** | 0 (too old) |
| It hasn't crossed yet, but the gap has been closing for 5 days in a row (an early sign) | 15 |
| None of the above | 0 |

**One more rule:** if MACD is already far above zero when it crosses, the stock is probably already in the middle of a rally rather than coming out of a dip. Its points are cut. The further above zero it is, the bigger the cut. "Far" is measured against that stock's own normal MACD range, so each stock is judged against itself.

### 3.2 Swing potential (max 30 points)

**What it asks:** can this stock realistically climb about 8% from here?

It looks at two things:

1. **Room to climb (60% of the weight):** how far the current price is below its recent high (the high of the last 90 days). A stock 10% below its high has more room to bounce than one 2% below.
2. **Track record (40% of the weight):** how big this stock's normal up-moves have been over the last 3 months. A stock that usually moves 10% when it rises is more likely to make an 8% move than one that usually moves 3%.

The two numbers are blended:

> Swing number = 0.6 × (room to climb) + 0.4 × (usual up-move size)

| Swing number | Points |
|---|---|
| 7.5% or more | Full 30 |
| Less than 7.5% | Less, in proportion. For example, 3.75% gives 15 points. |

### 3.3 RSI recovering (max 25 points)

**What RSI is:** RSI runs from 0 to 100 and measures how hard a stock has been bought or sold over the last 14 days.

- **Below 50:** sellers have been stronger.
- **35 or below:** heavily sold (oversold).

**The main rule:** RSI must be **below 50 AND rising today** compared with yesterday.

- If RSI is low but **still falling**, the stock is still dropping and gets **0**. The app waits for the turn instead of catching a falling knife.
- If RSI is 50 or above, it's not a dip, so it gets **0**.

**How many points, once RSI is below 50 and rising:**

| RSI value | Points |
|---|---|
| 35 or lower | 25 (full) |
| 38 | 20 |
| 40 | about 16.7 |
| 42.5 | 12.5 |
| 45 | about 8.3 |
| 50 | 0 |

The lower the RSI when it turns up, the deeper the dip, and the more points it gets.

### 3.4 Fibonacci level (max 10 points)

**What it is:** take the lowest and highest price of the last 90 days. Some in-between levels often act as a floor where price bounces. These are the 23.6%, 38.2%, 50% and 61.8% pullback levels.

| Situation | Points |
|---|---|
| Price within 1% of the **50% or 61.8%** level (the strongest ones) | 10 |
| Price within 1% of the **23.6% or 38.2%** level | 5 |
| Not near any level | 0 |

**The order of the high and the low matters.** These levels are only a floor when the stock went **up first** (the 90-day low came *before* the 90-day high) and is now pulling back. If the high came first, the stock has been **falling**, and the same levels act as a **ceiling** where a bounce often stalls. In that case the stock gets **0 Fibonacci points**, and the app says why in the reasons.

This check has the smallest weight because it matters the least.

### 3.5 Sector tailwind (max 5 points)

**What it asks:** is the stock's whole sector (for example Banking, IT or Pharma) rising?

The app works out each sector's average move over the last **10 trading days**, using all the stocks in that sector.

The stock gets **5 points** only if **both** of these are true:

- its sector is up **1.5% or more** over those 10 days, **and**
- RSI or MACD is already showing a turn up for this stock.

The sector alone doesn't count. It only adds to a stock that is already turning.

### 3.6 Volume

Volume is shown on screen so you can see it, but it **does not add any points** to the score.

---

## 4. A worked example

Here is a made-up stock on one day:

| Check | What the stock shows | Points |
|---|---|---|
| MACD | Crossed above its signal line 2 days ago; MACD still below zero, so no cut | 30 × (1 − 2/10) = **24** |
| Swing potential | 6% below its 90-day high; usual up-move 9%. Swing number = 0.6 × 6% + 0.4 × 9% = 7.2% | 30 × 7.2 / 7.5 = **28.8** |
| RSI | RSI is 40 and higher than yesterday | 25 × (50 − 40) / 15 = **16.7** |
| Fibonacci | Price is 0.5% from the 61.8% level | **10** |
| Sector | Sector is up 2% in 10 days, and RSI/MACD are turning up | **5** |
| **Total** | | **84.5 out of 100** |

A score like this would almost certainly put the stock in the top 15.

Now a stock that is still falling:

- RSI 32 but lower than yesterday → 0
- MACD below the signal line and the gap still widening → 0
- Sector down → 0
- 12% below its high, with a usual up-move of 8% → swing number 10.4% → 30
- Not near a Fib level → 0
- **Total: 30.** It probably won't make the top 15. It has fallen a lot, but it hasn't started turning up yet.

---

## 5. How the top 15 shortlist is made

1. The app downloads the latest daily candles for all 250 stocks plus Gold and Silver.
2. It works out every stock's RSI, MACD, Fibonacci levels, swing numbers and sector trend.
3. It gives every stock its score out of 100, as explained in section 3.
4. Any stock scoring **below 20** is removed.
5. The rest are sorted from highest to lowest score.
6. The **15 highest** become the shortlist.
7. **Gold and Silver are added** to the shortlist every time, whatever their score.

So the shortlist shows **up to 15 stocks plus Gold and Silver.**

For each stock on the shortlist, the app shows:

- the score and how it is split across the five checks;
- the reasons in plain words;
- an AI write-up with a suggested entry, stop-loss and target.

**When the scan runs:** the first time the page is opened each trading day, the scan runs automatically. You can also run it by hand with the **Run Full Scan Now** button.

---

## 6. How the method was tested on past data

To see whether the top 15 picks actually work, we went back in time and pretended to use the app every week from **late 2022 to late 2026**: 185 dates in total.

On each of those dates:

1. **Only the stocks that were really in the Nifty 100 or Midcap 150 on that date were used.** This includes companies that later dropped out of the index. Otherwise the test would quietly include only today's winners and look better than reality.
2. **Every stock was scored** using only the price data available up to that day. Nothing from the future was used.
3. **The top 15 by score were picked**, exactly as the app does.
4. Each pick was **bought the next morning** at the opening price.
5. **If the price reached 8% above the buy price, it was sold there.** Profit is 8% minus about 0.45% for brokerage, STT, stamp duty and other charges, so **+7.55%**.
6. **If it never reached +8% within 63 trading days** (about 3 months), it was sold at whatever the price was then.

The 3-month limit is only there so the test has an end point. It is not a trading rule. In real life you may hold longer or sell earlier.

In total that is **2,775 trades**: 15 picks × 185 dates.

---

## 7. Results

### 7.1 How many picks reach +8%

| Time after buying | Picks that reached +8% (out of 100) |
|---|---|
| Within about 1 month (21 trading days) | 36 |
| Within about 2 months (42 trading days) | 53 |
| **Within about 3 months (63 trading days)** | **63** |

- For the picks that got there, the typical time was **about 18 trading days**, roughly 3½ weeks.
- About **43 out of 100** picks dropped 8% below the buy price at some point before reaching +8%. Some of them still recovered and reached +8% later.

### 7.2 Profit and loss on 100 trades of ₹10,000 each

| Out of 100 trades | What happened | Money |
|---|---|---|
| 63 | Reached +8%, sold at +7.55% after charges | **+₹47,500** |
| 6 | Never reached +8%, but ended with a small profit | small gain |
| 8 | Ended 0–5% down | small loss |
| 9 | Ended 5–10% down | loss |
| 11 | Ended 10–20% down | bigger loss |
| 3 | Ended more than 20% down (worst single trade: −65%) | big loss |
| **The 37 that missed, together** | Average about −8.6% each | **−₹31,800** |
| **Total for 100 trades** | | **about +₹15,600** |

**Each ₹10,000 trade made about ₹156 on average, about +1.6%.** On average, money stayed in a trade for about **2 months**.

### 7.3 Year by year

| Year | Average result per trade | Picks that reached +8% (out of 100) |
|---|---|---|
| Late 2022 (only 45 trades) | −7.1% | 42 |
| 2023 | +4.1% | 73 |
| 2024 | +0.7% | 62 |
| 2025 | +0.9% | 58 |
| 2026 | +0.8% | 59 |

2023 was a very strong year for the market and carries a large share of the profit. In a normal year, the average was closer to **+0.7% to +0.9% per trade**.

### 7.4 Compared with buying any dip without the app

A **"random dip"** here means any stock at least 8% below its 90-day high, picked with no score at all.

| | App's top 15 | Random dip |
|---|---|---|
| Reached +8% (out of 100) | 63 | 64 |
| Dropped 8% below the buy price before reaching +8% (out of 100) | about 43 | about 46 |
| Average result per trade | about +1.6% | about +1.3% |

---

## 8. What the results mean

1. **About 63 out of 100 picks reach +8%.** That's roughly the same as picking any dip, so the score does not find more winners.
2. **The score's real value is avoiding bad dips.** Its picks fall 8% below the buy price less often than random dips: about 43 against 46 out of 100. That is why each trade makes a bit more on average (+1.6% against +1.3%).
3. **A losing trade costs more than a winning trade earns.**
   - A winner makes about ₹755.
   - A loser costs about ₹860 on average.
   - So the method only works because most trades win. You need about **53 winners out of 100 just to break even**. The app currently gets about 63.
4. **Most trades that win, win fairly quickly**, in about 3½ weeks. Trades that drag on past 2–3 months are more likely to end as losers.

---

## 9. Things to keep in mind

- **Past results don't guarantee future results.** About 4 years of data is not very long, and one strong year (2023) carries a lot of the profit.
- **How you handle losing trades makes a big difference.** The test sells any stock that hasn't reached +8% after 3 months, whatever its price. Your real results will differ if you:
  - cut losers earlier;
  - hold them longer until they recover;
  - put different amounts into different stocks.
- **The score is a screen, not a guarantee.** It narrows 250 stocks down to 15 worth looking at. It doesn't promise any one stock will go up.
- **This is not investment advice.** It describes how a screening method performed on past data.
