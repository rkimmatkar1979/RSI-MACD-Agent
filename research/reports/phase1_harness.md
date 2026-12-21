# Phase 1 – One standard benchmark (19 Dec 2026)

`research/harness.py`, run with `python -m research.harness` (15 seconds). Every later test goes through it.
It reproduces both December baselines **exactly**: live score ₹10,834 and trees + surprise ₹18,470 per 100 trades
(2018 – Sep 2026, +8% exit, top 15 per test date, 6,435 trades each).

| 2018 – Sep 2026 (per 100 trades of ₹10,000) | Live score | Trees + surprise |
|---|---|---|
| ₹ per 100 trades | 10,834 | **18,470** |
| Winners /100 | 65.3 | 69.3 |
| Deep losers (< −15%) /100 | 9.7 | 8.6 |
| Median days to target | 16 | 14.5 |
| Profit per ₹10k per 30 days held | ₹91 | ₹169 |
| 2018 | −6,356 | −11,430 |
| 2019–20 | 8,806 | 21,456 |
| 2021–22 | 13,724 | 25,453 |
| 2023–24 | 24,627 | 31,437 |
| 2025–26 | 3,754 | 9,033 |
| Normal weeks | 2,768 | 11,671 |
| Weak weeks | 42,541 | 45,196 |
| Rank link in the dip pool (per date) | 0.01 (z −0.85) | 0.03 (z 2.67) |
| Best tenth of the dip pool | 12,063 | 19,314 |
| Worst tenth | 11,129 | 1,678 |
| **Best − worst tenth** | **934** | **17,636** |
| vs live (95% range) | – | +7,636 (+3,800 .. +12,994) |
| z vs live (block bootstrap) | – | 3.26 |
| Chance it's real after 52 ideas (deflated Sharpe) | – | **90%** |
| Passes the bar? | – | No (2018 lost ₹5,073 vs live) |

What this says, plainly:
- **The live score can't tell good dips from bad ones.** Its best tenth and worst tenth make almost the same money
  (₹12,063 vs ₹11,129). Its profit comes from *when* it buys (weak weeks ₹42,541) not *which* dip.
- **Trees + surprise mostly avoids the losers.** Its worst tenth makes ₹1,678, and its best ₹19,314.
- **In normal weeks the live score earns almost nothing** (₹2,768 per 100 trades, about ₹28 a trade).

Definitions used everywhere from now on:
- Test dates every 5th session; trades buy at the next open, sell when the High reaches the target, else close
  at session 63; 0.45% charges. "Weak week" = under 40% of stocks above their 200-day average.
- **z** = moving-block bootstrap (blocks of 13 dates, longer than one trade) on the per-date difference vs live.
- **Rank link** = Spearman correlation between the ranking and the result among dips ≥5% below the 90-day high,
  averaged over dates; z uses every 13th date.
- **Deflated Sharpe** (Bailey & López de Prado): Sharpe of non-overlapping 13-date block means of the difference vs
  live, compared with the best that N useless ideas would reach by luck; N = the ledger count (52 now).
- Profit per ₹10k per 30 days = total ₹ ÷ total trading days held × 30 (a trade that misses is held 63 days). This
  differs slightly from the ₹164 in the docs, which used a different day count.
- Pass bar (unchanged): ≥ +₹2,000 per 100 trades, z ≥ 3.05, better in every period, no more deep losers.
