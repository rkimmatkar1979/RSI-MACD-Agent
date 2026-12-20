# Phase 2 – Data fixes and +8.5% (19–20 Dec 2026)

Rules saved before running: `research/prereg/phase2_data_fixes.yaml`. Run: `python -m research.phase2_run`.

## What was fixed

| Fix | What it changed |
|---|---|
| **+8.5% exit** everywhere in the test tables (and the training target) | – |
| **Sectors** for 117 past stocks (were "Other") | "Other" 16.8% → 0.4% of rows; score changed on 4.1% of rows |
| **27 missing companies** rebuilt from NSE's daily files (plus 78 Nifty 500 ones for Phase 3) | +3,827 test rows (DHFL, Reliance Capital, HDFC Ltd, Mindtree, the merged PSU banks…) |
| **Results dates** (Yahoo entries with no time count from the next session; BSE's time if later) | 386 of 25,933 dates moved |
| **Training gap** 110 days (was 100) | – |
| **Yahoo price errors** (found while comparing with NSE) | 16,804 lost days (Yahoo copied the day before, e.g. ~460 stocks on 18 Mar 2025) replaced by NSE's prices; 1,290 holiday filler days dropped; 4 broken series replaced |

Found and fixed along the way:
- NSE also trades on some weekends (Budget Saturdays, Diwali Muhurat). 12 such sessions were added; without them NSE prices looked like splits.
- NSE's "previous close" is **not** adjusted on split days (Tata Steel 1:10, Nykaa 5:1 bonus). Splits are now found from the price
  jump plus volume. This affects only the 105 companies built from NSE data. A stricter and a looser rule were compared; the looser
  one mistook real crashes for splits, so the stricter one is used. Leaving those companies out changes little (below).

## Yahoo vs NSE closes

875 companies, 2.19 million stock-days compared. Days where Yahoo's and NSE's daily moves differ by more than 2%: **3,788 (0.17%)**.
Most are the 18–19 Mar 2025 Yahoo gap (918), a few Yahoo split errors (e.g. IndiaMART, Imagicaa), and the 4 broken series
(Ahluwalia Contracts, Firstsource, HCL Infosystems, J&K Bank: replaced). Full list: `SwingEdgeData\yahoo_vs_nse_gaps.csv`.
Yahoo's dividend adjustment makes old prices drift by a median 0.67% a year against NSE's.

## Old vs new baselines (2018 – Sep 2026, per 100 trades of ₹10,000)

| | Live score | Trees + surprise | Trees ahead by | z | Chance real (56 ideas) |
|---|---|---|---|---|---|
| A. December (+8%) | 10,834 | 18,470 | 7,636 | 3.26 | 89% |
| B. +8.5% only | 11,294 | 19,117 | 7,823 | 3.21 | 88% |
| C. + real sectors | 11,510 | 19,618 | 8,109 | 3.16 | 90% |
| **D. All fixes (new standard)** | **10,871** | **17,601** | **6,730** | **2.59** | **72%** |
| D without the 105 NSE-built companies | 11,425 | 18,235 | 6,810 | 2.54 | – |

D in more detail:

| | Live score | Trees + surprise |
|---|---|---|
| Winners /100 | 63.2 | 66.1 |
| Deep losers /100 | 10.2 | 9.0 |
| Median days to +8.5% | 17 | 16 |
| ₹ per ₹10k per 30 days held | 88 | 151 |
| 2018 / 2019–20 / 2021–22 / 2023–24 / 2025–26 | −7,735 / 6,649 / 15,520 / 26,491 / 2,903 | −10,231 / 21,476 / 24,617 / 29,288 / 7,241 |
| Normal weeks / weak weeks | 1,879 / 45,123 | 9,225 / 49,505 |
| Best − worst tenth of the dip pool | −259 | 15,132 |

What it means:
- **The edge of trees + surprise survives every fix** (+₹6,730 per 100 trades, fewer deep losers, ahead in 4 of 5 periods), but it is
  **less certain than December's numbers said**. Most of the drop comes from adding back the companies that later collapsed and
  fixing Yahoo's lost days. It still loses 2018.
- **The live score's ranking is worth nothing on clean data** (best tenth minus worst tenth: −₹259). Its money comes from weak weeks.
- **Dividends:** D's picks re-priced on NSE's raw prices (no dividends) make ₹9,748 (live) and ₹16,241 (trees). A real holder gets the
  dividends in cash, so the truth is between the two; the gap between the two rankings doesn't change.
- From here on, every test uses D.
