# Phase 3 – Stocks the model never saw: Nifty 500 outside the 250 (20 Dec 2026)

Rules saved before running: `research/prereg/phase3_holdout_nifty500.yaml`. Run: `python -m research.phase3_run`.

On each test date: Nifty 500 members that were **not** in the Nifty 100 / Midcap 150 that day (681 companies over the years,
128,360 rows; 78 of them rebuilt from NSE data because Yahoo has lost them). The live score was computed among them. Trees + surprise
used the year-by-year models of baseline D, **trained only on the 250**; nothing was fitted on these stocks. +8.5% exit, all Phase 2 fixes.

| 2018 – Sep 2026, per 100 trades of ₹10,000 | Live score | Trees + surprise |
|---|---|---|
| ₹ per 100 trades | 4,246 | **10,484** |
| Winners /100 | 66.4 | 69.8 |
| Deep losers /100 | 13.7 | 12.7 |
| Median days to +8.5% | 13 | 12 |
| ₹ per ₹10k per 30 days held | 38 | 101 |
| 2018 / 2019–20 / 2021–22 / 2023–24 / 2025–26 | −44,567 / 13,939 / 4,203 / 19,710 / 3,293 | −30,415 / 5,904 / 19,453 / 26,233 / 10,798 |
| Normal weeks / weak weeks | −5,164 / 40,088 | 2,487 / 40,943 |
| Rank link in the dip pool | −0.00 (z −0.31) | **0.04 (z 3.96)** |
| Best tenth / worst tenth | 4,681 / 7,420 | 9,985 / −8,306 |
| **Best − worst tenth** | −2,739 | **18,291** |
| vs live (95% range), z | – | +6,238 (−764 .. +11,084), z 2.06 |
| Chance real after 56 ideas | – | 28% |
| Pass | – | **No** (lost 2019–20: −₹8,035) |

What it means:
- **The ranking works on stocks it never learned from.** Its rank link (z 3.96) and best-minus-worst tenth (₹18,291) are as strong as
  on the 250 or stronger. It avoids the dips that keep sinking (worst tenth −₹8,306) on unseen stocks too. It did not just memorise the 250.
- **As a pick list it doesn't pass the bar.** It lost to the live score in 2019–20, and these smaller stocks are much riskier for both
  lists (2018: −₹30k to −₹45k per 100 trades; 13 deep losers per 100).
- The live score again shows no ranking skill (best tenth earns less than worst tenth).
- These stocks are not in your trading list. This is only a check that the model generalises.
