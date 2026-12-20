# Phase 4 – How reliable is the March 2027 verdict rule? (report only, 20 Dec 2026)

Rules saved before running: `research/prereg/phase4_verdict_power.yaml` (R5/R6 were added in a dated amendment after a first look
at R1–R4 on the December data). Run: `python -m research.phase4_power rows_R_new.pkl trees_D.pkl ret85`. Data: baseline D,
428 weeks, trees + surprise (₹17,601) vs live score (₹10,871) per 100 trades.

Every possible run of consecutive weeks was tried (live tracking sees consecutive weeks, so good and bad market spells stay together).
"Picks trees" = how often the rule chooses the list that is better over 9 years. "False alarm" = how often it chooses a list that has
**no** real edge (lists swapped at random week by week, 2,000 times; for R5/R6, the model's predictions shuffled, 200 times).

| Weeks (trades per list) | R1 today's rule: more ₹ AND strictly fewer deep losers | R2 same with "no more" deep losers | R3 weekly differences, t > 1 | R5 whole dip pool, rank link | R6 whole dip pool, top third − bottom third |
|---|---|---|---|---|---|
| 5 (75), the March plan | **44%** / false alarm 33% | 54% / 43% | 34% / 19% | 41% / 23% | 46% / 23% |
| 10 (150) | 50% / 35% | 56% / 42% | 39% / 18% | 41% / 22% | 50% / 23% |
| 20 (300) | 55% / 37% | 56% / 40% | 44% / 17% | 48% / 22% | 58% / 22% |
| 40 (600) | 72% / 38% | 74% / 40% | 60% / 17% | 54% / 19% | 71% / 18% |

R4 ("switch unless the live gap is worse than history's bottom 10%") picks trees 90% of the time by design, but it also passes a list
with no edge 73–87% of the time, so it can't spot a broken model either.

## What this says

- **Today's rule at 75 trades is worse than a coin flip** at finding the better list (44%), and a third of the time it would "find" a
  list with no edge. More ₹ and fewer deep losers in 5 weeks is mostly the market of those 5 weeks.
- **No rule based on a few months of live trades can settle it.** Even 40 weeks (about 10 months) only gets to ~70% right with ~20%
  false alarms. The edge per dip is real but small (rank link ~0.03), and weeks move together.
- Using every dip in the pool (~190 a week) instead of 15 picks helps a little, not a lot. It still needs the app to log the
  trees + surprise prediction for the whole pool. The `shadow_ranks` table already logs the whole pool, but only the live score and
  the older ML-2 rank.

## Suggested rule (instead of the 75-trade horse race)

1. **Decide on the 9-year evidence**, which is ~430 weeks. Live data can't beat that in months.
2. **Use live tracking as a safety check, not a race:**
   - *Parity:* each week, confirm the live inputs and predictions match what the backtest code gives for the same day (the earnings
     surprise inputs were checked like this in December). A mismatch means a bug, and it is found in days, not months.
   - *Disaster stop:* after 20 weeks, switch back if the new list trails the live score by more than history's bottom-10% gap for
     20 weeks (about −₹6,300 per 100 trades), or has clearly more deep losers.
3. If you still want a live race, use R6 over 40 weeks (whole pool, top third minus bottom third, t > 1): ~71% right, ~18% false
   alarms. That means a verdict around late 2027, not March.

Nothing in the app was changed.
