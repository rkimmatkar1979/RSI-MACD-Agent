# Experiment ledger

Every experiment that is tried is counted here, whether it passed or not. The count feeds the
deflated-Sharpe luck check in `research/harness.py` (the more ideas tried, the higher the bar).

**Rules (from 19 Dec 2026):** before an experiment runs, its rules are saved to
`research/prereg/<name>.yaml` and committed. Then it runs. Then its line here gets the result.
Information-only checks (audits, tables with no "better / worse" decision) are listed but not counted.

## Count before this ledger

Ideas tested Apr–Dec 2026 and recorded in APP_DOCUMENTATION.md sections 10, 10B, 10D and 10E:
**52 distinct ideas** (the docs counted ~45 on 17 Dec, then bad fundamentals, fast falls, dividend
yield, favour midcap, favour private over PSU, cash-rich, March 2×). Counting every variant separately
(weight mixes, thresholds, model settings) would give well over 100. The harness uses the idea count
(52) as the floor; pass `n_trials` to use more.

| # | Date | Name | Prereg file | Result | Counted |
|---|---|---|---|---|---|
| 1–52 | Apr–18 Dec 2026 | Earlier ideas (see APP_DOCUMENTATION.md 10–10E) | none (before this ledger) | 3 adopted as owner's rules, 1 adopted on evidence (weak-week 2×), 2 rankings tracked | yes |

## From 19 Dec 2026

| # | Date | Name | Prereg file | Result | Counted |
|---|---|---|---|---|---|
| – | 19 Dec 2026 | Phase 0 audit (data gaps, look-ahead checks) | – | info only, see research/reports/phase0_audit.md | no |
| – | 19 Dec 2026 | Phase 1 harness reproduces baselines (₹10,834 / ₹18,470) | – | info only, exact match | no |

**Running count: 52**
