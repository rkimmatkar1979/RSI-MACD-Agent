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
| – | 19 Dec 2026 | Phase 2 data fixes, baselines re-measured | phase2_data_fixes.yaml | done 20 Dec: new standard D = live ₹10,871, trees ₹17,601 (z 2.59), see reports/phase2_data_fixes.md | no |
| – | 19 Dec 2026 | Phase 3 Nifty 500 holdout (validation of trees + surprise) | phase3_holdout_nifty500.yaml | done 20 Dec: trees ₹10,484 vs live ₹4,246 on unseen stocks, rank link z 3.96; lost 2019–20, no pass | no |
| – | 19 Dec 2026 | Phase 4 verdict-rule power check | phase4_verdict_power.yaml | done 20 Dec: today's rule at 75 trades picks the better list 44%, false alarm 33% | no |
| 53 | 19 Dec 2026 | Phase 5 policy c: trees top 10 normal / top 15 at 2x weak | phase5_portfolio.yaml | ran 20 Dec before the owner dropped Phase 5; not reported or pursued (counted because it was run) | yes |
| 54 | 19 Dec 2026 | Phase 5 policy d: Shortlist top 10 normal / top 15 at 2x weak | phase5_portfolio.yaml | ran 20 Dec before the owner dropped Phase 5; not reported or pursued | yes |
| 55 | 19 Dec 2026 | Phase 6a week-quality sizing 0.5/1/2x | phase6_week_quality_and_parts.yaml | FAIL: XIRR 10.8% vs 11.1% (1x) and 12.9% (2x weak) | yes |
| 56 | 19 Dec 2026 | Phase 6b rank by expected ₹ from outcome in parts | phase6_week_quality_and_parts.yaml | FAIL: ₹14,504 vs trees ₹17,601 (z −1.57) | yes |

**Running count: 56**
