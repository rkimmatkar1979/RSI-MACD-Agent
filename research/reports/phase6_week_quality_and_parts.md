# Phase 6 – Week quality and outcome in parts (20 Dec 2026)

Rules saved before running: `research/prereg/phase6_week_quality_and_parts.yaml`. Data: Phase 2 baseline D (+8.5%, all fixes).
Both ideas **fail**. Ledger #55 and #56.

## 6a. Week quality (average trees + surprise prediction across the week's whole dip pool)

Each year's thirds were set from earlier years only. Trees + surprise top 15, per 100 trades:

| Week-quality third | Weeks | ₹ per 100 trades | Deep losers /100 |
|---|---|---|---|
| Bottom (would get 0.5×) | 193 | 12,762 | 9.6 |
| Middle (1×) | 158 | 12,175 | 9.9 |
| Top (2×) | 77 | **40,864** | 5.5 |

The top third really is much better, but bottom and middle are the same, so halving the bottom third costs money. In the ₹10 lakh
simulator (same settings as Phase 5):

| Trees + surprise top 15 | XIRR | Worst 12 months |
|---|---|---|
| e. week-quality sizing 0.5 / 1 / 2× | 10.8% | −24.4% |
| g. 1× every week | 11.1% | −26.2% |
| h. 2× in weak weeks (today's banner rule) | **12.9%** | −26.5% |

**Fails the pre-set bar** (must beat both g and h on XIRR). The "top third" weeks are mostly the weak-market weeks the banner already
doubles. Week quality adds nothing the banner doesn't already capture.

## 6b. Outcome in parts, ranked by expected ₹

Three year-by-year models: chance of reaching +8.5% within 63 sessions, days to target (survival model, cut off at 63), chance of
falling more than 15%. Calibrated on earlier years. Expected ₹ = chance of target × 8.05% + chance of deep fall × (average deep loss)
+ the rest × (average other miss).

| 2018 – Sep 2026, per 100 trades | Trees + surprise | Expected ₹ (parts) |
|---|---|---|
| ₹ per 100 trades | **17,601** | 14,504 |
| Winners /100 | 66.1 | 66.0 |
| Deep losers /100 | **9.0** | 10.0 |
| Best − worst tenth of the dip pool | **15,132** | 6,000 |
| vs trees + surprise | – | −3,097 (z −1.57); worse in 2018, 2019–20, 2021–22 |

Why: the "reaches +8.5%" model barely tells dips apart (its predicted chances run 42%–69% and the actual hit rates don't follow
them in order). The days model has a weak link with reality (0.20). Predicting the money result directly, as trees + surprise
does, beats predicting the pieces and adding them up. This matches the December finding that a "hits +8%: yes/no" model earns less.
