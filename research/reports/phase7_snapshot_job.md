# Phase 7 – Proposal: save data that has no history (19 Dec 2026)

**Proposal only. Nothing here is built.**

## Why

Some data can't be tested because nobody keeps its history. Yahoo shows only *today's* analyst estimates. Shareholding and
pledge levels are hard to get for past dates. Insider-buying direction isn't in the BSE filings we can reach. The only
way to test these ideas later is to start saving a snapshot every day now. In 2–3 years there will be enough history
to run the same walk-forward tests as everything else.

## What to save (the 250 stocks + Smallcap fill-ins, after the daily scan)

| Table | One row per | Fields | Source | History elsewhere? |
|---|---|---|---|---|
| `snap_estimates` | day × stock | analysts' target price (mean / high / low), number of analysts, recommendation (1–5), EPS estimate this year / next year, EPS estimate 7 / 30 / 60 / 90 days ago, number of upward / downward revisions | Yahoo `.info`, `eps_trend`, `eps_revisions` | **No** – the main reason for this job |
| `snap_holding` | week × stock (Fridays) | promoters %, institutions %, insiders %, number of institutions | Yahoo `major_holders` (weekly is enough: it changes quarterly) | Partly (BSE quarterly filings) |
| `snap_filings` | filing | every new BSE filing for the stock: time, category, sub-category, headline (pledges, Reg 29/31 SAST, insider trades, results, orders) | BSE API (already used by the app's news section) | Yes for 5 years on BSE, but saving daily keeps the exact time we *saw* it |
| `snap_delivery` | day × stock | traded qty, delivered qty, delivery % | NSE MTO archive file (already used for the Dec test) | Yes (NSE archive) – saved only so the live app has it without downloads |

Pledge % and the direction of insider trades aren't in any source the app can reach today. `snap_filings` keeps the
filings themselves, so if a source turns up later they can be matched up.

## How it would run

- A new step in the existing **Daily scan** GitHub Action, after `python daily_job.py scan`:
  `python daily_job.py snapshots`. It must not be able to fail the scan: its own try/except, and it reports in the run summary.
- Yahoo calls: about 250 × 3 a day. Yahoo blocks bursts (the "Invalid Crumb" errors seen this week), so it uses 2 threads,
  retries failures once, and runs *after* the scan (never alongside the price downloads). Expected 3–6 minutes.
- **A missing answer is saved as missing, never as zero.** Every row stores the time it was fetched.
- New tables go into `BACKUP_TABLES` (no personal data in them).

## Cost

| Item | Estimate | Limit (Turso free plan: 10M rows written a month, 5 GB storage – confirm at turso.tech/pricing) |
|---|---|---|
| Rows written | ~250 estimates + ~50 filings + ~250 delivery a day, + 250 holding rows a week ≈ **12,000 a month** | 0.1% of 10M |
| Storage | ~300 bytes a row → **~45 MB a year** | 1% of 5 GB a year |
| GitHub Actions time | +3–6 minutes per weekday ≈ 60–130 minutes a month | Free for public repos |
| Money | **₹0** on today's plans | – |

## What it would let us test (from ~2028–29)

- Do analyst **estimate cuts** in the 30 days before a dip mark the dips that keep falling? This is the closest thing to
  the "earnings surprise" input, which already helps.
- Do falls in **promoter holding**, or new pledges, predict deep losers?
- Does **delivery %** on the dip day help live? It was −₹676 in the December test, so this is mainly for checking.

## Decision needed

Build `daily_job.py snapshots` plus the four tables? It's about a day of work and touches only `daily_job.py`, `db_handler.py`
and the scan workflow, never the score.
