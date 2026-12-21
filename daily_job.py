"""
Scheduled jobs for hands-free running (see .github/workflows/). Each command
exits non-zero when something needs attention, so GitHub emails you about
the failed run - no extra accounts or passwords needed.

    python daily_job.py scan            # after-close daily scan + health check
    python daily_job.py backup <dir>    # dump every database table to CSV
    python daily_job.py verdict <file>  # monthly safety check (markdown) for the monthly issue
    python daily_job.py parity          # weekly match check: tracked trees + surprise list vs the backtest code
    python daily_job.py funds           # download every mutual fund category and save it to the database

The scan runs the exact same pipeline as the app's "Run Full Scan Now"
button (scheduler.run_pipeline), so scores, the shortlist and the ML
tracking are identical - it just doesn't need anyone to open the page.
"""

import os
import sys

import pandas as pd

import config
import db_handler
from scheduler import is_trading_day, run_pipeline

GTT_TARGET_MULT = 1.085
MAX_MISSING_STOCKS = 5


def _summary(md):
    """Print, and add to the GitHub Actions run page when running there."""
    print(md)
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(md + "\n")


def _require_cloud_db():
    """On GitHub Actions a local SQLite file vanishes after the run - refuse to scan into it."""
    if os.getenv("GITHUB_ACTIONS") and not (config.TURSO_DATABASE_URL and config.TURSO_AUTH_TOKEN):
        _summary("❌ TURSO_DATABASE_URL / TURSO_AUTH_TOKEN repository secrets are not set, so results "
                 "would be thrown away. Add them under Settings → Secrets and variables → Actions.")
        return False
    return True


def cmd_scan():
    # A scheduled run obeys the config.py switch; a manual "Run workflow"
    # click (or running this by hand) always scans.
    if os.getenv("GITHUB_EVENT_NAME") == "schedule" and not config.DAILY_AUTO_SCAN:
        _summary("Daily auto-scan is switched off (DAILY_AUTO_SCAN = False in config.py) - skipped.")
        return 0
    if not is_trading_day():
        _summary("Weekend - no scan.")
        return 0
    if not _require_cloud_db():
        return 1

    shortlist, commentary, scan_date = run_pipeline(background=False)

    meta = db_handler.get_scan_meta(scan_date)
    total = meta.get("universe_size") or len(config.SCAN_UNIVERSE)
    loaded = meta.get("loaded_count")
    run = db_handler.get_shadow_run(scan_date) or {}
    problems = []
    if loaded is None or loaded < total - MAX_MISSING_STOCKS:
        problems.append(f"only {loaded}/{total} stocks loaded")
    if run.get("status") != "done":
        problems.append(f"ML-2 didn't finish ({run.get('status', 'no record')}: {run.get('message', '')})")
    if shortlist.empty:
        problems.append("the shortlist is empty")
    ai_note = ""
    if isinstance(commentary, str) and commentary.startswith("AI analysis skipped"):
        ai_note = "AI write-ups skipped (LLM_API_KEY secret not set) - everything else is unaffected."

    ranks = pd.DataFrame()
    if run.get("shadow_scan_date"):
        ranks = db_handler.get_shadow_ranks(run["shadow_scan_date"])
    rank_of = dict(zip(ranks["ticker"], ranks["blend70_rank"])) if not ranks.empty else {}

    lines = [f"## SwingEdge scan {scan_date}",
             f"Loaded {loaded}/{total} stocks · ML-2: {run.get('status', 'no record')}", ""]
    if problems:
        lines += ["### ⚠️ Needs attention", *[f"- {p}" for p in problems], ""]
    if ai_note:
        lines += [f"_{ai_note}_", ""]
    if not shortlist.empty:
        lines += ["| Stock | Score | Close | +8.5% Target | Combined # |", "|---|---|---|---|---|"]
        for _, r in shortlist.iterrows():
            cr = rank_of.get(r["ticker"])
            lines.append(f"| {r['ticker'].replace('.NS', '')} | {r['score']:.0f} | ₹{r['close']:,.2f} | "
                         f"₹{r['close'] * GTT_TARGET_MULT:,.2f} | {'—' if cr is None else '#' + str(int(cr))} |")
    _summary("\n".join(lines))
    return 1 if problems else 0


# Trading data only. Tables holding people's email addresses (logins, usage
# events, per-user watchlists and custom analyses) are left out on purpose:
# on a public repository, Actions backup files can be downloaded by others.
BACKUP_TABLES = ["scans", "signals", "sector_trends", "ai_commentary_cache",
                 "ml_predictions", "shadow_picks", "shadow_ranks", "shadow_runs", "market_state"]


BACKUP_CHUNK_ROWS = 500


def _read_table_in_chunks(conn, table):
    """Whole table as a DataFrame, read BACKUP_CHUNK_ROWS rows per request. The
    hosted database answers over HTTP, and one SELECT * of a large table can be
    refused or time out (the 13 Dec 2026 backup failed at this step)."""
    frames, last = [], None
    while True:
        if last is None:
            rows = conn.execute(f"SELECT rowid AS _rid, * FROM {table} ORDER BY rowid LIMIT ?",
                                (BACKUP_CHUNK_ROWS,)).fetchall()
        else:
            rows = conn.execute(f"SELECT rowid AS _rid, * FROM {table} WHERE rowid > ? ORDER BY rowid LIMIT ?",
                                (last, BACKUP_CHUNK_ROWS)).fetchall()
        if not rows:
            break
        frames.append(pd.DataFrame([dict(r) for r in rows]))
        last = rows[-1]["_rid"]
        if len(rows) < BACKUP_CHUNK_ROWS:
            break
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop(columns="_rid")


def cmd_backup(out_dir):
    if not _require_cloud_db():
        return 1
    os.makedirs(out_dir, exist_ok=True)
    counts, failed = {}, {}
    with db_handler.get_connection() as conn:
        existing = {r["name"] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for t in [t for t in BACKUP_TABLES if t in existing]:
            # One bad table must not lose the others - carry on and report it.
            try:
                df = _read_table_in_chunks(conn, t)
                df.to_csv(os.path.join(out_dir, f"{t}.csv"), index=False)
                counts[t] = len(df)
            except Exception as e:
                failed[t] = f"{type(e).__name__}: {str(e)[:300]}"
    lines = [f"- {t}: {n} rows" for t, n in counts.items()]
    lines += [f"- ❌ {t}: {err}" for t, err in failed.items()]
    _summary("## Database backup\n" + "\n".join(lines))
    return 0 if counts and not failed else 1


def cmd_verdict(out_file):
    if not _require_cloud_db():
        return 1
    from ml.shadow_picks import STOP_WEEKS, VERDICT_NAMES, evaluate, verdict_numbers, verdict_text
    _, detail = evaluate()
    nums = verdict_numbers(detail)
    weeks, verdict = verdict_text(nums)
    lines = ["Monthly safety check of the tracked lists, on trades logged since tracking started (same rules "
             "as the backtest: buy next open, sell at +8%, else close after 63 trading days). Which list to "
             "use is decided on the 9-year backtest; this only checks that trees + surprise isn't doing far "
             "worse than it ever did in the past.", "",
             f"**Finished weeks: {min(weeks, STOP_WEEKS)} / {STOP_WEEKS}**", "",
             f"**Safety check:** {verdict}", "",
             "| List | Finished trades | Net profit per 100 trades (₹10k each) | Deep losers (>15% down) |",
             "|---|---|---|---|"]
    for v, label in VERDICT_NAMES.items():
        x = nums[v]
        money = f"₹{x['rs_per_100']:,.0f}" if x["rs_per_100"] is not None else "—"
        deep = f"{x['deep']} ({x['deep_per_100']:.1f} per 100)" if x["n"] else "—"
        lines.append(f"| {label} | {x['n']} | {money} | {deep} |")
    md = "\n".join(lines)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(md)
    _summary(md)
    return 0


def cmd_parity():
    """Weekly match check: the tracked trees + surprise lists, rebuilt the backtest's way, must match."""
    if not _require_cloud_db():
        return 1
    from ml.shadow_picks import PARITY_MIN_SAME, parity_check
    res = parity_check()
    if not res:
        _summary("## Match check\nNo trees + surprise lists logged yet - nothing to check.")
        return 0
    lines = [f"- {'✅' if r['ok'] else '❌'} {r['scan_date']}: {r['same']} of {r['logged']} picks match" for r in res]
    bad = [r for r in res if not r["ok"]]
    note = ("All match." if not bad else
            f"❌ Fewer than {PARITY_MIN_SAME} of 15 picks match on {len(bad)} date(s): the live list and the "
            "backtest code disagree (a data or code problem). Check before trusting trees + surprise. "
            "A scan run while the market was open can explain 1-2 differences, not more.")
    _summary("## Match check: trees + surprise, live vs backtest code\n" + "\n".join(lines) + "\n\n" + note)
    return 0 if not bad else 1


def cmd_funds():
    """Refresh the saved mutual fund data (the tabs also do this by themselves in the background)."""
    import mutual_funds
    res = mutual_funds.refresh_all()
    _summary("## Mutual fund data refresh\n" + "\n".join(
        f"- {cat}: {'✅' if ok else '⚠️ incomplete, old copy kept'} ({n} funds)" for cat, (ok, n) in res.items()))
    return 0 if all(ok for ok, _ in res.values()) else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "scan":
        sys.exit(cmd_scan())
    if cmd == "backup" and len(sys.argv) > 2:
        sys.exit(cmd_backup(sys.argv[2]))
    if cmd == "verdict" and len(sys.argv) > 2:
        sys.exit(cmd_verdict(sys.argv[2]))
    if cmd == "parity":
        sys.exit(cmd_parity())
    if cmd == "funds":
        sys.exit(cmd_funds())
    print(__doc__)
    sys.exit(2)
