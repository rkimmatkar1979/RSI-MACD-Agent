"""
Score v2 - the "trees + surprise" dip ranking as the app's one Score (built 17 Dec 2026).

OFF until the owner switches config.SCORE_V2_ENABLED on. The plan (APP_DOCUMENTATION.md
section 10E) is to decide once trees + surprise has 75+ finished live trades in the ML tab's
verdict card: switch if it made more money than the current Score with no more deep losers.

What it does when on: every stock at least 5% below its 90-day high (the dip pool the model
was trained on) gets the model's prediction (ml/dip_rank.py, ml/models/dip_rank_trees_eps.json,
the same model the "New: trees + surprise" tracked list uses). The Score is that stock's place
among today's dips, as 0-100 (100 = the model's best dip today). Stocks that aren't in a dip
get no Score v2 and can't make the Shortlist. The old Score is kept in score_breakdown as
"score_v1", and its RSI / MACD / Fib / swing / sector points stay as the plain reasons.

It never breaks a scan: if the model, the earnings data (needed for half the stocks or more)
or anything else fails, the scan falls back to the normal Score and says so in the logs.
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
import ta_engine

MIN_EARNINGS_COVERAGE = 0.5   # same guard as the tracked list (ml/shadow_picks.py)


def rescore(stocks_df):
    """
    stocks_df: the scan's scored stocks (no Gold/Silver), with ticker, sector, close, score,
    reasons and score_breakdown. Returns (new_df, note). On success new_df holds only the dip
    stocks, with score = Score v2; on any failure it is stocks_df unchanged and note says why.
    """
    try:
        from ml import dip_rank
        tickers = stocks_df["ticker"].tolist()
        with ThreadPoolExecutor(max_workers=config.SCAN_MAX_WORKERS) as ex:
            frames = {t: f for t, f in zip(tickers, ex.map(ta_engine.fetch_data, tickers)) if f is not None}
        dates = dip_rank.fetch_results_dates(list(frames))
        coverage = len(dates) / max(len(frames), 1)
        if coverage < MIN_EARNINGS_COVERAGE:
            return stocks_df, f"Score v2 skipped: earnings data for only {coverage:.0%} of stocks - normal Score used"
        bd = stocks_df["score_breakdown"].apply(lambda b: b or {})
        d = pd.DataFrame({
            "ticker": stocks_df["ticker"].to_numpy(), "sector": stocks_df["sector"].to_numpy(),
            # the plain score the model was trained on (before the bad-fundamentals points)
            "live": (stocks_df["score"] - bd.apply(lambda b: b.get("fundamentals", 0.0))).to_numpy(),
            "close": stocks_df["close"].to_numpy(),
            **{f"p_{k}": bd.apply(lambda b, k=k: b.get(k, 0.0)).to_numpy()
               for k in ("fib", "rsi", "macd", "swing", "sector")},
        })
        x = dip_rank.predict(dip_rank.build_inputs(d, frames, dates)).set_index("ticker")
        pool = x["dip_trees_eps"].dropna()
        if pool.empty:
            return stocks_df, "Score v2 skipped: no stock is 5% or more below its 90-day high - normal Score used"
        pct = (pool.rank(pct=True) * 100).round(1)
        place = pool.rank(ascending=False, method="first").astype(int)
        out = stocks_df[stocks_df["ticker"].isin(pool.index)].copy()
        n = len(pool)

        def _breakdown(row):
            b = dict(row["score_breakdown"] or {})
            b["score_v1"] = round(float(row["score"]), 2)
            b["v2_place"] = int(place[row["ticker"]])
            b["v2_pool"] = n
            return b

        def _reasons(row):
            t = row["ticker"]
            return [f"Score v2 {pct[t]:.0f}/100: the trees + surprise model ranks it #{place[t]} of today's "
                    f"{n} dips (5%+ below their 90-day high). Old Score {row['score']:.0f}/100."] + list(row["reasons"])

        out["score_breakdown"] = out.apply(_breakdown, axis=1)
        out["reasons"] = out.apply(_reasons, axis=1)
        # the owner's bad-fundamentals points (18 Dec 2026) still come off Score v2
        out["score"] = (out["ticker"].map(pct).astype(float)
                        + out["score_breakdown"].map(lambda b: b.get("fundamentals", 0.0))).clip(lower=0)
        return out, f"Score v2 used: {n} dips ranked, earnings data for {coverage:.0%} of stocks"
    except Exception as e:  # never break the scan
        return stocks_df, f"Score v2 failed ({e}) - normal Score used"
