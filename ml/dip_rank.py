"""
New dip rankings (Dec 2026), shadow-tracked next to the live score. Never used by
the Shortlist; see ml/shadow_picks.py.

Two versions, both trained on the 10-year point-in-time backtest (Apr 2016 -
Sep 2026, real Nifty 100 + Midcap 150 members on each date), predicting each
dip's money result (buy next open, sell at +8%, else close after 63 sessions,
0.45% charges), measured against that day's average dip:

  dip_weighted   ridge regression (weighted sum of 29 inputs)
  dip_trees_eps  shallow XGBoost on the same inputs + 4 earnings-surprise inputs
                 + 3 market-wide inputs (replaced the plain tree version, Dec 2026)

Pool: stocks at least 5% below their 90-day high. Inputs are per-date percentile
ranks within that pool (market inputs raw). In the year-by-year test on unseen
years (2018 - Sep 2026), per 100 trades of ₹10,000: weighted ₹18,182, trees +
surprise ₹18,470, live score ₹10,834. Each lost in at least one period (trees +
surprise only in 2018), so neither passed the pre-set bar; both are only tracked.

The input formulas here are the ones the backtest used (scratchpad
rank_features.py / long_backtest.py / long_results_test.py / surprise_test.py) - keep them
identical, or the models stop meaning anything.

Retrain:  python -m ml.dip_rank --train <rank_rows.pkl>
"""

import json
import os

import numpy as np
import pandas as pd

MODEL_DIR = os.path.join("ml", "models")
RIDGE_PATH = os.path.join(MODEL_DIR, "dip_rank_weighted.json")
TREES_PATH = os.path.join(MODEL_DIR, "dip_rank_trees_eps.json")
TREES_META_PATH = os.path.join(MODEL_DIR, "dip_rank_trees_eps_meta.json")
POOL_MIN_OFF90 = 0.05

FEATS = ["score", "p_fib", "p_rsi", "p_macd", "p_swing", "p_sector", "off90", "day_ret", "ret5_back",
         "res_recent", "res_react", "res_coming", "rsi14", "rsi_chg3", "off252", "dist_ma50", "dist_ma200",
         "ret20", "vol20", "vol_ratio_60_250", "atr_pct", "volu_ratio", "volu_ratio5", "close_loc",
         "down_days10", "max_drop_day20", "days_since_90h", "rel_sector20", "sector_ret20"]
MARKET = ["mkt20", "mkt_vol20", "breadth200"]
SURPRISE = ["sur_last", "sur_beat", "eps_yoy", "days_res"]   # tree version only
TREES_FEATS = FEATS + SURPRISE
SURPRISE_MAX_AGE_DAYS = 100
RESULTS_LOOKBACK, RESULTS_COMING, RESULTS_FALL = 20, 5, -0.04
TREES_PARAMS = dict(max_depth=3, n_estimators=300, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=50, reg_lambda=5, random_state=7)


# ----------------------------------------------------------------- inputs
def price_features(df):
    """Latest-row price inputs from one stock's daily OHLCV (needs ~1 year of bars)."""
    C, H, L, V = df["Close"], df["High"], df["Low"], df["Volume"].astype(float)
    ret = C.pct_change()
    delta = C.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()], axis=1).max(axis=1)
    h90 = H.tail(90).to_numpy()
    c = C.to_numpy(float)
    last = lambda s: float(s.iloc[-1])  # noqa: E731
    return {
        "off90": 1 - c[-1] / h90.max(),
        "day_ret": c[-1] / c[-2] - 1,
        "ret5_back": c[-1] / c[-6] - 1,
        "rsi14": last(rsi),
        "rsi_chg3": last(rsi - rsi.shift(3)),
        "off252": last(1 - C / H.rolling(252, min_periods=150).max()),
        "dist_ma50": last(C / C.rolling(50).mean() - 1),
        "dist_ma200": last(C / C.rolling(200, min_periods=150).mean() - 1),
        "ret20": last(C / C.shift(20) - 1),
        "vol20": last(ret.rolling(20).std()),
        "vol_ratio_60_250": last(ret.rolling(60).std() / ret.rolling(250, min_periods=150).std()),
        "atr_pct": last(tr.rolling(14).mean() / C),
        "volu_ratio": last(V / V.rolling(20).mean()),
        "volu_ratio5": last(V.rolling(5).mean() / V.rolling(60).mean()),
        "close_loc": last((C - L) / (H - L).replace(0, np.nan)),
        "down_days10": last((ret < 0).rolling(10).sum()),
        "max_drop_day20": last(ret.rolling(20).min()),
        "days_since_90h": float(89 - np.argmax(h90)) if len(h90) == 90 else np.nan,
    }


def market_series(closes):
    """closes: DataFrame (date x stock). Returns (market index, mkt20, mkt_vol20, breadth200) series."""
    closes = closes.sort_index()
    ma200 = closes.rolling(200, min_periods=150).mean()
    breadth = (closes > ma200).sum(axis=1) / closes.notna().sum(axis=1)
    mret = closes.pct_change().mean(axis=1).fillna(0)
    mkt = (1 + mret).cumprod()
    return mkt, mkt / mkt.shift(20) - 1, mret.rolling(20).std(), breadth


def market_breadth(frames):
    """
    Share of stocks above their 200-day average on the latest date, computed exactly as the
    backtest's breadth200 (market_series over the same 1-year frames). Returns (breadth, n_stocks).
    """
    closes = pd.DataFrame({t: f["Close"] for t, f in frames.items()})
    if closes.empty:
        return None, 0
    b = market_series(closes)[3]
    v = b.get(closes.index.max())
    return (None if v is None or pd.isna(v) else float(v)), int(closes.shape[1])


def results_features(df, events, mkt_idx):
    """
    events: Series of results announcement timestamps (IST, naive). Same rules as the backtest:
    reaction = close before the results session -> close one session after, against the market;
    recent = reaction fully known and within the last 20 sessions; coming = results within 5 sessions.
    """
    out = {"res_recent": 0.0, "res_react": 0.0, "res_coming": 0.0}
    if events is None or len(events) == 0:
        return out
    if isinstance(events, pd.DataFrame):
        events = events["ts_ist"]
    idx = df.index
    i = len(idx) - 1
    d = idx[-1]
    ev = pd.Series(pd.to_datetime(events)).dropna().sort_values()
    after_close = (ev.dt.hour * 60 + ev.dt.minute) >= 15 * 60 + 30
    day = ev.dt.normalize() + pd.to_timedelta(after_close.astype(int), unit="D")
    js = np.unique(idx.searchsorted(day.to_numpy()))
    js = js[(js >= 1) & (js < len(idx) - 1)]
    past = [j for j in js if j + 1 <= i and i - j <= RESULTS_LOOKBACK]
    if past:
        j = max(past)
        C = df["Close"].to_numpy(float)
        m = mkt_idx.reindex(idx).ffill().to_numpy()
        out["res_recent"] = 1.0
        out["res_react"] = float((C[j + 1] / C[j - 1]) / (m[j + 1] / m[j - 1]) - 1)
    for a in ev.dt.normalize():
        if a > d and np.busday_count(d.date(), a.date()) <= RESULTS_COMING:
            out["res_coming"] = 1.0
            break
    return out


def surprise_features(events, d):
    """
    Last results' EPS surprise as of scan date d. events: DataFrame with ts_ist, surprise (%), eps.
    Known only if announced before d's close (at/after 15:30 IST counts from the next day); older
    than 100 days = no information.
    """
    out = {"sur_last": np.nan, "sur_beat": 0.0, "eps_yoy": np.nan, "days_res": np.nan}
    if not isinstance(events, pd.DataFrame) or events.empty:
        return out
    e = events.dropna(subset=["ts_ist"]).sort_values("ts_ist").reset_index(drop=True)
    e["known_from"] = e["ts_ist"].dt.normalize() + pd.to_timedelta(
        ((e["ts_ist"].dt.hour * 60 + e["ts_ist"].dt.minute) >= 15 * 60 + 30).astype(int), unit="D")
    prev4 = e["eps"].shift(4)
    e["eps_yoy"] = ((e["eps"] - prev4) / prev4.abs().clip(lower=0.5)).clip(-2, 2)
    k = np.searchsorted(e["known_from"].to_numpy(), np.datetime64(d), side="right") - 1
    if k < 0:
        return out
    row = e.iloc[k]
    days = (pd.Timestamp(d) - row["known_from"]).days
    if days > SURPRISE_MAX_AGE_DAYS:
        return out
    sur = row["surprise"]
    out.update({"sur_last": float(np.clip(sur, -100, 100)) if pd.notna(sur) else np.nan,
                "sur_beat": float(np.sign(sur)) if pd.notna(sur) else 0.0,
                "eps_yoy": row["eps_yoy"], "days_res": float(days)})
    return out


_RESULTS_CACHE = {}           # ticker -> (fetched_at, DataFrame); successes only
RESULTS_CACHE_SECONDS = 6 * 3600


def fetch_results_dates(tickers, workers=8):
    """
    {ticker: DataFrame(ts_ist, surprise, eps)} of quarterly results from Yahoo (about 3 years,
    including the next scheduled date). Missing/failed tickers are left out.

    Kept for RESULTS_CACHE_SECONDS (17 Dec 2026, speed): fetching all 250 takes about a minute
    (Yahoo limits it; more threads don't help), and the tracked lists and Score v2 both need
    it after the same scan. Failed tickers are not kept, so they are asked again next time.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    now = time.time()
    out = {t: _RESULTS_CACHE[t][1] for t in tickers
           if t in _RESULTS_CACHE and now - _RESULTS_CACHE[t][0] < RESULTS_CACHE_SECONDS}
    todo = [t for t in tickers if t not in out]
    for t, s in _fetch_results_dates(todo, workers).items():
        _RESULTS_CACHE[t] = (now, s)
        out[t] = s
    return out


def _fetch_results_dates(tickers, workers):
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor

    if not tickers:
        return {}

    def one(t):
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=16)
            if e is None or e.empty:
                return t, None
            return t, pd.DataFrame({"ts_ist": e.index.tz_convert("Asia/Kolkata").tz_localize(None),
                                    "surprise": e.get("Surprise(%)"), "eps": e.get("Reported EPS")}
                                   ).reset_index(drop=True)
        except Exception:
            return t, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return {t: s for t, s in ex.map(one, tickers) if s is not None}


def build_inputs(d, frames, results_dates):
    """
    d: snapshot DataFrame with ticker, sector, live (score) and p_fib..p_sector columns.
    frames: {ticker: daily OHLCV up to the scan date}. results_dates: {ticker: DataFrame(ts_ist,
    surprise, eps)} (a plain Series of timestamps also works; surprise inputs are then empty).
    Returns d with every input in FEATS + SURPRISE + MARKET added.
    """
    closes = pd.DataFrame({t: f["Close"] for t, f in frames.items()})
    mkt, mkt20, mvol, breadth = market_series(closes)
    rows = []
    for t in d["ticker"]:
        f = frames.get(t)
        if f is None or len(f) < 116:   # FIB_LOOKBACK_DAYS + MACD_SLOW, as the scan requires
            rows.append({})
            continue
        ev = results_dates.get(t)
        rows.append({**price_features(f), **results_features(f, ev, mkt), **surprise_features(ev, f.index[-1])})
    new = pd.DataFrame(rows)
    d = d.reset_index(drop=True).drop(columns=[c for c in new.columns if c in d.columns])
    d = pd.concat([d, new], axis=1)
    d["score"] = d["live"]
    d["sector_ret20"] = d.groupby("sector")["ret20"].transform("mean")
    d["rel_sector20"] = d["ret20"] - d["sector_ret20"]
    last = closes.index.max()
    d["mkt20"], d["mkt_vol20"], d["breadth200"] = mkt20.get(last), mvol.get(last), breadth.get(last)
    return d


def _ranked(pool, feats=TREES_FEATS):
    return pool[feats].rank(pct=True).fillna(0.5) - 0.5


# ----------------------------------------------------------------- predict
def predict(d):
    """Adds dip_weighted / dip_trees_eps predictions for pool stocks (NaN outside the pool)."""
    import xgboost as xgb
    d = d.copy()
    pool = d[d["off90"] >= POOL_MIN_OFF90]
    d["dip_weighted"] = np.nan
    d["dip_trees_eps"] = np.nan
    if pool.empty:
        return d
    X = _ranked(pool)
    rg = json.load(open(RIDGE_PATH))
    d.loc[pool.index, "dip_weighted"] = X[rg["features"]].to_numpy() @ np.array(rg["coef"]) + rg["intercept"]
    meta = json.load(open(TREES_META_PATH))
    Xt = X.copy()
    for c in MARKET:
        Xt[c] = pool[c].fillna(meta["market_fill"][c])
    m = xgb.XGBRegressor()
    m.load_model(TREES_PATH)
    d.loc[pool.index, "dip_trees_eps"] = m.predict(Xt[meta["features"]])
    return d


# ----------------------------------------------------------------- train
def train(rows_path):
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    r = pd.read_pickle(rows_path)
    pool = r[r["off90"] >= POOL_MIN_OFF90].copy()
    X = pool.groupby("date")[TREES_FEATS].rank(pct=True).fillna(0.5) - 0.5
    fill = {c: float(pool[c].median()) for c in MARKET}
    for c in MARKET:
        X[c] = pool[c].fillna(fill[c])
    y = (pool["ret8"] - pool.groupby("date")["ret8"].transform("mean")).clip(-0.25, 0.08)
    rg = Ridge(alpha=10).fit(X[FEATS], y)
    os.makedirs(MODEL_DIR, exist_ok=True)
    json.dump({"model": "ridge alpha=10 on per-date pool ranks (-0.5..0.5)", "features": FEATS,
               "coef": rg.coef_.tolist(), "intercept": float(rg.intercept_),
               "trained_on": f"{pool['date'].min().date()} .. {pool['date'].max().date()}", "rows": len(pool)},
              open(RIDGE_PATH, "w"), indent=1)
    m = XGBRegressor(n_jobs=8, **TREES_PARAMS).fit(X[TREES_FEATS + MARKET], y)
    m.save_model(TREES_PATH)
    json.dump({"model": "shallow XGBoost + earnings surprise, money target", "params": TREES_PARAMS,
               "features": TREES_FEATS + MARKET,
               "market_fill": fill, "trained_on": f"{pool['date'].min().date()} .. {pool['date'].max().date()}",
               "rows": len(pool)}, open(TREES_META_PATH, "w"), indent=1)
    print(f"trained on {len(pool):,} dip rows, {pool['date'].min().date()} .. {pool['date'].max().date()}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", metavar="ROWS_PKL", required=True)
    train(ap.parse_args().train)
