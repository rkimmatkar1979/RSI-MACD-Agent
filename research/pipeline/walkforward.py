"""Year-by-year training of the trees + surprise ranking (same method as research/legacy/mkt_filter.py).

Each January, a model is trained only on dips whose test date is at least `gap_days` before the year starts,
then predicts that year. Pool = stocks at least 5% below their 90-day high. Target = the trade's result minus
that date's pool average, clipped to [-25%, +target].
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ml.dip_rank import MARKET, TREES_FEATS, TREES_PARAMS

POOL_OFF90 = 0.05


def features(pool, feats=TREES_FEATS):
    X = pool.groupby("date")[feats].rank(pct=True).fillna(0.5) - 0.5
    for c in MARKET:
        X[c] = pool[c].fillna(pool[c].median())
    return X


def trees_wf(rows, ret="ret8", clip_hi=0.08, gap_days=100, first_year=2018, last_year=2026, feats=TREES_FEATS,
             train_mask=None, col="t"):
    """Returns the 2018+ dip pool with a prediction column `col`. train_mask (bool Series on rows' index) limits
    which rows may be learned from (e.g. only the 250); predictions are made for every pool row."""
    pool = rows[rows["off90"] >= POOL_OFF90].copy()
    y = (pool[ret] - pool.groupby("date")[ret].transform("mean")).clip(-0.25, clip_hi)
    X = features(pool, feats)
    cols = feats + MARKET
    pool[col] = np.nan
    can_learn = pd.Series(True, index=pool.index) if train_mask is None else train_mask.reindex(pool.index).fillna(False)
    for yr in range(first_year, last_year + 1):
        st = pd.Timestamp(f"{yr}-01-01")
        tr = ((pool["date"] < st - pd.Timedelta(days=gap_days)) & can_learn).to_numpy()
        te = ((pool["date"] >= st) & (pool["date"] < pd.Timestamp(f"{yr + 1}-01-01"))).to_numpy()
        if te.sum() == 0:
            continue
        m = XGBRegressor(n_jobs=8, **TREES_PARAMS)
        pool.loc[te, col] = m.fit(X.loc[tr, cols], y[tr]).predict(X.loc[te, cols])
    return pool[pool["date"] >= f"{first_year}-01-01"]


def trees_holdout(train_rows, test_rows, ret="ret85", clip_hi=0.085, gap_days=110, first_year=2018, last_year=2026,
                  feats=TREES_FEATS, col="t"):
    """Learn year by year from train_rows' dip pool only; predict test_rows' dip pool (inputs ranked within each
    universe's own pool on each date). Returns test_rows' 2018+ dip pool with `col`."""
    tp = train_rows[train_rows["off90"] >= POOL_OFF90].copy()
    sp = test_rows[test_rows["off90"] >= POOL_OFF90].copy()
    y = (tp[ret] - tp.groupby("date")[ret].transform("mean")).clip(-0.25, clip_hi)
    Xt, Xs = features(tp, feats), features(sp, feats)
    cols = feats + MARKET
    sp[col] = np.nan
    for yr in range(first_year, last_year + 1):
        st = pd.Timestamp(f"{yr}-01-01")
        tr = (tp["date"] < st - pd.Timedelta(days=gap_days)).to_numpy()
        te = ((sp["date"] >= st) & (sp["date"] < pd.Timestamp(f"{yr + 1}-01-01"))).to_numpy()
        if te.sum() == 0:
            continue
        m = XGBRegressor(n_jobs=8, **TREES_PARAMS).fit(Xt.loc[tr, cols], y[tr])
        sp.loc[te, col] = m.predict(Xs.loc[te, cols])
    return sp[sp["date"] >= f"{first_year}-01-01"]
