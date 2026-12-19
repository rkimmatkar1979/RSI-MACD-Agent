"""Phase 6b: predict the outcome in parts and rank by expected ₹ (research/prereg/phase6_week_quality_and_parts.yaml).

    python -m research.phase6_parts
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from ml.dip_rank import MARKET, TREES_FEATS, TREES_PARAMS
from research import harness as h
from research.paths import data
from research.pipeline.walkforward import POOL_OFF90, features

GAP, TARGET, COST, MAXD = 110, 0.085, 0.0045, 63
GAIN = TARGET - COST


def main():
    rows = h.load_rows("rows_R_new.pkl")
    trees = pd.read_pickle(data("trees_D.pkl"))
    pool = rows[rows["off90"] >= POOL_OFF90].copy()
    X = features(pool)
    cols = TREES_FEATS + MARKET
    hit = pool["hit85"].astype(int)
    deep = (pool["ret85"] < h.DEEP).astype(int)
    for c in ["p_hit", "p_deep", "days_pred", "p_hit_raw", "p_deep_raw"]:
        pool[c] = np.nan
    params = {k: v for k, v in TREES_PARAMS.items()}
    for yr in range(2018, 2027):
        st = pd.Timestamp(f"{yr}-01-01")
        tr = (pool["date"] < st - pd.Timedelta(days=GAP)).to_numpy()
        te = ((pool["date"] >= st) & (pool["date"] < pd.Timestamp(f"{yr + 1}-01-01"))).to_numpy()
        if not te.any():
            continue
        Xtr, Xte = X.loc[tr, cols], X.loc[te, cols]
        ph = XGBClassifier(n_jobs=8, **params).fit(Xtr, hit[tr]).predict_proba(Xte)[:, 1]
        pdp = XGBClassifier(n_jobs=8, **params).fit(Xtr, deep[tr]).predict_proba(Xte)[:, 1]
        # days to target: survival AFT, censored at 63 for trades that never hit
        d = pool.loc[tr, "days85"].to_numpy()
        lo = np.where(hit[tr] == 1, d, MAXD).astype(float)
        hi = np.where(hit[tr] == 1, d, np.inf).astype(float)
        dm = xgb.DMatrix(Xtr.to_numpy())
        dm.set_float_info("label_lower_bound", lo)
        dm.set_float_info("label_upper_bound", hi)
        bst = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal",
                         "aft_loss_distribution_scale": 1.0, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8,
                         "colsample_bytree": 0.8, "min_child_weight": 50, "lambda": 5, "seed": 7, "nthread": 8},
                        dm, num_boost_round=300)
        pool.loc[te, "days_pred"] = bst.predict(xgb.DMatrix(Xte.to_numpy()))
        pool.loc[te, "p_hit_raw"], pool.loc[te, "p_deep_raw"] = ph, pdp
        # calibration from earlier years' out-of-sample predictions
        past = (pool["date"] < st) & pool["p_hit_raw"].notna()
        if past.sum() > 1000:
            ph = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                pool.loc[past, "p_hit_raw"], hit[past]).predict(ph)
            pdp = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                pool.loc[past, "p_deep_raw"], deep[past]).predict(pdp)
        pool.loc[te, "p_hit"], pool.loc[te, "p_deep"] = ph, pdp
        # average results of the two kinds of misses, from the training years
        miss = tr & (hit == 0).to_numpy()
        m_deep = pool.loc[miss & (deep == 1).to_numpy(), "ret85"].mean()
        m_other = pool.loc[miss & (deep == 0).to_numpy(), "ret85"].mean()
        p_h = np.clip(ph, 0, 1)
        p_d = np.minimum(np.clip(pdp, 0, 1), 1 - p_h)
        pool.loc[te, "exp_rs"] = p_h * GAIN + p_d * m_deep + (1 - p_h - p_d) * m_other
        print(yr, "train", int(tr.sum()), "test", int(te.sum()), f"miss averages: deep {m_deep:.3f}, other {m_other:.3f}",
              flush=True)
    P = pool[pool["date"] >= h.START].merge(trees[["date", "ticker", "t"]], on=["date", "ticker"], how="left")
    P.to_pickle(data("phase6_parts_pool.pkl"))
    tr_picks = h.top_n(P, "t")
    ex_picks = h.top_n(P, "exp_rs")
    a = h.evaluate(tr_picks, "Trees + surprise", rows=P, rank_col="t", out=h.OUT_85)
    b = h.evaluate(ex_picks, "Expected ₹ (parts)", base=tr_picks, rows=P, rank_col="exp_rs", out=h.OUT_85)
    print(h.table([a, b]).replace("vs live", "vs trees"))
    # calibration by tenths (2019+, where calibration exists)
    c = P[P["date"] >= "2019-01-01"]
    for col, y in [("p_hit", "hit85"), ("p_deep", None)]:
        yy = c["hit85"].astype(float) if y else (c["ret85"] < h.DEEP).astype(float)
        q = pd.qcut(c[col].rank(method="first"), 10, labels=False)
        tab = pd.DataFrame({"predicted": c[col].groupby(q).mean(), "actual": yy.groupby(q).mean()}).round(3)
        print(f"\ncalibration {col} by tenths (2019+):\n{tab.T.to_string()}")
    hh = c[c["hit85"] == 1]
    conc = hh.groupby("date")[["days_pred", "days85"]].apply(
        lambda g: g["days_pred"].rank().corr(g["days85"].rank()) if len(g) > 5 else np.nan).mean()
    print(f"\ndays model: rank link between predicted and actual days, trades that hit: {conc:.3f}")


if __name__ == "__main__":
    main()
