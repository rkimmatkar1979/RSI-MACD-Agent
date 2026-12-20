"""₹10 lakh portfolio simulator (Phase 5).

Every test date (one a week) a policy names its picks and a size multiplier for each. Each pick is bought at the
next session's open with (1% of the portfolio's value) x multiplier, if the cash is there (else whatever is left).
It is sold the day its High reaches +8.5% (at +8.5%), else at the close of session 63; 0.45% charges. Cash that
isn't in a trade earns what SBI Liquid Fund (direct, growth) earned that day. Open trades are valued at each close.

Reported: XIRR (one deposit at the start, so XIRR = yearly growth rate), worst 12 months, worst fall from a
peak, most money tied up in trades, and the same for buy-and-hold Nifty 50 (UTI Nifty 50 index fund, direct)
and 100% in the liquid fund over the same dates.
"""
import json
import pickle

import numpy as np
import pandas as pd

from research.paths import data

CAPITAL = 1_000_000
BASE_FRAC = 0.01
MAX_DAYS = 63


def nav(name):
    j = json.load(open(data(name)))
    s = pd.Series({pd.to_datetime(x["date"], format="%d-%m-%Y"): float(x["nav"]) for x in j["data"]}).sort_index()
    return s


def load_prices():
    return pickle.load(open(data("prices_all_v2.pkl"), "rb"))


def trade_paths(trades, prices, cal, ret="ret85", days="days85", hit="hit85"):
    """Adds entry/exit calendar positions and the close/entry path for each trade."""
    def at(day):                      # position of `day` (or the next calendar day) in cal
        return min(int(cal.searchsorted(day)), len(cal) - 1)
    out = []
    for r in trades.itertuples(index=False):
        df = prices[r.ticker]
        i = df.index.get_loc(r.date)
        entry_day = df.index[i + 1]
        n_held = int(getattr(r, days)) if getattr(r, hit) else MAX_DAYS
        exit_day = df.index[i + n_held]
        e = df["Open"].iloc[i + 1]
        a, b = at(entry_day), at(exit_day)
        c = df["Close"].iloc[i + 1:i + n_held + 1] / e
        path = c.reindex(cal[a:b + 1].union(c.index)).ffill().reindex(cal[a:b + 1]).bfill()
        out.append((a, b, float(getattr(r, ret)), path.to_numpy(), float(r.mult)))
    return out


def simulate(trades, prices, label, ret="ret85", days="days85", hit="hit85", base_frac=BASE_FRAC, start=None):
    """trades: DataFrame(date, ticker, mult, ret/days/hit columns). Returns (daily equity Series, stats dict)."""
    cal = prices["RELIANCE.NS"].index
    first = trades["date"].min() if start is None else pd.Timestamp(start)
    cal = cal[cal >= first]
    liq = nav("liquid_119800.json").reindex(cal).ffill().bfill()
    lr = (liq / liq.shift(1)).fillna(1).to_numpy()
    T = trade_paths(trades, prices, cal, ret, days, hit)
    by_entry = {}
    for k, t in enumerate(T):
        by_entry.setdefault(t[0], []).append(k)
    cash, open_ = CAPITAL, {}
    eq, inv = np.zeros(len(cal)), np.zeros(len(cal))
    last_val = CAPITAL
    skipped = shrunk = 0
    for di in range(len(cal)):
        cash *= lr[di]
        # sells today (target or session 63): at the trade's net result
        for k in [k for k, (amt, t) in open_.items() if t[1] == di]:
            amt, t = open_.pop(k)
            cash += amt * (1 + t[2])
        # buys at today's open, sized on yesterday's value
        for k in by_entry.get(di, []):
            t = T[k]
            want = last_val * base_frac * t[4]
            amt = min(want, cash)
            if amt < want * 0.5:
                skipped += 1
                continue
            if amt < want:
                shrunk += 1
            cash -= amt
            open_[k] = (amt, t)
        # a trade that reaches the target on the day it was bought is sold the same day
        for k in [k for k, (amt, t) in open_.items() if t[1] <= di]:
            amt, t = open_.pop(k)
            cash += amt * (1 + t[2])
        held = sum(amt * t[3][min(di - t[0], len(t[3]) - 1)] for amt, t in open_.values())
        eq[di] = cash + held
        inv[di] = held
        last_val = eq[di]
    end = max(t[1] for t in T)
    eqs = pd.Series(eq[:end + 1], index=cal[:end + 1])
    invs = pd.Series(inv[:end + 1], index=cal[:end + 1])
    return eqs, {**stats(eqs, label), "most tied up ₹": invs.max(), "most tied up %": (invs / eqs).max() * 100,
                 "average in trades %": (invs / eqs).mean() * 100, "trades": len(T) - skipped,
                 "skipped (no cash)": skipped, "smaller (low cash)": shrunk}


def stats(eq, label):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    xirr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    r12 = eq / eq.shift(248) - 1
    dd = eq / eq.cummax() - 1
    return {"policy": label, "start": eq.index[0].date(), "end": eq.index[-1].date(), "final ₹": eq.iloc[-1],
            "XIRR %": xirr * 100, "worst 12 months %": r12.min() * 100,
            "worst 12 months ended": r12.idxmin().date() if r12.notna().any() else None,
            "worst fall from peak %": dd.min() * 100}


def benchmarks(start, end):
    out = []
    for label, f in [("Nifty 50 buy-and-hold (index fund)", "nifty_index_120716.json"),
                     ("100% liquid fund", "liquid_119800.json")]:
        s = nav(f)
        s = s[(s.index >= start) & (s.index <= end)]
        eq = CAPITAL * s / s.iloc[0]
        out.append({**stats(eq, label), "most tied up ₹": np.nan, "most tied up %": np.nan,
                    "average in trades %": np.nan})
    return out
