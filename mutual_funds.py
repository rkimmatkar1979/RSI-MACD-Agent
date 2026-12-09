"""
Mutual fund / liquid fund data and the "which fund leaves me with the most
money" calculator for the Mutual Funds tab. Kept free of Streamlit so it can
be tested on its own - app.py adds the caching.

Data sources (free, no key):
  - NAV history:   api.mfapi.in/mf/<AMFI scheme code>  (official AMFI NAVs)
  - Expense ratio: mf.captnemo.in/kuvera/<ISIN>        (mirror of Kuvera's data)
  - Exit load:     hand-maintained in config.MUTUAL_FUNDS (no free API has it)

Returns are worked out from the NAVs. NAVs are already net of the expense
ratio, so past returns already include its cost - the calculator does NOT
subtract the expense ratio a second time.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config

NAV_URL = "https://api.mfapi.in/mf/{code}"
DETAILS_URL = "https://mf.captnemo.in/kuvera/{isin}"
TIMEOUT = 30

# Return windows shown in the comparison table: (label, days, annualise?)
EQUITY_WINDOWS = [("1M", 30, False), ("6M", 182, False), ("1Y", 365, False),
                  ("3Y CAGR", 3 * 365, True), ("5Y CAGR", 5 * 365, True)]
LIQUID_WINDOWS = [("7D (yearly)", 7, "simple"), ("1M (yearly)", 30, "simple"),
                  ("3M (yearly)", 91, "simple"), ("1Y", 365, False)]


# --------------------------------------------------------------------------- data
def load_nav(code):
    """(meta dict, NAV Series indexed by date, oldest first). Raises on failure."""
    r = requests.get(NAV_URL.format(code=code), timeout=TIMEOUT)
    r.raise_for_status()
    js = r.json()
    df = pd.DataFrame(js["data"])
    nav = pd.Series(pd.to_numeric(df["nav"], errors="coerce").to_numpy(),
                    index=pd.to_datetime(df["date"], format="%d-%m-%Y")).dropna()
    nav = nav[nav > 0].sort_index()
    return js.get("meta", {}), nav


def load_details(isin):
    """{expense_ratio (float % or None), expense_ratio_date, start_date} - empty dict on failure."""
    if not isin:
        return {}
    try:
        r = requests.get(DETAILS_URL.format(isin=isin), timeout=TIMEOUT)
        r.raise_for_status()
        x = r.json()[0]
        er = x.get("expense_ratio")
        return {"expense_ratio": float(er) if er not in (None, "") else None,
                "expense_ratio_date": x.get("expense_ratio_date"),
                "start_date": x.get("start_date")}
    except Exception as e:
        print(f"[mutual_funds] details unavailable for {isin}: {e}")
        return {}


def _nav_on_or_before(nav, when):
    s = nav[nav.index <= when]
    return None if s.empty else float(s.iloc[-1])


def period_return(nav, days, annualise=False):
    """
    Return over the last `days` calendar days, in %. annualise=True gives
    the yearly compound rate (CAGR); "simple" scales a short period up to a
    year the way liquid-fund returns are usually quoted. None if the fund
    is younger than the window.
    """
    if nav.empty:
        return None
    end_date = nav.index[-1]
    start_date = end_date - pd.Timedelta(days=days)
    if nav.index[0] > start_date + pd.Timedelta(days=5):
        return None
    start = _nav_on_or_before(nav, start_date)
    end = float(nav.iloc[-1])
    if not start:
        return None
    growth = end / start
    if annualise == "simple":
        return (growth - 1) * 365 / days * 100
    if annualise:
        return (growth ** (365 / days) - 1) * 100
    return (growth - 1) * 100


def exit_load_pct(tiers, holding_days):
    """Exit load % for a holding period, from config tiers [(max_days, pct), ...] (first match wins)."""
    for max_days, pct in tiers:
        if holding_days <= max_days:
            return pct
    return 0.0


def exit_load_text(fund):
    """Plain description of a fund's exit load / lock-in."""
    if fund.get("lock_in_years"):
        return f"No exit load · {fund['lock_in_years']}-year lock-in"
    tiers = fund.get("exit_load") or []
    if not tiers:
        return "Nil"
    if tiers == config.LIQUID_FUND_EXIT_LOAD:
        return "Tiny, first 6 days only (0.007% → 0.0045%)"
    parts, prev = [], 0
    for max_days, pct in tiers:
        span = f"{max_days} days" if max_days < 365 or max_days % 365 else f"{max_days // 365} year" + ("s" if max_days >= 730 else "")
        parts.append(f"{pct:g}% if sold within {span}" if prev == 0 else f"{pct:g}% within {span}")
        prev = max_days
    return "; ".join(parts) + "; nil after"


def load_category(category):
    """
    DataFrame, one row per fund in the category: name, code, NAV date and
    value, the window returns, expense ratio, exit load text, plus the raw
    NAV series (column "_nav") for the calculator.
    """
    funds = config.MUTUAL_FUNDS[category]
    windows = LIQUID_WINDOWS if category == config.LIQUID_CATEGORY else EQUITY_WINDOWS

    def one(f):
        row = {"Fund": f["name"], "_code": f["code"], "_fund": f}
        try:
            meta, nav = load_nav(f["code"])
        except Exception as e:
            print(f"[mutual_funds] NAV unavailable for {f['name']}: {e}")
            return {**row, "_nav": pd.Series(dtype=float), "NAV date": None}
        row.update({"_nav": nav, "NAV date": nav.index[-1].strftime("%d %b %Y") if len(nav) else None,
                    "NAV": float(nav.iloc[-1]) if len(nav) else None})
        for label, days, ann in windows:
            row[label] = period_return(nav, days, ann)
        det = load_details(meta.get("isin_growth"))
        row["Expense ratio %"] = det.get("expense_ratio")
        row["_er_date"] = det.get("expense_ratio_date")
        row["Exit load"] = exit_load_text(f)
        return row

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, funds))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- calculator
def _basis_return(row, holding_days, is_liquid):
    """
    Which past yearly return to project with, and its label. Long holds use
    the longest track record (5Y, else 3Y); liquid funds use their last
    year. Returns (pct or None, label).
    """
    if is_liquid:
        for label in ("1Y", "3M (yearly)"):
            if row.get(label) is not None:
                return row[label], label
        return None, "—"
    order = ["5Y CAGR", "3Y CAGR", "1Y"] if holding_days >= 3 * 365 else ["3Y CAGR", "5Y CAGR", "1Y"]
    for label in order:
        v = row.get(label)
        if v is not None and v == v:
            return v, label
    return None, "—"


def calculate(category_df, category, amount, holding_days, sip=False, months=None):
    """
    Projected result of investing in each fund of a category, ranked best first.

    Lump sum: `amount` invested once, sold after `holding_days`.
    SIP: `amount` every month for `months` months, everything sold at the
    end (each instalment's own holding period decides its exit load).

    Projection = the fund's past yearly return (see _basis_return) applied
    forward - an estimate, not a promise. Exit load is charged on the
    value of units sold inside their load period. ELSS can't be sold
    within its lock-in, so it's marked "Locked" for shorter periods.
    """
    is_liquid = category == config.LIQUID_CATEGORY
    out = []
    for _, row in category_df.iterrows():
        fund = row["_fund"]
        rate, basis = _basis_return(row, holding_days, is_liquid)
        base = {"Fund": row["Fund"], "Based on": basis, "Expense ratio %": row.get("Expense ratio %"),
                "Exit load": row.get("Exit load")}
        lock_days = (fund.get("lock_in_years") or 0) * 365
        if rate is None:
            out.append({**base, "Status": "Not enough history"})
            continue
        if lock_days and holding_days < lock_days:
            out.append({**base, "Status": f"Locked for {fund['lock_in_years']} years"})
            continue
        yearly = rate / 100
        tiers = fund.get("exit_load") or []
        if not sip:
            invested = amount
            value = amount * (1 + yearly) ** (holding_days / 365)
            load = value * exit_load_pct(tiers, holding_days) / 100
        else:
            invested = value = load = 0.0
            for i in range(months):
                held = holding_days - round(i * 365 / 12)
                v = amount * (1 + yearly) ** (max(held, 0) / 365)
                if lock_days and held < lock_days:
                    v_locked = True
                else:
                    v_locked = False
                invested += amount
                value += v
                load += 0 if v_locked else v * exit_load_pct(tiers, held) / 100
            if lock_days and holding_days - round((months - 1) * 365 / 12) < lock_days:
                out.append({**base, "Status": f"Some instalments still locked ({fund['lock_in_years']}-yr lock-in)"})
                continue
        net = value - load
        out.append({**base, "Status": "OK", "Invested ₹": invested, "Value before exit load ₹": value,
                    "Exit load ₹": load, "You get ₹": net, "Gain ₹": net - invested,
                    "Gain %": (net / invested - 1) * 100 if invested else None,
                    "Yearly return used %": rate})
    res = pd.DataFrame(out)
    if "You get ₹" in res:
        res = res.sort_values("You get ₹", ascending=False, na_position="last").reset_index(drop=True)
    return res
