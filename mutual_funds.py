"""
Mutual fund / liquid fund data and the "which fund leaves me with the most
money" calculator for the Mutual Funds tab. Kept free of Streamlit so it can
be tested on its own - app.py adds the caching.

Data sources (free, no key):
  - Fund list:     amfiindia.com NAVAll.txt - every scheme, grouped by SEBI
                   category; we keep the direct-plan growth options
  - NAV history:   api.mfapi.in/mf/<AMFI scheme code>  (official AMFI NAVs)
  - Expense ratio and fund size: mf.captnemo.in/kuvera/<ISIN> (Kuvera's data)
  - Exit load:     hand-checked for the funds in config.MUTUAL_FUNDS; other
                   funds get their category's typical load (config.MF_TYPICAL_EXIT_LOAD)
                   and are marked as such - no free API has exit loads

Returns are worked out from the NAVs. NAVs are already net of the expense
ratio, so past returns already include its cost - the calculator does NOT
subtract the expense ratio a second time.
"""

import io
import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config

UNIVERSE_URL = "https://www.amfiindia.com/spages/NAVAll.txt"
NAV_URL = "https://api.mfapi.in/mf/{code}"
DETAILS_URL = "https://mf.captnemo.in/kuvera/{isin}"
TIMEOUT = 30
WORKERS = 16

# Our category -> AMFI category names (the part after "Equity Scheme - " etc.;
# AMFI spells some two ways). Shown in this order.
CATEGORY_RULES = {
    "Large Cap": {"large cap fund"},
    "Large & Mid Cap": {"large & mid cap fund"},
    "Flexi Cap": {"flexi cap fund"},
    "Multi Cap": {"multi cap fund"},
    "Mid Cap": {"mid cap fund"},
    "Small Cap": {"small cap fund"},
    "Focused": {"focused fund"},
    "Value / Contra": {"value fund", "contra fund"},
    "ELSS (Tax Saver)": {"elss", "elss- tax saver fund"},
    "Index (Nifty 50)": {"index funds", "equity funds"},
    "Aggressive Hybrid": {"aggressive hybrid fund"},
    "Balanced Advantage": {"dynamic asset allocation or balanced advantage",
                           "balanced advantage fund/ dynamic asset allocation"},
    "Liquid": {"liquid fund"},
}
_NIFTY50 = re.compile(r"nifty\s*50(?!\d)", re.I)
_NOT_PLAIN_NIFTY50 = re.compile(r"equal|value|next|momentum|quality|alpha|low vol|shariah|arbitrage|\d{3}", re.I)
LOCK_IN_YEARS = {"ELSS (Tax Saver)": 3}

# Small in-process cache shared by both tabs (and safe across threads).
_memo, _memo_locks = {}, defaultdict(threading.Lock)


def _cached(key, ttl, fn):
    with _memo_locks[key]:
        hit = _memo.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        value = fn()
        _memo[key] = (time.time(), value)
        return value


def categories():
    """Category names in display order (Liquid last)."""
    return list(CATEGORY_RULES)


_ACRONYMS = {"SBI", "HDFC", "ICICI", "UTI", "DSP", "LIC", "HSBC", "ITI", "PGIM", "IDBI", "BNP", "MF", "JM",
             "WOC", "NJ", "IDFC", "AMC", "ELSS", "ESG", "PSU", "CASE", "NSE", "BSE"}
_SPECIAL_WORDS = {"TRUSTMF": "TrustMF", "WHITEOAK": "WhiteOak"}


def _tidy_name(name):
    """AMFI writes some names in capitals ("BANDHAN LARGE CAP FUND") - title-case those, keeping acronyms."""
    name = name.strip(" -")
    if not name.isupper():
        return name
    return " ".join(_SPECIAL_WORDS.get(w, w if w in _ACRONYMS else w.capitalize()) for w in name.split())


# The two free data sites slow down or time out when hit with too many
# requests at once - cap it for the whole app.
_http_slots = threading.BoundedSemaphore(12)


def _get(url, **kw):
    with _http_slots:
        r = requests.get(url, timeout=kw.pop("timeout", TIMEOUT), **kw)
    r.raise_for_status()
    return r


_warm_started = threading.Event()


def warm_up():
    """Start loading every category in the background (once per app process), so the tabs open instantly later."""
    if _warm_started.is_set():
        return
    _warm_started.set()

    def run():
        for cat in categories():
            try:
                load_category(cat)
            except Exception as e:
                print(f"[mutual_funds] background load of {cat} failed: {e}")
    threading.Thread(target=run, name="mf-warm-up", daemon=True).start()


def is_loaded(category):
    """True if opening this category won't wait: it's in memory or saved in the database (any age)."""
    key = ("category", category)
    if key in _memo:
        return True
    with _memo_locks[key]:
        if key not in _memo:
            saved = _db_load(category)
            if saved is None:
                return False
            _memo[key] = (saved[1], saved[0])
    return True


# --------------------------------------------------- saved copies in the database
# Each category's table (without the raw price history) is saved in the
# database after every download, so the tabs open instantly - even right
# after the app restarts. A copy older than MF_NAV_CACHE_TTL is still shown
# straight away while a fresh one downloads in the background, one category
# at a time ("stale while refreshing").
_DROP_BEFORE_SAVE = ["_nav", "_fund"]
_refresh_queue, _refresh_lock = [], threading.Lock()
_refresh_worker = None


def _db_save(category, df):
    try:
        import db_handler
        data = df.drop(columns=[c for c in _DROP_BEFORE_SAVE if c in df]).to_json(orient="records")
        db_handler.save_mf_category(category, data, time.time())
    except Exception as e:
        print(f"[mutual_funds] couldn't save {category} to the database: {e}")


def _db_load(category):
    """(DataFrame, fetched_at epoch) from the database, or None."""
    try:
        import db_handler
        saved = db_handler.get_mf_category(category)
        if not saved:
            return None
        data, fetched_at = saved
        df = pd.read_json(io.StringIO(data), orient="records", convert_dates=False)
        if df.empty:
            return None
    except Exception as e:
        print(f"[mutual_funds] couldn't read saved {category}: {e}")
        return None
    # Re-attach each fund's details (exit load, lock-in) from today's list,
    # so a hand-checked exit load added later shows up on old copies too.
    by_code = {f["code"]: f for f in load_universe().get(category, [])}
    df["_fund"] = [by_code.get(int(c)) or _with_exit_load({"code": int(c), "isin": None, "name": n}, category)
                   for c, n in zip(df["_code"], df["Fund"])]
    df["Exit load"] = [exit_load_text(f) for f in df["_fund"]]
    df["_nav"] = [pd.Series(dtype=float)] * len(df)
    return df, float(fetched_at)


def _fresh_download(category):
    df = _load_category(category)
    ok = not df.empty and df["NAV date"].notna().mean() >= 0.8  # don't save a half-failed download
    if ok:
        _db_save(category, df)
    return df, ok


def _queue_refresh(category):
    """Download a fresh copy in the background (one category at a time)."""
    global _refresh_worker
    with _refresh_lock:
        if category not in _refresh_queue:
            _refresh_queue.append(category)
        if _refresh_worker is not None and _refresh_worker.is_alive():
            return

        def run():
            while True:
                with _refresh_lock:
                    if not _refresh_queue:
                        return
                    cat = _refresh_queue[0]
                try:
                    df, ok = _fresh_download(cat)
                    if ok:
                        _memo[("category", cat)] = (time.time(), df)
                except Exception as e:
                    print(f"[mutual_funds] background refresh of {cat} failed: {e}")
                with _refresh_lock:
                    _refresh_queue.remove(cat)
        _refresh_worker = threading.Thread(target=run, name="mf-refresh", daemon=True)
        _refresh_worker.start()


def refresh_all():
    """Download every category now and save it (for `python daily_job.py funds`). Returns {category: ok}."""
    out = {}
    for cat in categories():
        df, ok = _fresh_download(cat)
        if ok:
            _memo[("category", cat)] = (time.time(), df)
        out[cat] = (ok, len(df))
    return out


def _with_exit_load(fund, category):
    """Adds exit_load / exit_load_known / lock_in_years from the hand-checked list, else the category's typical load."""
    checked = {f["code"]: f for f in config.MUTUAL_FUNDS.get(category, [])}
    if fund["code"] in checked:
        f = checked[fund["code"]]
        return {**fund, "exit_load": f["exit_load"], "exit_load_known": True, "free_pct": f.get("free_pct"),
                "lock_in_years": f.get("lock_in_years") or LOCK_IN_YEARS.get(category)}
    typical = config.MF_TYPICAL_EXIT_LOAD.get(category, config.MF_TYPICAL_EXIT_LOAD["_default"])
    return {**fund, "exit_load": [] if category in LOCK_IN_YEARS else typical,
            "exit_load_known": category == config.LIQUID_CATEGORY or category in LOCK_IN_YEARS,
            "lock_in_years": LOCK_IN_YEARS.get(category)}


def _parse_universe(text):
    out = defaultdict(dict)
    amfi_cat = None
    newest = None
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("Open Ended", "Close Ended", "Interval")):
            # Open-ended schemes only (closed-ended ones can't be bought or sold freely).
            # Open-ended schemes only (closed-ended ones can't be bought or sold freely).
            amfi_cat = None
            if line.startswith("Open Ended") and "(" in line:
                amfi_cat = line[line.find("(") + 1:line.rfind(")")]
            continue
        p = line.split(";")
        if len(p) < 8 or not p[0].isdigit() or amfi_cat is None:
            continue
        plan, option = p[4].lower(), p[5].lower()
        if "direct" not in plan or "growth" not in option:
            continue
        try:
            nav_date = pd.to_datetime(p[7], format="%d-%b-%Y")
        except ValueError:
            continue
        rows.append((amfi_cat, int(p[0]), p[1], _tidy_name(p[3]), nav_date))
        newest = nav_date if newest is None or nav_date > newest else newest
    for amfi_cat, code, isin, name, nav_date in rows:
        if newest is not None and (newest - nav_date).days > 10:
            continue  # wound up / merged schemes stop getting NAVs
        left, _, right = amfi_cat.partition(" - ")
        right = right.strip().lower()
        for cat, names in CATEGORY_RULES.items():
            if right not in names:
                continue
            if cat == "Index (Nifty 50)":
                if "index" not in amfi_cat.lower() or not _NIFTY50.search(name) or _NOT_PLAIN_NIFTY50.search(name):
                    continue
            out[cat][code] = {"code": code, "isin": isin if isin.startswith("INF") else None, "name": name}
    return {cat: [_with_exit_load(f, cat) for f in funds.values()] for cat, funds in out.items()}


_UNIVERSE_KEY = "__amfi_fund_list__"  # row in mf_category_data holding the saved fund list


def load_universe():
    """
    {category: [fund dicts]} for every direct-plan growth fund in our
    categories, from AMFI's daily scheme list. Falls back to the hand-checked
    config.MUTUAL_FUNDS list if AMFI can't be reached.
    """
    def with_loads(raw):
        return {cat: [_with_exit_load({"code": f["code"], "isin": f.get("isin"), "name": f["name"]}, cat)
                      for f in funds] for cat, funds in raw.items()}

    def fetch():
        # A copy saved in the database within the last day saves a 1-2 s download.
        saved = None
        try:
            import db_handler
            saved = db_handler.get_mf_category(_UNIVERSE_KEY)
            if saved and time.time() - float(saved[1]) < config.MF_UNIVERSE_CACHE_TTL:
                return with_loads(json.loads(saved[0]))
        except Exception as e:
            print(f"[mutual_funds] couldn't read the saved fund list: {e}")
        try:
            r = _get(UNIVERSE_URL, timeout=60)
            uni = _parse_universe(r.text)
            if sum(len(v) for v in uni.values()) >= 100:
                try:
                    import db_handler
                    raw = {cat: [{k: f[k] for k in ("code", "isin", "name")} for f in funds] for cat, funds in uni.items()}
                    db_handler.save_mf_category(_UNIVERSE_KEY, json.dumps(raw), time.time())
                except Exception as e:
                    print(f"[mutual_funds] couldn't save the fund list: {e}")
                return uni
            print("[mutual_funds] AMFI list looked incomplete")
        except Exception as e:
            print(f"[mutual_funds] AMFI fund list unavailable ({e})")
        if saved:  # an old saved list beats the short built-in one
            return with_loads(json.loads(saved[0]))
        print("[mutual_funds] using the built-in fund list")
        return with_loads(config.MUTUAL_FUNDS)
    return _cached("universe", config.MF_UNIVERSE_CACHE_TTL, fetch)

# Return windows shown in the comparison table: (label, days, annualise?)
EQUITY_WINDOWS = [("1M", 30, False), ("6M", 182, False), ("1Y", 365, False),
                  ("3Y CAGR", 3 * 365, True), ("5Y CAGR", 5 * 365, True)]
LIQUID_WINDOWS = [("7D (yearly)", 7, "simple"), ("1M (yearly)", 30, "simple"),
                  ("3M (yearly)", 91, "simple"), ("1Y", 365, False)]


# --------------------------------------------------------------------------- data
NAV_HISTORY_DAYS = 5 * 365 + 20  # enough for the 5-year return; much smaller download than the full history


def load_nav(code):
    """(meta dict, NAV Series indexed by date, oldest first) for the last ~5 years. Raises on failure."""
    start = (pd.Timestamp.today() - pd.Timedelta(days=NAV_HISTORY_DAYS)).strftime("%Y-%m-%d")
    r = _get(NAV_URL.format(code=code), params={"startDate": start})
    js = r.json()
    df = pd.DataFrame(js["data"])
    nav = pd.Series(pd.to_numeric(df["nav"], errors="coerce").to_numpy(),
                    index=pd.to_datetime(df["date"], format="%d-%m-%Y")).dropna()
    nav = nav[nav > 0].sort_index()
    return js.get("meta", {}), nav


def load_details(isin):
    """{expense_ratio, expense_ratio_date, start_date, aum_cr} - empty dict on failure. Cached a day."""
    if not isin:
        return {}
    det = _cached(("details", isin), config.MF_DETAILS_CACHE_TTL, lambda: _load_details(isin))
    if not det:
        _memo.pop(("details", isin), None)  # don't keep a failed lookup for a whole day
    return det


def _load_details(isin):
    try:
        x = _get(DETAILS_URL.format(isin=isin)).json()[0]
        er = x.get("expense_ratio")
        aum = x.get("aum")
        return {"expense_ratio": float(er) if er not in (None, "") else None,
                "expense_ratio_date": x.get("expense_ratio_date"),
                "start_date": x.get("start_date"),
                # Kuvera's aum is in units of ₹10 lakh -> /10 gives ₹ crore.
                "aum_cr": float(aum) / 10 if aum not in (None, "") else None}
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
    """Plain description of a fund's exit load / lock-in ("~ ... (typical)" when not hand-checked)."""
    if fund.get("lock_in_years"):
        return f"No exit load · {fund['lock_in_years']}-year lock-in"
    tiers = fund.get("exit_load") or []
    if tiers == config.LIQUID_FUND_EXIT_LOAD:
        return "Tiny, first 6 days only (0.007% → 0.0045%)"
    if not tiers:
        text = "Nil"
    else:
        parts, prev = [], 0
        for max_days, pct in tiers:
            span = f"{max_days} days" if max_days < 365 or max_days % 365 else f"{max_days // 365} year" + ("s" if max_days >= 730 else "")
            parts.append(f"{pct:g}% if sold within {span}" if prev == 0 else f"{pct:g}% within {span}")
            prev = max_days
        text = "; ".join(parts) + "; nil after"
        if fund.get("free_pct"):
            text += f" (first {fund['free_pct']}% of units free)"
    return text if fund.get("exit_load_known", True) else f"~{text} (typical)"


def load_category(category):
    """
    DataFrame, one row per fund in the category, biggest funds first: name,
    code, fund size, NAV date and value, the window returns, expense ratio,
    exit load text (column "_nav" holds the raw prices only right after a
    download). Served from memory or the database copy straight away; a copy
    older than config.MF_NAV_CACHE_TTL is refreshed in the background. Only
    a category that has never been downloaded makes the caller wait.
    """
    key = ("category", category)
    with _memo_locks[key]:
        hit = _memo.get(key)
        if hit is None:
            saved = _db_load(category)
            if saved is not None:
                df, fetched_at = saved
                hit = _memo[key] = (fetched_at, df)
        if hit is not None:
            if time.time() - hit[0] >= config.MF_NAV_CACHE_TTL:
                _queue_refresh(category)
            return hit[1]
        df, _ = _fresh_download(category)
        _memo[key] = (time.time(), df)
        return df


def data_age_hours(category):
    """How old the shown copy of this category is, in hours (None if not loaded)."""
    hit = _memo.get(("category", category))
    return None if hit is None else (time.time() - hit[0]) / 3600


def _load_category(category):
    funds = load_universe().get(category, [])
    windows = LIQUID_WINDOWS if category == config.LIQUID_CATEGORY else EQUITY_WINDOWS

    def nav_of(f):
        try:
            return load_nav(f["code"])
        except Exception as e:
            print(f"[mutual_funds] NAV unavailable for {f['name']}: {e}")
            return None

    # Prices and fund details are fetched side by side (the ISIN comes from AMFI's list).
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        navs = ex.map(nav_of, funds)
        dets = ex.map(lambda f: load_details(f.get("isin")) if f.get("isin") else None, funds)
        fetched = list(zip(navs, dets))

    def one(f, got):
        (nav_res, det) = got
        row = {"Fund": f["name"], "_code": f["code"], "_fund": f, "Exit load": exit_load_text(f)}
        if nav_res is None:
            return {**row, "_nav": pd.Series(dtype=float), "NAV date": None}
        meta, nav = nav_res
        row.update({"_nav": nav, "NAV date": nav.index[-1].strftime("%d %b %Y") if len(nav) else None,
                    "NAV": float(nav.iloc[-1]) if len(nav) else None})
        for label, days, ann in windows:
            row[label] = period_return(nav, days, ann)
        if det is None:  # built-in fallback list has no ISIN - use the one from the NAV data
            det = load_details(meta.get("isin_growth"))
        row["Size ₹ Cr"] = det.get("aum_cr")
        row["Expense ratio %"] = det.get("expense_ratio")
        row["_er_date"] = det.get("expense_ratio_date")
        return row

    rows = [one(f, got) for f, got in zip(funds, fetched)]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if "Size ₹ Cr" not in df:
        df["Size ₹ Cr"] = None
    df["Size ₹ Cr"] = pd.to_numeric(df["Size ₹ Cr"], errors="coerce")
    # Funds with no price history at all (failed download) go last.
    df["_has_nav"] = df["_nav"].map(len) > 0
    df = df.sort_values(["_has_nav", "Size ₹ Cr"], ascending=[False, False], na_position="last")
    return df.drop(columns="_has_nav").reset_index(drop=True)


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
        if not is_liquid and basis == "1Y":
            # One good year says little about an equity fund - don't project from it.
            out.append({**base, "Status": "Too new to project (under 3 years old)"})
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
