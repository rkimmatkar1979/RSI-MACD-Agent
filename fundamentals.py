"""Company fundamentals via yfinance + screener.in — cached data layer for the AI Commentary tab."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup

_PL_ROWS = [
    "Total Revenue",
    "Gross Profit",
    "EBITDA",
    "Operating Income",
    "Net Income",
]

_CF_ROWS = [
    "Operating Cash Flow",
    "Investing Cash Flow",
    "Financing Cash Flow",
    "Capital Expenditure",
    "Free Cash Flow",
]

_SCREENER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# One requests.Session per thread — reuses the TCP/TLS connection to
# screener.in within a prefetch batch instead of opening a fresh socket
# for every ticker.
_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update(_SCREENER_HEADERS)
        _thread_local.session = s
    return _thread_local.session


def _ticker_to_screener(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")


def _parse_screener_section(rows, header_cells) -> tuple[dict, list] | None:
    """Extract last-4-column data from a screener.in table's row list."""
    last4 = header_cells[1:][-4:]
    if not last4:
        return None
    col_indices = [header_cells.index(q) for q in last4]
    data = {}
    for row in rows[1:]:
        cells = [td.get_text(strip=True) for td in row.find_all(["th", "td"])]
        if not cells:
            continue
        label = cells[0].rstrip("+").strip()
        if not label or label == "No. of Shareholders":
            continue
        data[label] = [cells[ci] if ci < len(cells) else "—" for ci in col_indices]
    return (data, last4) if data else None


# screener.in stops answering when it gets many requests at once (a scan's
# prefetch + AI write-ups used to ask for 8 pages in parallel), so at most two
# pages are fetched at a time, and a stock that just failed is not retried for
# a few minutes.
_SCREENER_SLOTS = threading.BoundedSemaphore(2)
_SCREENER_FAILED = {}           # ticker -> time of last failed fetch
_SCREENER_RETRY_AFTER = 600     # seconds
# When screener.in doesn't answer at all (timeout / refused connection) every
# stock would wait for its own timeouts - skip the site for everyone for a while
# and show Yahoo's figures straight away instead.
_SCREENER_DOWN_UNTIL = [0.0]


def _num(text):
    try:
        return float(str(text).replace(",", "").replace("%", "").replace("₹", "").replace("Cr.", "").strip())
    except ValueError:
        return None


def _parse_top_ratios(soup) -> dict:
    """screener.in's headline ratios, e.g. {"Stock P/E": 25.3, "ROE": 18.2, ...} (percent values as numbers)."""
    out = {}
    ul = soup.find("ul", id="top-ratios")
    for li in (ul.find_all("li") if ul else []):
        name, num = li.find("span", class_="name"), li.find("span", class_="number")
        if name and num:
            out[name.get_text(strip=True)] = _num(num.get_text(strip=True))
    return out


def _parse_about(soup) -> str | None:
    box = soup.select_one(".company-profile .about") or soup.select_one("div.about")
    import re
    text = box.get_text(" ", strip=True) if box else ""
    text = re.sub(r"\s*\[\d+\]", "", text)          # screener.in's source markers, e.g. "[1]"
    return text.strip() or None


def _latest_debt_to_equity(section) -> tuple[float | None, bool]:
    """(borrowings / shareholders' equity from the latest balance sheet, is_bank). Banks list
    customer deposits separately; their ratio counts borrowings only."""
    table = section.find("table") if section else None
    if not table:
        return None, False
    rows = {}
    for row in table.find_all("tr")[1:]:
        cells = [c.get_text(strip=True) for c in row.find_all(["th", "td"])]
        if cells:
            rows[cells[0].rstrip("+").strip()] = [_num(c) for c in cells[1:]]
    debt = rows.get("Borrowings") or rows.get("Borrowing")
    cap, res = rows.get("Equity Capital"), rows.get("Reserves")
    if not (debt and cap and res):
        return None, "Deposits" in rows
    for d, c, r in zip(reversed(debt), reversed(cap), reversed(res)):
        if d is not None and c is not None and r is not None and (c + r) > 0:
            return d / (c + r), "Deposits" in rows
    return None, "Deposits" in rows


def _fetch_screener_page(ticker: str) -> dict:
    """One screener.in page -> shareholding, cash flow, headline ratios, debt/equity and the
    "About" text. Raises when the page can't be fetched, so the cached wrapper below never
    stores a failure (a failed fetch used to show "not available" for a whole week)."""
    import time

    if time.time() < _SCREENER_DOWN_UNTIL[0]:
        raise RuntimeError("screener.in not answering - skipped for a few minutes")
    last = _SCREENER_FAILED.get(ticker)
    if last and time.time() - last < _SCREENER_RETRY_AFTER:
        raise RuntimeError("screener.in failed recently - waiting before retrying")
    slug = _ticker_to_screener(ticker)
    err = None
    with _SCREENER_SLOTS:
        if time.time() < _SCREENER_DOWN_UNTIL[0]:       # went down while this one was queued
            raise RuntimeError("screener.in not answering - skipped for a few minutes")
        for suffix in ("/consolidated/", "/"):
            for attempt in range(2):
                try:
                    r = _get_session().get(f"https://www.screener.in/company/{slug}{suffix}", timeout=(5, 15))
                except (requests.ConnectionError, requests.Timeout) as e:
                    _SCREENER_DOWN_UNTIL[0] = time.time() + _SCREENER_RETRY_AFTER
                    raise RuntimeError(f"screener.in not answering ({type(e).__name__}) - skipped for 10 minutes") from e
                except requests.RequestException as e:
                    err = e
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.status_code == 429:
                    err = RuntimeError("screener.in: too many requests")
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            else:
                continue
            if r.status_code != 200:
                err = RuntimeError(f"screener.in HTTP {r.status_code}")
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            result = {"shareholding": None, "cashflow": None, "ratios": _parse_top_ratios(soup),
                      "about": _parse_about(soup), "debt_to_equity": None, "is_bank": False}
            result["debt_to_equity"], result["is_bank"] = _latest_debt_to_equity(soup.find("section", id="balance-sheet"))
            result["margin_ttm"] = _screener_margin(soup.find("section", id="quarters"))
            for section in soup.find_all("section"):
                h2 = section.find("h2")
                if not h2:
                    continue
                h2_text = h2.get_text()
                is_sh = "Shareholding" in h2_text
                is_cf = "Cash Flow" in h2_text
                if not is_sh and not is_cf:
                    continue
                table = section.find("table")
                if not table:
                    continue
                rows = table.find_all("tr")
                if not rows:
                    continue
                header_cells = [td.get_text(strip=True) for td in rows[0].find_all(["th", "td"])]
                parsed = _parse_screener_section(rows, header_cells)
                if parsed:
                    result["shareholding" if is_sh else "cashflow"] = parsed
            # A consolidated page with no tables (company has no subsidiaries) -> try the standalone page.
            if suffix == "/consolidated/" and result["cashflow"] is None and result["shareholding"] is None:
                continue
            _SCREENER_FAILED.pop(ticker, None)
            return result
    _SCREENER_FAILED[ticker] = time.time()
    raise RuntimeError(f"screener.in page unavailable for {ticker}: {err}")


@st.cache_data(ttl=604800, show_spinner=False)
def _scrape_screener_page_cached(ticker: str) -> dict:
    return _fetch_screener_page(ticker)


def _scrape_screener_page(ticker: str) -> dict:
    """Cached for a week when the fetch works; on failure returns empty parts (not cached)."""
    try:
        return _scrape_screener_page_cached(ticker)
    except Exception as e:
        print(f"[fundamentals] screener scrape failed for {ticker}: {e}")
        return {"shareholding": None, "cashflow": None, "ratios": {}, "about": None,
                "debt_to_equity": None, "is_bank": False}


def _screener_to_df(raw) -> pd.DataFrame | None:
    if raw is None:
        return None
    data, cols = raw
    return pd.DataFrame(data, index=cols).T


@st.cache_data(ttl=604800, show_spinner=False)
def get_shareholding(ticker: str) -> pd.DataFrame | None:
    """Quarterly shareholding pattern (Promoters/FII/DII/Public) from screener.in."""
    return _screener_to_df(_scrape_screener_page(ticker).get("shareholding"))


@st.cache_data(ttl=604800, show_spinner=False)
def get_screener_cashflow(ticker: str) -> pd.DataFrame | None:
    """Annual cash flow from screener.in."""
    return _screener_to_df(_scrape_screener_page(ticker).get("cashflow"))


@st.cache_data(ttl=86400, show_spinner=False)
def scan_ratios(ticker: str) -> dict:
    """
    P/E (trailing), debt/equity (as a ratio, e.g. 0.45) and last-12-month profit from Yahoo, for
    the Score's bad-fundamentals rule (strategy.fundamentals_penalty). Cached a day; a failed
    look-up isn't cached and returns {} (no penalty).
    """
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    if not info:
        raise _NoRatios()
    de = info.get("debtToEquity")
    return {"pe": info.get("trailingPE"), "de": de / 100 if isinstance(de, (int, float)) else None,
            "profit": info.get("netIncomeToCommon")}


class _NoRatios(Exception):
    """Raised inside the cached look-up so an empty answer is not cached."""


def ratios_for(tickers) -> dict:
    """
    {ticker: scan_ratios(ticker)} for many stocks (6 at a time); stocks that fail are tried once
    more, 2 at a time; still failing gives {} (no points off). Prints the coverage.
    """
    def one(t):
        try:
            return t, scan_ratios(t)
        except Exception:
            return t, {}
    tickers = list(tickers)
    with ThreadPoolExecutor(max_workers=6) as ex:
        out = dict(ex.map(one, tickers))
    missing = [t for t, v in out.items() if not v]
    if missing:
        with ThreadPoolExecutor(max_workers=2) as ex:
            out.update(dict(ex.map(one, missing)))
    got = sum(1 for v in out.values() if v)
    print(f"[fundamentals] P/E, debt and profit for {got} of {len(tickers)} stocks")
    return out


def _yahoo_part(what: str, ticker: str):
    """One Yahoo look-up; raises when Yahoo gives nothing, so the cache never keeps a blank."""
    t = yf.Ticker(ticker)
    out = {"info": lambda: t.info, "q_pl": lambda: t.quarterly_income_stmt, "cf": lambda: t.cashflow}[what]()
    if out is None or len(out) == 0 or (what == "info" and len(out) < 5):
        raise _NoRatios(f"Yahoo {what} empty for {ticker}")
    return out


@st.cache_data(ttl=604800, show_spinner=False)
def _yahoo_part_cached(what: str, ticker: str):
    return _yahoo_part(what, ticker)


def _yahoo_basics(ticker: str):
    """
    Yahoo part of the company basics (info, quarterly P&L, annual cash flow), fetched in parallel.
    Each part is cached a week only when Yahoo answered; a blank answer (Yahoo's frequent
    "Invalid Crumb" error) is tried once more and otherwise shown as missing for this view only.
    Until 18 Dec 2026 a blank was cached for a week, which left P/B, EPS and Profit Margin
    empty for many stocks.
    """
    def one(what, empty):
        for attempt in range(2):
            try:
                return _yahoo_part_cached(what, ticker)
            except Exception:
                if attempt == 0:
                    import time
                    time.sleep(1)
        print(f"[fundamentals] Yahoo {what} unavailable for {ticker}")
        return empty

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_info = ex.submit(one, "info", {})
        f_qpl = ex.submit(one, "q_pl", pd.DataFrame())
        f_cf = ex.submit(one, "cf", pd.DataFrame())
        return f_info.result(), f_qpl.result(), f_cf.result()


def _ttm_margin(q_pl):
    """Net profit / revenue over the last 4 quarters from Yahoo's quarterly P&L (None if missing or stale)."""
    try:
        rev_row = next(r for r in ("Total Revenue", "Operating Revenue") if r in q_pl.index)
        cols = list(q_pl.columns[:4])
        if len(cols) < 4 or (pd.Timestamp.now() - pd.Timestamp(cols[0])).days > 200:
            return None
        rev = pd.to_numeric(q_pl.loc[rev_row, cols], errors="coerce")
        net = pd.to_numeric(q_pl.loc["Net Income", cols], errors="coerce")
        if rev.notna().all() and net.notna().all() and rev.sum() > 0:
            return float(net.sum() / rev.sum())
    except Exception:
        pass
    return None


def _screener_margin(section):
    """Net profit / sales over the last 4 quarters from screener.in's "Quarterly Results" table."""
    table = section.find("table") if section else None
    if not table:
        return None
    rows = {}
    for row in table.find_all("tr")[1:]:
        cells = [c.get_text(strip=True) for c in row.find_all(["th", "td"])]
        if cells:
            rows[cells[0].rstrip("+").strip()] = [_num(c) for c in cells[1:]]
    sales = rows.get("Sales") or rows.get("Revenue")
    net = rows.get("Net Profit")
    if not sales or not net or len(sales) < 4 or len(net) < 4:
        return None
    s, n = sales[-4:], net[-4:]
    if any(v is None for v in s + n) or sum(s) <= 0:
        return None
    return sum(n) / sum(s)


def _short_description(text, max_chars=420):
    """First sentences of a company profile, cut at a sentence end near max_chars."""
    import re
    if not text:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[:end + 1] if end > 120 else cut.rsplit(" ", 1)[0] + "…").strip()


def get_company_basics(ticker: str):
    """
    Returns a dict with:
      info              — yfinance .info dict, with gaps filled from screener.in and two extra keys:
                          "debt_to_equity_x" (borrowings / equity, e.g. 0.45) and "is_bank"
      description       — a few sentences on what the company does (screener.in, else Yahoo)
      quarterly_pl      — quarterly income statement (last 4 quarters)
      annual_cashflow   — annual cash flow from yfinance (fallback)
      screener_cashflow — annual cash flow from screener.in (primary)
      shareholding      — quarterly Promoter/FII/DII/Public % from screener.in
    Returns None on failure.

    Yahoo and screener.in are cached separately (a week each), so a screener.in
    hiccup is retried on the next view instead of being remembered for a week.
    """
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_yahoo, f_scr = ex.submit(_yahoo_basics, ticker), ex.submit(_scrape_screener_page, ticker)
            (info, q_pl, annual_cf), screener = f_yahoo.result(), f_scr.result()
        info = dict(info)
        ratios = screener.get("ratios") or {}
        # Fill Yahoo's gaps from screener.in's headline ratios.
        if info.get("returnOnEquity") is None and ratios.get("ROE") is not None:
            info["returnOnEquity"] = ratios["ROE"] / 100
        if info.get("trailingPE") is None and ratios.get("Stock P/E") is not None:
            info["trailingPE"] = ratios["Stock P/E"]
        if info.get("marketCap") is None and ratios.get("Market Cap") is not None:
            info["marketCap"] = ratios["Market Cap"] * 1e7           # screener: Rs crore
        if info.get("dividendYield") is None and ratios.get("Dividend Yield") is not None:
            info["dividendYield"] = ratios["Dividend Yield"]
        # P/B, EPS and profit margin had no backup (18 Dec 2026): work them out from screener.in's
        # price, book value and P/E, and from the last 4 quarters' profit and revenue.
        price = ratios.get("Current Price") or info.get("currentPrice") or info.get("regularMarketPrice")
        if info.get("priceToBook") is None and price and ratios.get("Book Value"):
            info["priceToBook"] = price / ratios["Book Value"]
        if info.get("trailingEps") is None and price and ratios.get("Stock P/E"):
            info["trailingEps"] = price / ratios["Stock P/E"]
        if info.get("profitMargins") is None:
            info["profitMargins"] = screener.get("margin_ttm") or _ttm_margin(q_pl)
        # Debt-to-equity as a plain multiple: latest balance sheet on screener.in, else Yahoo's
        # figure (which Yahoo gives x100, e.g. 45.2 for 0.45).
        de = screener.get("debt_to_equity")
        if de is None and info.get("debtToEquity") is not None:
            try:
                de = float(info["debtToEquity"]) / 100
            except (TypeError, ValueError):
                de = None
        info["debt_to_equity_x"] = de
        info["is_bank"] = bool(screener.get("is_bank"))
        return {
            "info": info,
            "description": _short_description(screener.get("about") or info.get("longBusinessSummary")),
            "quarterly_pl": q_pl,
            "annual_cashflow": annual_cf,
            "screener_cashflow": _screener_to_df(screener.get("cashflow")),
            "shareholding": _screener_to_df(screener.get("shareholding")),
        }
    except Exception as e:
        print(f"[fundamentals] {ticker}: {e}")
        return None


def prefetch_all(tickers):
    """Warms get_company_basics for all tickers in parallel (8 outer workers,
    each spawning 4 inner workers for yfinance + screener — runs once per scan
    then hits cache for the rest of the week)."""
    with ThreadPoolExecutor(max_workers=min(len(tickers), 8)) as ex:
        list(ex.map(get_company_basics, tickers))   # screener.in itself is limited to 2 at a time
