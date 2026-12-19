"""
News and company filings for one stock (added 17 Dec 2026). Information only: nothing here
changes a score or the Shortlist. Three news tests on 5 years of BSE filings found no way to
pick better dips from news (APP_DOCUMENTATION.md section 10D); this is for reading.

Sources (all free, no key), tried together and merged:
- headlines: Google News RSS and Bing News RSS (both search Indian business sites such as
  Economic Times, Moneycontrol, Business Standard, Mint, CNBC-TV18), then Yahoo Finance, whose
  news for NSE stocks has been down since Dec 2026. Only headlines naming the company are kept.
- filings: the company's own announcements to BSE (results, orders, resignations, penalties,
  rating changes...), from BSE's public API. Routine paperwork (trading-window notices, lost
  share certificates, compliance certificates, newspaper ads, postal-ballot papers) is left out.
  Scrip codes are in bse_codes.json.

Every function returns [] on any failure, never raises.
"""
import json
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests
import streamlit as st

import config

_HEADERS = {"User-Agent": "Mozilla/5.0"}
_BSE_API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
_BSE_PDF = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/{}"
_ROUTINE = re.compile(
    r"trading window|loss of (share )?certificate|duplicate (share )?certificate|Reg\. ?39 ?\(3\)|"
    r"compliance certificate|Reg\. ?74 ?\(5\)|newspaper|advertisement|postal ballot|scrutini[sz]er|"
    r"book closure|record date|Reg\. ?7 ?\(3\)|Reg\. ?40 ?\(9\)|investor complaints|Reg\. ?13 ?\(3\)|"
    r"voting results",
    re.I,
)
# Not news: quote pages and data pages that only name the company.
_NOT_NEWS = re.compile(r"per share of|share price (today|live)|stock price (today|live)|share price$|stock price$|"
                       r"live updates?$|\bstock quote\b|ltd\.?$|limited$|summary$|share price - live|"
                       r"target share price|share price forecast|price prediction|stock forecast|option chain|"
                       r"share price announcement|share price \(|\blist of\b.*\bstocks\b|trading window", re.I)
# Company names that are also everyday words in market news need a stricter match.
_STRICT = {"BSE.NS": re.compile(r"\bBSE (Ltd|Limited|shares?|stock)\b", re.I)}
# Name words too common to identify a company on their own ("Runwal Enterprises" is not Adani Enterprises).
_COMMON_WORDS = {"india", "indian", "bank", "tata", "adani", "bajaj", "birla", "aditya", "mahindra", "godrej", "jindal",
                 "enterprises", "industries", "corporation", "company", "limited", "finance", "financial", "services",
                 "power", "energy", "motors", "motor", "steel", "cement", "cements", "pharma", "pharmaceuticals",
                 "chemicals", "housing", "urban", "development", "international", "national", "life", "insurance",
                 "capital", "holdings", "global", "technologies", "systems", "products", "healthcare", "laboratories",
                 "auto", "electric", "electricals", "infra", "infrastructure", "ports", "green", "union", "state",
                 "central", "general", "hindustan", "bharat", "oil", "gas", "foods", "consumer", "realty", "ventures"}
_GENERIC_FILING = re.compile(r"^(please )?(find|refer)( to)?( the)? (enclosed|attached)( file| herewith)?\.?\s*", re.I)
_INDEX_NAMES = {"^NSEI": "Nifty", "^BSESN": "Sensex"}   # market-wide news for the sector outlook
_codes = None
_names = None


def _load_codes():
    _bse_code("")
    return _codes


def _bse_code(ticker):
    global _codes
    if _codes is None:
        try:
            with open(os.path.join(os.path.dirname(__file__), "bse_codes.json"), encoding="utf-8") as f:
                _codes = json.load(f)
        except (OSError, ValueError):
            _codes = {}
    return _codes.get(ticker)


def company_name(ticker):
    global _names
    if ticker in _INDEX_NAMES:
        return _INDEX_NAMES[ticker]
    if _names is None:
        try:
            with open(os.path.join(os.path.dirname(__file__), "company_names.json"), encoding="utf-8") as f:
                _names = json.load(f)
        except (OSError, ValueError):
            _names = {}
    return _names.get(ticker) or ticker.split(".")[0]


def _names_company(title, ticker):
    """True if the headline names the company (full name, NSE symbol, or one of the name's
    first two words when long and not generic - "HUDCO" headlines rarely spell out the name)."""
    if ticker in _STRICT:
        return bool(_STRICT[ticker].search(title))
    name = company_name(ticker)
    low = title.lower()
    if re.sub(r"[^a-z]", "", low.replace("limited", "").replace("ltd", "")) == re.sub(r"[^a-z]", "", name.lower()):
        return False   # just the company's name: a quote page, not news
    words = [w for w in name.lower().split()[:2] if len(w) > 3 and w not in _COMMON_WORDS]
    # The NSE symbol counts only in capitals ("OIL" yes, "oil prices" no).
    symbol = ticker.split(".")[0]
    tokens = re.findall(r"[A-Z0-9&-]+", title)
    return name.lower() in low or symbol in tokens or any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)


def _topic(ticker):
    return "market" if ticker in _INDEX_NAMES else "share"


def _google(ticker, days):
    r = requests.get("https://news.google.com/rss/search",
                     params={"q": f'"{company_name(ticker)}" {_topic(ticker)} when:{days}d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                     headers=_HEADERS, timeout=15)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).findall("./channel/item"):
        title, _, source = (it.findtext("title") or "").rpartition(" - ")
        out.append({"when": it.findtext("pubDate"), "title": (title or source).strip(),
                    "source": (it.findtext("source") or source).strip(), "url": it.findtext("link")})
    return out


def _bing(ticker, days):
    r = requests.get("https://www.bing.com/news/search",
                     params={"q": f'"{company_name(ticker)}" {_topic(ticker)}', "format": "rss", "setlang": "en-IN", "cc": "IN"},
                     headers=_HEADERS, timeout=15)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).findall("./channel/item"):
        link = it.findtext("link") or ""
        real = parse_qs(urlparse(link).query).get("url", [link])[0]   # Bing wraps the article link
        out.append({"when": it.findtext("pubDate"), "title": (it.findtext("title") or "").strip(),
                    "source": urlparse(real).netloc.replace("www.", ""), "url": real})
    return out


def _yahoo(ticker, days):
    import yfinance as yf
    out = []
    for item in yf.Ticker(ticker).news or []:
        c = item.get("content", item) if isinstance(item, dict) else {}
        if c.get("title"):
            out.append({"when": c.get("pubDate"), "title": c["title"].strip(),
                        "source": (c.get("provider") or {}).get("displayName", "Yahoo"),
                        "url": ((c.get("canonicalUrl") or {}).get("url"))})
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def headlines(ticker, days=14, limit=10):
    """Newest headlines naming the company, from every source that answers, newest first:
    [{"date": Timestamp, "title", "source", "url"}]."""
    rows = []
    for src in (_google, _bing, _yahoo):
        if src is _yahoo and len(rows) >= limit:
            break   # Yahoo's NSE news has been down since Dec 2026; only asked when the others are thin
        try:
            rows += src(ticker, days)
        except Exception as e:
            print(f"[news] {src.__name__[1:]} headlines for {ticker} unavailable: {str(e)[:80]}")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    seen, out = set(), []
    for r in rows:
        try:
            when = pd.Timestamp(parsedate_to_datetime(r["when"])) if not str(r["when"])[:4].isdigit() else pd.Timestamp(r["when"])
            when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
        except (TypeError, ValueError):
            continue
        key = re.sub(r"[^a-z0-9]", "", r["title"].lower())[:60]
        if (not r["title"] or when < cutoff or key in seen or _NOT_NEWS.search(r["title"].strip())
                or not _names_company(r["title"], ticker)):
            continue
        seen.add(key)
        out.append({**r, "date": when.tz_convert(config.MARKET_TIMEZONE)})
    out.sort(key=lambda r: r["date"], reverse=True)
    return [{k: r[k] for k in ("date", "title", "source", "url")} for r in out[:limit]]


@st.cache_data(ttl=3600, show_spinner=False)
def filings(ticker, days=14, limit=10):
    """The company's own BSE announcements in the last `days` days, routine paperwork left out,
    newest first: [{"date": Timestamp, "category", "title", "url"}]."""
    code = _bse_code(ticker)
    if not code:
        return []
    today = pd.Timestamp.now(tz=config.MARKET_TIMEZONE)
    try:
        r = requests.get(_BSE_API, params={
            "pageno": 1, "strCat": "-1", "strPrevDate": (today - pd.Timedelta(days=days)).strftime("%Y%m%d"),
            "strScrip": code, "strSearch": "P", "strToDate": today.strftime("%Y%m%d"), "strType": "C", "subcategory": "-1"},
            headers={**_HEADERS, "Referer": "https://www.bseindia.com/", "Accept": "application/json"}, timeout=20)
        r.raise_for_status()
        table = r.json().get("Table") or []
    except Exception as e:
        print(f"[news] BSE filings for {ticker} unavailable: {str(e)[:80]}")
        return []
    out = []
    for x in table:
        # The headline is often just "Please refer enclosed file": then the subject says more.
        head = _GENERIC_FILING.sub("", (x.get("HEADLINE") or "").strip())
        subject = re.sub(r"^Announcement under Regulation 30 \(LODR\)-\s*", "", (x.get("NEWSSUB") or "").strip(), flags=re.I)
        title = head[:1].upper() + head[1:] if len(head) >= 15 else subject
        title = title if len(title) <= 180 else title[:177].rsplit(" ", 1)[0] + "..."
        text = f"{x.get('SUBCATNAME') or ''} {subject} {title}"
        if not title or _ROUTINE.search(text):
            continue
        try:
            when = pd.Timestamp(x.get("DissemDT") or x.get("NEWS_DT")).tz_localize(config.MARKET_TIMEZONE)
        except (TypeError, ValueError):
            continue
        out.append({"date": when, "category": (x.get("SUBCATNAME") or x.get("CATEGORYNAME") or "").strip(),
                    "title": title, "url": _BSE_PDF.format(x["ATTACHMENTNAME"]) if x.get("ATTACHMENTNAME") else None})
    out.sort(key=lambda r: r["date"], reverse=True)
    return out[:limit]


def for_many(tickers, days=14):
    """{ticker: (headlines, filings)} for several stocks at once (for the AI write-ups)."""
    def one(t):
        return t, (headlines(t, days), filings(t, days))
    with ThreadPoolExecutor(max_workers=min(len(tickers), 8) or 1) as ex:
        return dict(ex.map(one, tickers))


# --- Quarterly results dates from BSE (18 Dec 2026) -------------------------------------------
# Companies must tell the exchange about the board meeting that approves their results, so BSE's
# lists are exact, unlike Yahoo's calendar (an estimate, missing for some companies).
_BSE_BASE = "https://api.bseindia.com/BseIndiaAPI/api/"
_BSE_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/131.0 Safari/537.36",
                "Referer": "https://www.bseindia.com/", "Origin": "https://www.bseindia.com",
                "Accept": "application/json, text/plain, */*"}


class _BseDown(Exception):
    """Raised inside cached look-ups so a failed answer isn't kept."""


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _bse_upcoming_results_cached():
    r = requests.get(_BSE_BASE + "Corpforthresults/w", headers=_BSE_HEADERS, timeout=20)
    r.raise_for_status()
    rows = r.json()
    if not isinstance(rows, list):
        raise _BseDown("unexpected answer")
    by_code = {str(v): k for k, v in _load_codes().items()}
    out = {}
    for x in rows:
        t = by_code.get(str(x.get("scrip_Code")))
        try:
            d = pd.Timestamp(x.get("meeting_date")).date()
        except (TypeError, ValueError):
            continue
        if t and (t not in out or d < out[t]):
            out[t] = d
    return out


def bse_upcoming_results():
    """{ticker: date} of announced results board meetings, all companies (one request, cached 6 h)."""
    try:
        return _bse_upcoming_results_cached()
    except Exception as e:
        print(f"[news] BSE forthcoming results unavailable: {str(e)[:80]}")
        return {}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _bse_results_meetings_cached(code):
    r = requests.get(_BSE_BASE + "BoardMeeting/w", params={"scripcode": code, "purposecode": "", "fromdt": "", "todt": ""},
                     headers=_BSE_HEADERS, timeout=20)
    r.raise_for_status()
    table = r.json().get("Table")
    if table is None:
        raise _BseDown("unexpected answer")
    dates = set()
    for x in table:
        if "result" in str(x.get("Purpose_name") or "").lower():
            try:
                dates.add(pd.Timestamp(x.get("meeting_date")).date())
            except (TypeError, ValueError):
                pass
    return sorted(dates)


def bse_results_meetings(ticker):
    """Sorted dates of the company's results board meetings on BSE (past and announced); [] if unknown."""
    code = _bse_code(ticker)
    if not code:
        return []
    try:
        return _bse_results_meetings_cached(code)
    except Exception as e:
        print(f"[news] BSE board meetings for {ticker} unavailable: {str(e)[:80]}")
        return []

