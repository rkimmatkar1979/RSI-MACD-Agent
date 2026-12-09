"""
What the funds in a portfolio actually own, and how much they overlap.

Holdings come from Capital Friends' open data (capitalfriends.in), read each
month from the fund houses' own portfolio disclosures - free, no key, CC BY
4.0 (the credit line below must be shown wherever this data is used).

    https://jagadeeshkmanne.github.io/capital-friends-india-mf-data/v1/

Overlap between two funds = the sum, over every company both hold, of the
smaller of the two weights. 0% = nothing in common, 100% = identical. Only
the stock part counts (Indian and foreign shares, minus any part hedged
with futures, which behaves like cash).
"""

import re
from concurrent.futures import ThreadPoolExecutor

import requests

import mutual_funds

BASE = "https://jagadeeshkmanne.github.io/capital-friends-india-mf-data/v1"
CREDIT = "Fund holdings: Capital Friends (capitalfriends.in), from the fund houses' monthly disclosures, CC BY 4.0"
HOLDINGS_TTL = 24 * 3600   # published monthly; a day's cache is plenty
TIMEOUT = 20

HIGH_OVERLAP_PCT = 50      # two funds sharing this much = little point owning both
SOME_OVERLAP_PCT = 30


def _fetch(code):
    try:
        fund = requests.get(f"{BASE}/latest/funds/{int(code)}.json", timeout=TIMEOUT)
        if fund.status_code == 404:
            return None
        fund.raise_for_status()
        path = fund.json()["scheme"]["path"]
        scheme = requests.get(f"{BASE}/{path}", timeout=TIMEOUT)
        scheme.raise_for_status()
        d = scheme.json()
    except Exception as e:
        print(f"[mf_holdings] holdings unavailable for {code}: {e}")
        return None
    stocks = {}
    for h in d.get("holdings", []):
        if h.get("asset") not in ("Equity", "Foreign Equity") or not h.get("isin"):
            continue
        w = float(h.get("weight") or 0) - float(h.get("hedged") or 0)
        if w <= 0:
            continue
        prev = stocks.get(h["isin"])
        stocks[h["isin"]] = (_tidy(h.get("name") or h["isin"]), (prev[1] if prev else 0) + w)
    return {"scheme": d.get("name"), "month": d.get("month"), "stocks": stocks}


def _tidy(name):
    """Drop footnote marks some fund houses add ("HDFC Bank Ltd.£") and shorten "Limited"."""
    name = re.sub(r"[^\w.)&]+$", "", name.strip())
    name = re.sub(r"^(EQ|EQUITY)\s*-\s*", "", name, flags=re.I)
    name = re.sub(r"\s+LIMITED$", " LTD." if name.isupper() else " Ltd.", name, flags=re.I)
    return name.replace(" Limited", " Ltd.").replace("Ltd..", "Ltd.")


def _nicer(a, b):
    """Of two spellings of one company, prefer the one not in ALL CAPS."""
    return b if a.isupper() and not b.isupper() else a


def load_holdings(code):
    """{"scheme", "month", "stocks": {isin: (name, weight %)}} for an AMFI code, or None if not covered."""
    result = mutual_funds._cached(("holdings", int(code)), HOLDINGS_TTL, lambda: _fetch(code))
    if result is None:
        mutual_funds._memo.pop(("holdings", int(code)), None)  # retry next time
    return result


def overlap_pct(a, b):
    common = set(a["stocks"]) & set(b["stocks"])
    return sum(min(a["stocks"][i][1], b["stocks"][i][1]) for i in common), common


def analyze(funds):
    """
    funds: [{"Fund": name, "_code": amfi code or None, "Value ₹": value}, ...] (the portfolio rows).
    Returns {"pairs": [...], "exposure": [...], "missing": [...], "months": {...}, "actions": [...]}.
    """
    with_code = [f for f in funds if f.get("_code") is not None]
    with ThreadPoolExecutor(max_workers=8) as ex:
        data = dict(zip([f["Fund"] for f in with_code], ex.map(lambda f: load_holdings(f["_code"]), with_code)))
    have = [f for f in with_code if data.get(f["Fund"])]
    missing = [f["Fund"] for f in with_code if not data.get(f["Fund"])]

    pairs = []
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            pct, common = overlap_pct(data[a["Fund"]], data[b["Fund"]])
            top = sorted(common, key=lambda s: -min(data[a["Fund"]]["stocks"][s][1], data[b["Fund"]]["stocks"][s][1]))[:5]
            pairs.append({"Fund A": a["Fund"], "Fund B": b["Fund"], "Overlap %": pct, "Shared companies": len(common),
                          "Biggest shared": ", ".join(_nicer(data[a["Fund"]]["stocks"][s][0], data[b["Fund"]]["stocks"][s][0])
                                                      for s in top)})
    pairs.sort(key=lambda p: -p["Overlap %"])

    # Look-through: how much of your money ends up in each company across all funds.
    total = sum(f["Value ₹"] for f in funds) or 1
    exposure = {}
    for f in have:
        for isin, (name, w) in data[f["Fund"]]["stocks"].items():
            e = exposure.setdefault(isin, {"Company": name, "₹ in it": 0.0, "Through": []})
            e["Company"] = _nicer(e["Company"], name)
            e["₹ in it"] += f["Value ₹"] * w / 100
            e["Through"].append(f["Fund"])
    exp = sorted(exposure.values(), key=lambda e: -e["₹ in it"])[:15]
    for e in exp:
        e["% of portfolio"] = e["₹ in it"] / total * 100
        e["Funds"] = len(e["Through"])
        e["Through"] = ", ".join(e["Through"])

    actions = []
    for p in pairs:
        if p["Overlap %"] >= HIGH_OVERLAP_PCT:
            actions.append(f"**{p['Fund A']}** and **{p['Fund B']}** share {p['Overlap %']:.0f}% of their holdings "
                           f"({p['Shared companies']} companies, e.g. {p['Biggest shared'].split(', ')[0]}) - owning "
                           "both adds little spread. Keep the better one for new money.")
    for e in exp[:3]:
        if e["% of portfolio"] >= 8 and e["Funds"] >= 2:
            actions.append(f"**{e['Company']}** makes up about {e['% of portfolio']:.0f}% of your money through "
                           f"{e['Funds']} funds - more than you might expect from any single company.")
    return {"pairs": pairs, "exposure": exp, "missing": missing, "actions": actions,
            "months": {f["Fund"]: data[f["Fund"]]["month"] for f in have}}
