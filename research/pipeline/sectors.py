"""Sectors for past index members that today's config.SECTOR_MAP doesn't know (Phase 0 leak fix).

Without this, 117 past stocks were scored as sector "Other" in the backtest. That label mostly meant "left
the index later", which is future information. Each stock now gets a sector from NSE's industry
classification (Nifty Total Market list), translated to the app's sector names the way today's map does
it; stocks NSE no longer lists were classified by hand from the company's business.
"""
import pandas as pd

from research.paths import data

# NSE industry -> app sector (how today's SECTOR_MAP translates NSE's industries)
NSE_TO_APP = {
    "Automobile and Auto Components": "Auto & Auto Ancillaries",
    "Capital Goods": "Capital Goods",
    "Chemicals": "Chemicals",
    "Construction": "Infrastructure",
    "Construction Materials": "Cement",
    "Consumer Durables": "Consumer Durables",
    "Consumer Services": "Consumer Services",
    "Diversified": "Other",
    "Fast Moving Consumer Goods": "FMCG",
    "Financial Services": "Financial Services",      # banks split off below
    "Forest Materials": "Other",
    "Healthcare": "Pharma",                           # hospitals / diagnostics split off below
    "Information Technology": "IT",
    "Media Entertainment & Publication": "Media",
    "Metals & Mining": "Metals & Mining",
    "Oil Gas & Consumable Fuels": "Oil & Gas",
    "Power": "Power",
    "Realty": "Realty",
    "Services": "Infrastructure",
    "Telecommunication": "Telecom",
    "Textiles": "Textiles",
}

# no longer in NSE's lists (merged, delisted or renamed): by hand from the business
BY_HAND = {
    "APLLTD": "Pharma", "ASTRAZEN": "Pharma", "BASF": "Chemicals", "BAYERCROP": "Chemicals", "BBTC": "FMCG",
    "BLUEDART": "Infrastructure", "DBCORP": "Media", "DISHTV": "Media", "FCONSUMER": "FMCG",
    "FINEORG": "Chemicals", "FRETAIL": "Consumer Services", "GFLLIMITED": "Chemicals", "GUJENERGY": "Oil & Gas",
    "HATSUN": "FMCG", "JAGRAN": "Media", "JETAIRWAYS": "Infrastructure", "JSWDULUX": "Consumer Durables",
    "KIOCL": "Metals & Mining", "METROBRAND": "Consumer Durables", "PGHH": "FMCG", "PRSMJOHNSN": "Cement",
    "RAJESHEXPO": "Consumer Durables", "RCOM": "Telecom", "RELINFRA": "Power", "SADBHAV": "Infrastructure",
    "SANOFI": "Pharma", "SKFINDIA": "Capital Goods", "SYMPHONY": "Consumer Durables", "VAKRANGEE": "IT",
    "VARROC": "Auto & Auto Ancillaries", "VINATIORGA": "Chemicals",
    # the 27 companies with no Yahoo prices (Phase 2 rebuilds them from NSE bhavcopy)
    "ABIRLANUVO": "Other", "CAIRN": "Oil & Gas", "GSKCONS": "FMCG", "HDFC": "Financial Services",
    "IDFC": "Financial Services", "INGVYSYABK": "Banking", "RELCAPITAL": "Financial Services",
    "VIDEOIND": "Consumer Durables", "TV18BRDCST": "Media", "TUBEINVEST": "Auto & Auto Ancillaries",
    "SYNDIBANK": "Banking", "SHRIRAMCIT": "Financial Services", "PEL": "Financial Services", "MINDTREE": "IT",
    "HEXAWARE": "IT", "GRUH": "Financial Services", "GSPL": "Oil & Gas", "ALBK": "Banking",
    "BHARATFIN": "Financial Services", "TATAMTRDVR": "Auto & Auto Ancillaries", "DHFL": "Financial Services",
    "DALMIABHA": "Cement", "VIJAYABANK": "Banking", "DHANI": "Financial Services", "ISEC": "Financial Services",
    "ORIENTBANK": "Banking", "CORPBANK": "Banking",
}

_HEALTH_WORDS = ("hospital", "health", "diagnostic", "lab ", "labs", "medical", "care")


def extended_map(base):
    """base = config.SECTOR_MAP. Returns a copy with every past member we know of filled in."""
    out = dict(base)
    lst = pd.read_csv(data("nse_lists", "ind_niftytotalmarket_list.csv"))
    for _, r in lst.iterrows():
        t = r["Symbol"] + ".NS"
        if t in out:
            continue
        s = NSE_TO_APP.get(r["Industry"], "Other")
        name = str(r["Company Name"]).lower()
        if s == "Financial Services" and "bank" in name:
            s = "Banking"
        if s == "Pharma" and any(w in name for w in _HEALTH_WORDS):
            s = "Healthcare"
        out[t] = s
    for sym, s in BY_HAND.items():
        out.setdefault(sym + ".NS", s)
    return out
