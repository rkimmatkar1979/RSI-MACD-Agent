"""One-time screener.in download of yearly P&L, balance sheet and cash flow (~12 years) for every stock
that was ever in the 250, to build the PRD 2.2 quality score point-in-time. ~1 page/second."""
import os, pickle, re, time
import pandas as pd, requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
OUT = os.path.join(S, "nse", "screener_annual.pkl")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
P = pickle.load(open(os.path.join(S, "prices_long.pkl"), "rb"))
syms = sorted(t.replace(".NS", "") for t in P)
def num(x):
    x = x.replace(",", "").replace("%", "").strip()
    try: return float(x)
    except ValueError: return None
def tables(html):
    soup = BeautifulSoup(html, "html.parser"); out = {}
    for sid in ("profit-loss", "balance-sheet", "cash-flow"):
        sec = soup.find("section", id=sid)
        t = sec.find("table") if sec else None
        if not t: continue
        rows = t.find_all("tr"); hdr = [c.get_text(strip=True) for c in rows[0].find_all(["th", "td"])][1:]
        data = {}
        for row in rows[1:]:
            cells = [c.get_text(strip=True) for c in row.find_all(["th", "td"])]
            if cells: data[cells[0].rstrip("+").strip()] = [num(c) for c in cells[1:]]
        out[sid] = pd.DataFrame({k: v[:len(hdr)] + [None] * (len(hdr) - len(v)) for k, v in data.items()}, index=hdr)
    return out
def one(sym):
    best = None
    for suf in ("consolidated/", ""):
        for k in range(3):
            try:
                r = requests.get(f"https://www.screener.in/company/{sym}/{suf}", headers=H, timeout=20)
                break
            except requests.RequestException:
                time.sleep(3)
        else:
            continue
        time.sleep(1.0)
        if r.status_code != 200: continue
        t = tables(r.text)
        n = t["profit-loss"]["Net Profit"].notna().sum() if "profit-loss" in t and "Net Profit" in t["profit-loss"] else 0
        if best is None or n > best[0]: best = (n, suf or "standalone", t)
    return sym, best
if __name__ == "__main__":
    res = {}
    with ThreadPoolExecutor(2) as ex:
        for i, (sym, b) in enumerate(ex.map(one, syms), 1):
            res[sym] = b
            if i % 50 == 0 or i == len(syms):
                pickle.dump(res, open(OUT, "wb")); print(f"{i}/{len(syms)} pages, with data: {sum(v is not None for v in res.values())}", flush=True)
    print("DONE", flush=True)
