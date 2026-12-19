"""5 years of BSE company announcements (Oct 2021 - Dec 2026) for the matched stocks. ~0.8 s between requests.
Saves one small file per stock (date, category, subcategory, headline) so it can resume."""
import json, os, time, requests, pandas as pd
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData", "bse")
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/", "Accept": "application/json"}
U = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
KEEP = ["NEWSID", "NEWS_DT", "DissemDT", "CATEGORYNAME", "SUBCATNAME", "NEWSSUB", "HEADLINE"]
codes = json.load(open(os.path.join(S, "codes.json")))
qs = pd.date_range("2021-10-01", "2026-12-31", freq="QS")
sess = requests.Session(); sess.headers.update(H)
nreq = 0

def get(params):
    global nreq
    for a in range(4):
        try:
            time.sleep(0.8); nreq += 1
            r = sess.get(U, params=params, timeout=40)
            if r.status_code == 200:
                return r.json()
            time.sleep(5 * (a + 1))
        except Exception:
            time.sleep(5 * (a + 1))
    return None

t0 = time.time(); fails = []
for i, (sym, code) in enumerate(sorted(codes.items()), 1):
    out = os.path.join(S, f"ann_{sym}.pkl")
    if os.path.exists(out):
        continue
    rows, bad = [], False
    for q0 in qs:
        q1 = min(q0 + pd.offsets.QuarterEnd(0), pd.Timestamp("2026-12-13"))
        if q0 > q1:
            break
        page, got, total = 1, 0, None
        while True:
            j = get({"pageno": page, "strCat": "-1", "strPrevDate": q0.strftime("%Y%m%d"), "strScrip": code,
                     "strSearch": "P", "strToDate": q1.strftime("%Y%m%d"), "strType": "C", "subcategory": "-1"})
            if j is None:
                bad = True; break
            t = j.get("Table") or []
            total = (j.get("Table1") or [{}])[0].get("ROWCNT", len(t)) if total is None else total
            rows += [{k: x.get(k) for k in KEEP} for x in t]
            got += len(t); page += 1
            if not t or got >= total or page > 40:
                break
    if bad:
        fails.append(sym)
    pd.DataFrame(rows).to_pickle(out)
    print(f"{i}/{len(codes)} {sym}: {len(rows)} filings | {nreq} requests | {(time.time() - t0) / 60:.0f} min", flush=True)
print("DONE fails:", fails, flush=True)
