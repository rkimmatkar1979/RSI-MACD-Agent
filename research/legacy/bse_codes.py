"""BSE scrip codes for every Nifty 100 + Midcap 150 member since Dec 2021 (one list request)."""
import json, requests, pandas as pd
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/", "Accept": "application/json"}
r = requests.get("https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w",
                 params={"Group": "", "Scripcode": "", "industry": "", "segment": "Equity", "status": "Active"}, headers=H, timeout=60)
lst = pd.DataFrame(r.json())
lst.to_pickle(S + r"\bse\scrip_list.pkl")
print(lst.shape, lst.columns.tolist()[:12])
m = pd.read_csv(S + r"\pit_long.csv", parse_dates=["start", "end"])
m = m[m["end"].isna() | (m["end"] > "2021-12-01")]
syms = sorted(set(m["current_symbol"]))
by_id = {str(s).upper(): str(c) for s, c in zip(lst["scrip_id"], lst["SCRIP_CD"])}
names = dict(zip(m["current_symbol"], m["company"]))
codes, miss = {}, []
for s in syms:
    if s.upper() in by_id:
        codes[s] = by_id[s.upper()]
    else:
        miss.append((s, names.get(s)))
json.dump(codes, open(S + r"\bse\codes.json", "w"))
print("members since Dec 2021:", len(syms), "| matched:", len(codes), "| unmatched:", miss)
