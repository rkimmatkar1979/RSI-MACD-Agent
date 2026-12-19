"""Nifty 500 members that are NOT in my Nifty 100 + Midcap 150 on a date ('extras'): prices + results dates."""
import pickle, time, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import yfinance as yf
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
n = pd.read_csv(S + r"\pit_data\broad_intervals_NIFTY500.csv", parse_dates=["start", "end"])
mine = pd.read_csv(S + r"\pit_long.csv", parse_dates=["start", "end"])
have = pickle.load(open(S + r"\prices_long.pkl", "rb"))
cands = {}
for _, r in n.iterrows():
    cands.setdefault(r["current_symbol"], set()).update({r["current_symbol"], r["symbol_at_entry"]})
need = sorted(c for c in cands if c + ".NS" not in have)
print(len(need), "companies to download", flush=True)

def dl(syms):
    raw = yf.download([s + ".NS" for s in syms], start="2014-06-01", end="2026-12-10", interval="1d",
                      group_by="ticker", auto_adjust=True, progress=False, threads=True)
    out = {}
    for s in syms:
        try:
            df = raw[s + ".NS"][["Open", "High", "Low", "Close", "Volume"]].dropna(how="any")
        except KeyError:
            continue
        if len(df) > 60:
            df.index = pd.to_datetime(df.index).tz_localize(None)
            out[s] = df
    return out

got = {}
for i in range(0, len(need), 50):
    got.update(dl(need[i:i + 50]))
retry = {c: sorted(cands[c] - {c}) for c in need if c not in got and len(cands[c]) > 1}
alt = sorted({s for v in retry.values() for s in v})
if alt:
    g2 = dl(alt)
    for c, v in retry.items():
        for s in v:
            if s in g2:
                got[c] = g2[s]; break
prices = {**{c + ".NS": df for c, df in got.items()}, **have}
pickle.dump(prices, open(S + r"\prices_500.pkl", "wb"))
print("priced", len(got), "of", len(need), flush=True)
for d in pd.date_range("2016-06-01", "2026-06-01", freq="2YS"):
    a = n[(n.start <= d) & (n.end.isna() | (n.end > d))]
    b = set(mine[(mine.start <= d) & (mine.end.isna() | (mine.end > d))].current_symbol)
    ex = [c for c in a.current_symbol if c not in b]
    ok = sum(1 for c in ex if c + ".NS" in prices and prices[c + ".NS"].index[0] <= d <= prices[c + ".NS"].index[-1])
    print(d.date(), "extras", len(ex), "priced", ok, flush=True)

E = pickle.load(open(S + r"\earn_dates.pkl", "rb"))
for k, t in enumerate(sorted(c + ".NS" for c in got), 1):
    for attempt in range(3):
        try:
            x = yf.Ticker(t).get_earnings_dates(limit=100)
            if x is not None and len(x):
                E[t] = pd.DataFrame({"ts_ist": x.index.tz_convert("Asia/Kolkata").tz_localize(None),
                                     "surprise": x.get("Surprise(%)"), "eps": x.get("Reported EPS")}).reset_index(drop=True)
            break
        except Exception:
            time.sleep(2 + attempt * 3)
    if k % 100 == 0:
        print("results dates", k, flush=True)
pickle.dump(E, open(S + r"\earn_dates_500.pkl", "wb"))
print("results dates for extras:", sum(1 for c in got if c + ".NS" in E), "of", len(got))
