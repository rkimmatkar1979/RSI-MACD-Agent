"""Point-in-time members of Nifty 100 + Midcap 150 since 2015, and their daily prices since mid-2014
(split/bonus adjusted). Reports how many members on each date have prices (coverage)."""
import pickle, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import yfinance as yf

S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
a = pd.read_csv(S + r"\pit_data\broad_intervals_NIFTY100.csv"); a["grp"] = "N100"
b = pd.read_csv(S + r"\pit_data\broad_intervals_NIFTYMIDCAP150.csv"); b["grp"] = "MID150"
m = pd.concat([a, b], ignore_index=True)
m["start"] = pd.to_datetime(m["start"]); m["end"] = pd.to_datetime(m["end"])
m.to_csv(S + r"\pit_long.csv", index=False)

cands = {}
for _, r in m.iterrows():
    cands.setdefault(r["current_symbol"], set()).update({r["current_symbol"], r["symbol_at_entry"]})
print(len(cands), "companies", flush=True)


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


syms = sorted(cands)
got = {}
for i in range(0, len(syms), 50):
    got.update(dl(syms[i:i + 50]))
    print("current symbols", i + 50, len(got), flush=True)
# fall back to the symbol used at entry (renamed / delisted companies)
retry = {c: sorted(cands[c] - {c}) for c in syms if c not in got and len(cands[c]) > 1}
alt = sorted({s for v in retry.values() for s in v})
if alt:
    g2 = dl(alt)
    for c, v in retry.items():
        for s in v:
            if s in g2:
                got[c] = g2[s]; break
prices = {c + ".NS": df for c, df in got.items()}
pickle.dump(prices, open(S + r"\prices_long.pkl", "wb"))
missing = [c for c in syms if c not in got]
print("priced", len(got), "of", len(syms), "| missing", len(missing))

# coverage: share of members on each date with a price that day
rows = []
for d in pd.date_range("2016-04-01", "2026-09-30", freq="6MS"):
    mem = m[(m["start"] <= d) & (m["end"].isna() | (m["end"] > d))]
    have = sum(1 for c in mem["current_symbol"] if c in got and got[c].index[0] <= d <= got[c].index[-1])
    rows.append((d.date(), len(mem), have, round(have / len(mem) * 100, 1)))
print(pd.DataFrame(rows, columns=["date", "members", "priced", "%"]).to_string(index=False))
print("missing sample:", missing[:40])
