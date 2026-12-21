"""Quarterly-results dates (and EPS surprise where Yahoo has it) for every priced index member."""
import pickle, time, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import yfinance as yf

S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData")
tick = sorted(pickle.load(open(S + r"\prices_long.pkl", "rb")))
out, fail = {}, []
for n, t in enumerate(tick, 1):
    for attempt in range(3):
        try:
            d = yf.Ticker(t).get_earnings_dates(limit=100)
            if d is not None and len(d):
                ist = d.index.tz_convert("Asia/Kolkata")
                out[t] = pd.DataFrame({"ts_ist": ist.tz_localize(None),
                                       "surprise": d.get("Surprise(%)"),
                                       "eps": d.get("Reported EPS")}).reset_index(drop=True)
            break
        except Exception as e:
            time.sleep(2 + attempt * 3)
    else:
        fail.append(t)
    if n % 50 == 0:
        print(n, len(out), flush=True)
pickle.dump(out, open(S + r"\earn_dates.pkl", "wb"))
print("got", len(out), "of", len(tick), "failed", len(fail), fail[:20])
cov = pd.Series({t: (x["ts_ist"] < "2016-04-01").any() for t, x in out.items()})
print("companies with dates before Apr 2016:", int(cov.sum()))
print("median results per company:", pd.Series({t: len(x) for t, x in out.items()}).median())
