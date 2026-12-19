"""One-time NSE archive download for PRD Phase 2 (owner approved, 15 Dec 2026).
Delivery: MTO file for every trading day Nov 2015 - Sep 2026 (only our stocks' EQ rows kept).
F&O: bhavcopy only on test dates (+ the day 5 sessions earlier); futures OI summed over expiries."""
import io, os, pickle, sys, time, zipfile
import pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
S = __import__("os").path.join(__import__("os").path.expanduser("~"), "SwingEdgeData"); OUT = os.path.join(S, "nse")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept": "*/*"}
P = pickle.load(open(os.path.join(S, "prices_long.pkl"), "rb"))
SYMS = {t.replace(".NS", "") for t in P}
cnt = pd.Series([d for df in P.values() for d in df.index]).value_counts().sort_index()
days = list(cnt[(cnt >= 150) & (cnt.index >= "2015-11-01") & (cnt.index <= "2026-09-04")].index)
r = pd.read_pickle(os.path.join(S, "rank_rows_live2.pkl"))
rd = sorted(r["date"].unique()); pos = {d: i for i, d in enumerate(days)}
fo_days = sorted({d for x in rd if x in pos for d in (x, days[max(pos[x] - 5, 0)])})

def get(url, tries=4):
    for k in range(tries):
        try:
            resp = requests.get(url, headers=H, timeout=40)
            if resp.status_code == 200 and len(resp.content) > 1000:
                return resp.content
            if resp.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None

def mto(d):
    s = d.strftime("%d%m%Y")
    raw = get(f"https://archives.nseindia.com/archives/equities/mto/MTO_{s}.DAT") or get(f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{s}.DAT")
    if raw is None:
        return d, None
    rows = []
    for line in raw.decode("latin-1").splitlines():
        p = line.split(",")
        if len(p) >= 7 and p[0] == "20" and p[2] in SYMS and p[3] in ("EQ", "BE", "BZ"):
            try:
                rows.append((d, p[2], p[3], float(p[4]), float(p[5])))
            except ValueError:
                pass
    return d, rows

def fo(d):
    if d < pd.Timestamp("2024-07-08"):
        raw = get(f"https://archives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{d.strftime('%b').upper()}/fo{d.strftime('%d%b%Y').upper()}bhav.csv.zip")
    else:
        raw = get(f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
    if raw is None:
        return d, None
    z = zipfile.ZipFile(io.BytesIO(raw)); df = pd.read_csv(z.open(z.namelist()[0]))
    if "INSTRUMENT" in df:
        f = df[df["INSTRUMENT"] == "FUTSTK"]; g = f.groupby("SYMBOL")["OPEN_INT"].sum()
    else:
        f = df[df["FinInstrmTp"] == "STF"]; g = f.groupby("TckrSymb")["OpnIntrst"].sum()
    g = g[g.index.isin(SYMS)]
    return d, [(d, s, float(v)) for s, v in g.items()]

def run(name, fn, dlist, cols):
    path = os.path.join(OUT, f"{name}.pkl")
    have = pd.read_pickle(path) if os.path.exists(path) else pd.DataFrame(columns=cols)
    done = set(pd.to_datetime(have["date"]).unique()) if len(have) else set()
    miss_path = os.path.join(OUT, f"{name}_missing.txt")
    todo = [d for d in dlist if d not in done]
    print(f"{name}: {len(todo)} files to fetch ({len(done)} already done)", flush=True)
    parts, missing, n = [have], [], 0
    with ThreadPoolExecutor(4) as ex:
        for d, rows in ex.map(fn, todo):
            n += 1
            if rows is None:
                missing.append(str(d.date()))
            elif rows:
                parts.append(pd.DataFrame(rows, columns=cols))
            if n % 100 == 0 or n == len(todo):
                pd.concat(parts, ignore_index=True).to_pickle(path)
                open(miss_path, "w").write("\n".join(missing))
                print(f"  {name}: {n}/{len(todo)} done, missing so far {len(missing)}", flush=True)
    return path

if __name__ == "__main__":
    which = sys.argv[1:] or ["fo", "deliv"]
    if "fo" in which:
        run("fo_oi", fo, fo_days, ["date", "symbol", "fut_oi"])
    if "deliv" in which:
        run("deliv", mto, days, ["date", "symbol", "series", "qty", "deliv_qty"])
    print("ALL DONE", flush=True)
