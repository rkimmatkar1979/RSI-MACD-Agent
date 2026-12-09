"""
Mutual fund portfolio analyzer for the Portfolio Analyzer tab: the person
enters what they hold, and this works out how their money is spread, which
holdings lag their category, and where the next rupee should go.

Rule-based and explainable - the AI write-up in the tab only explains this
plan in words, it doesn't make the plan. Kept free of Streamlit so it can be
tested on its own.

Money is grouped into five "buckets" (several fund categories can share one):

    Liquid (safety)   - Liquid funds: emergency money / short-term parking
    Large cap (core)  - Large Cap and Nifty 50 Index funds
    Flexi / ELSS      - Flexi Cap and ELSS (both invest across company sizes)
    Mid cap           - Mid Cap funds
    Small cap         - Small Cap funds
"""

import pandas as pd

import config

BUCKETS = ["Liquid (safety)", "Large cap (core)", "Flexi / ELSS", "Mid cap", "Small cap"]
# Funds that invest across company sizes (and the hybrids, which mix large
# companies with some debt) count towards the nearest part of the mix.
CATEGORY_BUCKET = {
    "Liquid": "Liquid (safety)",
    "Large Cap": "Large cap (core)",
    "Index (Nifty 50)": "Large cap (core)",
    "Aggressive Hybrid": "Large cap (core)",
    "Balanced Advantage": "Large cap (core)",
    "Flexi Cap": "Flexi / ELSS",
    "Multi Cap": "Flexi / ELSS",
    "Large & Mid Cap": "Flexi / ELSS",
    "Focused": "Flexi / ELSS",
    "Value / Contra": "Flexi / ELSS",
    "ELSS (Tax Saver)": "Flexi / ELSS",
    "Mid Cap": "Mid cap",
    "Small Cap": "Small cap",
}
# Where new money for a bucket can go, in order of preference when tied.
BUCKET_CATEGORIES = {
    "Liquid (safety)": ["Liquid"],
    "Large cap (core)": ["Index (Nifty 50)", "Large Cap"],
    "Flexi / ELSS": ["Flexi Cap"],
    "Mid cap": ["Mid Cap"],
    "Small cap": ["Small Cap"],
}

# Target split (% of the whole portfolio) for money kept 3+ years.
RISK_PROFILES = {
    "Safe": {"Liquid (safety)": 20, "Large cap (core)": 45, "Flexi / ELSS": 25, "Mid cap": 10, "Small cap": 0},
    "Balanced": {"Liquid (safety)": 10, "Large cap (core)": 35, "Flexi / ELSS": 25, "Mid cap": 18, "Small cap": 12},
    "Aggressive": {"Liquid (safety)": 5, "Large cap (core)": 25, "Flexi / ELSS": 25, "Mid cap": 25, "Small cap": 20},
}
# Shorter goals override the risk profile: equity can fall 20-30% in a bad
# year and needs time to recover.
SHORT_HORIZON_TARGETS = {
    1: {"Liquid (safety)": 100, "Large cap (core)": 0, "Flexi / ELSS": 0, "Mid cap": 0, "Small cap": 0},
    3: {"Liquid (safety)": 50, "Large cap (core)": 35, "Flexi / ELSS": 15, "Mid cap": 0, "Small cap": 0},
}

LAG_GAP_PCT = 2.0         # yearly return this far behind the category's best ...
EXPENSIVE_GAP_PCT = 0.30  # ... or expense ratio this far above the cheapest = flag
CONCENTRATION_PCT = 40    # one fund holding more than this % of everything
MAX_FUNDS_PER_BUCKET = 2  # more than this many funds in one bucket = overlap
DRIFT_PCT = 5             # bucket this far from target = worth fixing
MIN_PIECE = 500           # smallest SIP / purchase most funds accept
# Only established funds are recommended or used as the "best in category"
# yardstick: a long enough record (5 years where the category has enough
# such funds, else 3) and a decent size. Brand-new or tiny funds can top a
# short return table by luck.
MIN_SIZE_CR = 1000            # ₹ crore, equity and hybrid funds
MIN_SIZE_CR_LIQUID = 5000     # ₹ crore, liquid funds
MIN_FUNDS_WITH_5Y = 5

OTHER_PREFIX = "Other "   # e.g. "Other Mid Cap fund" for funds not in our list


def fund_options():
    """Labels for the holdings picker: every fund in AMFI's list (A-Z), plus an "Other <category> fund" per category."""
    import mutual_funds
    opts = {}
    universe = mutual_funds.load_universe()
    for cat in mutual_funds.categories():
        for f in universe.get(cat, []):
            opts[f"{f['name']} · {cat}"] = (cat, f["code"])
    opts = dict(sorted(opts.items(), key=lambda kv: kv[0].lower()))
    for cat in mutual_funds.categories():
        opts[f"{OTHER_PREFIX}{cat} fund"] = (cat, None)
    return opts


def needed_categories(holdings, tax_saving=False):
    """Categories whose fund data analyze() needs: those held, plus where new money can go."""
    opts = fund_options()
    cats = {opts[h["label"]][0] for h in holdings if h.get("label") in opts}
    for b in BUCKETS:
        cats.update(BUCKET_CATEGORIES[b])
    if tax_saving:
        cats.add("ELSS (Tax Saver)")
    return sorted(cats)


def target_split(profile, horizon_years):
    for limit in sorted(SHORT_HORIZON_TARGETS):
        if horizon_years < limit:
            return dict(SHORT_HORIZON_TARGETS[limit]), f"goal under {limit} year{'s' if limit > 1 else ''}"
    return dict(RISK_PROFILES[profile]), f"{profile.lower()} mix for 3+ years"


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def _category_stats(cat_df, category):
    """
    Per-fund yearly return / expense ratio / size, plus the category's best
    return and lowest expense ratio among established funds. Every fund in a
    category is judged on the same period: 5-year average where at least
    MIN_FUNDS_WITH_5Y big funds have one, else 3-year; liquid funds 1-year.
    """
    is_liquid = category == config.LIQUID_CATEGORY
    min_size = MIN_SIZE_CR_LIQUID if is_liquid else MIN_SIZE_CR
    if is_liquid:
        label = "1Y"
    else:
        big = cat_df[pd.to_numeric(cat_df.get("Size ₹ Cr"), errors="coerce") >= min_size] if "Size ₹ Cr" in cat_df else cat_df
        label = "5Y CAGR" if pd.to_numeric(big.get("5Y CAGR"), errors="coerce").notna().sum() >= MIN_FUNDS_WITH_5Y else "3Y CAGR"
    rows = {}
    for _, r in cat_df.iterrows():
        ret, size = _num(r.get(label)), _num(r.get("Size ₹ Cr"))
        rows[r["_code"]] = {"name": r["Fund"], "ret": ret, "ret_label": label, "size": size,
                            "er": _num(r.get("Expense ratio %")), "exit_load": r.get("Exit load"),
                            "fund": r["_fund"],
                            "established": ret is not None and size is not None and size >= min_size}
    est = [v for v in rows.values() if v["established"]]
    rets = [v["ret"] for v in est]
    ers = [v["er"] for v in est if v["er"] is not None]
    return rows, (max(rets) if rets else None), (min(ers) if ers else None)


def _best_in_bucket(bucket, stats, tax_saving):
    """Best listed fund for new money in a bucket: highest long-run yearly return, then lowest cost."""
    cats = list(BUCKET_CATEGORIES[bucket])
    if bucket == "Flexi / ELSS" and tax_saving:
        cats = ["ELSS (Tax Saver)"] + cats
    best = None
    for cat in cats:
        if cat not in stats:
            continue
        rows, _, _ = stats[cat]
        for code, v in rows.items():
            if not v["established"]:
                continue
            key = (v["ret"], -(v["er"] or 9))
            if tax_saving and cat == "ELSS (Tax Saver)":
                key = (key[0] + 100, key[1])  # tax saving asked for: any ELSS first
            if best is None or key > best[0]:
                best = (key, cat, code, v)
    return None if best is None else {"category": best[1], "code": best[2], **best[3]}


def analyze(holdings, category_frames, profile="Balanced", horizon_years=5,
            new_money=0.0, sip=True, tax_saving=False):
    """
    holdings: list of {"label": <fund_options() key>, "value": current value ₹}.
    category_frames: {category: mutual_funds.load_category(category)} for every category.
    new_money: the next amount to invest (monthly SIP amount if sip, else one-time).

    Returns a dict with: total, holdings (per-fund rows with checks), buckets
    (current vs target), stats (weighted cost/return), plan (where new money
    goes), actions (plain-language course of action), target_note.
    """
    options = fund_options()
    tax_saving = tax_saving and horizon_years >= 3  # ELSS locks money for 3 years
    stats = {cat: _category_stats(df, cat) for cat, df in category_frames.items() if not df.empty}
    target, target_note = target_split(profile, horizon_years)

    rows = []
    for h in holdings:
        label, value = h.get("label"), float(h.get("value") or 0)
        if label not in options or value <= 0:
            continue
        cat, code = options[label]
        crow = {"Fund": label.split(" · ")[0], "Category": cat, "Bucket": CATEGORY_BUCKET[cat],
                "Value ₹": value, "_code": code, "flags": [], "note": None, "_established": False}
        if code is not None and cat in stats:
            frows, best_ret, min_er = stats[cat]
            v = frows.get(code, {})
            crow.update({"Yearly return %": v.get("ret"), "Return basis": v.get("ret_label"),
                         "Best in category %": best_ret, "Expense ratio %": v.get("er"),
                         "Cheapest in category %": min_er, "Exit load": v.get("exit_load"),
                         "_established": bool(v.get("established"))})
            if v and v.get("ret") is None:
                crow["note"] = f"too new to judge - under {v['ret_label'][0]} years of history"
            elif v and not v.get("established"):
                crow["note"] = "small fund (under ₹" + (f"{MIN_SIZE_CR_LIQUID:,}" if cat == config.LIQUID_CATEGORY
                                                        else f"{MIN_SIZE_CR:,}") + " Cr) - judged, but not used as a pick"
            if v.get("ret") is not None and best_ret is not None and best_ret - v["ret"] >= LAG_GAP_PCT:
                crow["flags"].append(f"lagging: {best_ret - v['ret']:.1f}% a year behind the best "
                                     f"{cat} fund ({v['ret_label']})")
            if v.get("er") is not None and min_er is not None and v["er"] - min_er >= EXPENSIVE_GAP_PCT:
                crow["flags"].append(f"costly: expense ratio {v['er']:.2f}% vs {min_er:.2f}% for the cheapest")
        rows.append(crow)

    # Same fund entered twice -> merge.
    merged = {}
    for r in rows:
        key = (r["Fund"], r["Category"])
        if key in merged:
            merged[key]["Value ₹"] += r["Value ₹"]
        else:
            merged[key] = r
    rows = list(merged.values())

    total = sum(r["Value ₹"] for r in rows)
    for r in rows:
        r["Share %"] = r["Value ₹"] / total * 100 if total else 0

    # --- buckets: now vs target ---------------------------------------------
    now = {b: sum(r["Value ₹"] for r in rows if r["Bucket"] == b) for b in BUCKETS}
    buckets = []
    for b in BUCKETS:
        cur_pct = now[b] / total * 100 if total else 0
        buckets.append({"Bucket": b, "Now ₹": now[b], "Now %": cur_pct, "Target %": target[b],
                        "Gap %": cur_pct - target[b],
                        "Funds": sum(1 for r in rows if r["Bucket"] == b)})

    # --- weighted stats -------------------------------------------------------
    def wavg(key):
        pairs = [(r[key], r["Value ₹"]) for r in rows if r.get(key) is not None]
        w = sum(v for _, v in pairs)
        return sum(x * v for x, v in pairs) / w if w else None

    equity_rows = [r for r in rows if r["Bucket"] != "Liquid (safety)"]
    st = {"Funds held": len(rows), "Weighted expense ratio %": wavg("Expense ratio %"),
          "Weighted yearly return %": wavg("Yearly return %"),
          "Yearly cost ₹": sum(r["Value ₹"] * r["Expense ratio %"] / 100 for r in rows
                               if r.get("Expense ratio %") is not None),
          "Equity %": sum(r["Value ₹"] for r in equity_rows) / total * 100 if total else 0}

    # --- where the next money goes ---------------------------------------------
    plan = []
    if new_money > 0:
        base_total = total + new_money  # SIP: steer this month's money the same way
        short = {b: max(target[b] / 100 * base_total - now[b], 0) for b in BUCKETS}
        s = sum(short.values())
        split = {b: (new_money * short[b] / s if s else new_money * target[b] / 100) for b in BUCKETS}
        # Drop pieces too small to invest, hand them to the biggest piece.
        small = [b for b in BUCKETS if 0 < split[b] < MIN_PIECE]
        for b in small:
            split[b] = 0
        leftover = new_money - sum(split.values())
        if leftover > 0:
            top = max(BUCKETS, key=lambda b: (split[b], target[b]))
            split[top] += leftover
        for b in BUCKETS:
            amt = round(split[b] / 100) * 100
            if amt <= 0:
                continue
            # Prefer a fund already held in this bucket that isn't flagged (fewer funds to track).
            held_ok = [r for r in rows if r["Bucket"] == b and r["_established"] and not r["flags"]
                       and r["Category"] in BUCKET_CATEGORIES[b] + (["ELSS (Tax Saver)"] if tax_saving else [])]
            if held_ok:
                pick = max(held_ok, key=lambda r: (r.get("Yearly return %") or 0))
                plan.append({"Bucket": b, "Amount ₹": amt, "Fund": pick["Fund"], "Category": pick["Category"],
                             "Why": "a fund you already hold that's doing fine - fewer funds to track"})
            else:
                best = _best_in_bucket(b, stats, tax_saving)
                if best is None:
                    continue
                why = (f"best {best['category']} fund on our list: {best['ret']:.1f}% a year "
                       f"({best['ret_label']}), expense ratio "
                       + (f"{best['er']:.2f}%" if best["er"] is not None else "n/a"))
                plan.append({"Bucket": b, "Amount ₹": amt, "Fund": best["name"], "Category": best["category"],
                             "Why": why})
        diff = new_money - sum(p["Amount ₹"] for p in plan)
        if plan and diff:
            plan[0]["Amount ₹"] += diff  # rounding remainder

    # --- course of action -------------------------------------------------------
    actions = []
    cushion = False
    if total == 0:
        actions.append("Start with the plan below - it builds the target mix from scratch.")
    if target["Liquid (safety)"] and now["Liquid (safety)"] / (total or 1) * 100 < target["Liquid (safety)"] - DRIFT_PCT:
        cushion = True
        actions.append("Build a safety cushion first: keep a few months of expenses in a liquid fund "
                       "before taking more equity risk.")
    for b in buckets:
        if total and b["Gap %"] >= DRIFT_PCT:
            actions.append(f"**{b['Bucket']}** is {b['Now %']:.0f}% of your money vs a {b['Target %']}% target - "
                           "pause new money there and let the other parts catch up (no need to sell).")
        elif total and b["Gap %"] <= -DRIFT_PCT and b["Target %"] > 0 and not (
                cushion and b["Bucket"] == "Liquid (safety)"):
            actions.append(f"**{b['Bucket']}** is only {b['Now %']:.0f}% vs a {b['Target %']}% target - "
                           "direct more of your next investments here.")
        if b["Funds"] > MAX_FUNDS_PER_BUCKET:
            actions.append(f"You hold {b['Funds']} funds in **{b['Bucket']}** - they own mostly the same "
                           "companies. Keep the best one or two and send new money only there.")
    for r in rows:
        if r["Share %"] > CONCENTRATION_PCT and len(rows) > 1:
            actions.append(f"**{r['Fund']}** is {r['Share %']:.0f}% of everything - a lot riding on one "
                           "fund manager. Spread new money to other parts.")
    # Weak funds: one line per category, listing each fund's problem.
    for cat in dict.fromkeys(r["Category"] for r in rows if r["flags"]):
        weak = [r for r in rows if r["Category"] == cat and r["flags"]]
        names = {r["Fund"] for r in weak}
        best = _best_in_bucket(CATEGORY_BUCKET[cat], stats, False)
        alt = f" Better home for new money: **{best['name']}**." if best and best["name"] not in names else ""
        loads = "; ".join(dict.fromkeys(r.get("Exit load") or "n/a" for r in weak))
        actions.append(
            f"Weak {cat} fund{'s' if len(weak) > 1 else ''}: "
            + "; ".join(f"**{r['Fund']}** ({', '.join(r['flags'])})" for r in weak)
            + f".{alt} Stop new SIPs in {'these' if len(weak) > 1 else 'it'} first. Move existing money only "
              f"after the exit-load period (exit load: {loads}) and after checking the tax on gains."
        )
    if any(r["Category"] == "ELSS (Tax Saver)" for r in rows):
        actions.append("ELSS money is locked for 3 years from each purchase - count it as long-term only.")
    if horizon_years < 3 and st["Equity %"] > 50:
        actions.append(f"Your goal is under 3 years but {st['Equity %']:.0f}% is in equity funds, which can "
                       "drop 20-30% in a bad year. Move towards liquid funds as the goal gets close.")
    if not actions:
        actions.append("Your mix is close to the target and no fund stands out as weak - keep investing as planned.")

    return {"total": total, "holdings": rows, "buckets": buckets, "stats": st, "plan": plan,
            "actions": actions, "target_note": target_note, "target": target}


def summary_text(res, profile, horizon_years, new_money, sip, tax_saving):
    """Plain-text summary of the analysis, for the AI write-up prompt."""
    lines = [f"Risk profile: {profile}; goal in {horizon_years} years; target mix: {res['target_note']}; "
             f"wants tax saving (80C): {'yes' if tax_saving else 'no'}.",
             f"Portfolio value: Rs {res['total']:,.0f} in {res['stats']['Funds held']} funds; "
             f"equity share {res['stats']['Equity %']:.0f}%.",
             "Holdings:"]
    for r in res["holdings"]:
        ret = f"{r['Yearly return %']:.1f}%/yr ({r['Return basis']})" if r.get("Yearly return %") is not None else "n/a"
        er = f"{r['Expense ratio %']:.2f}%" if r.get("Expense ratio %") is not None else "n/a"
        lines.append(f"- {r['Fund']} [{r['Category']}]: Rs {r['Value ₹']:,.0f} ({r['Share %']:.0f}%), "
                     f"return {ret}, expense ratio {er}" + (f"; flags: {'; '.join(r['flags'])}" if r["flags"] else ""))
    lines.append("Mix now vs target:")
    for b in res["buckets"]:
        lines.append(f"- {b['Bucket']}: {b['Now %']:.0f}% now vs {b['Target %']}% target")
    if res["plan"]:
        lines.append(f"Plan for the next {'monthly SIP' if sip else 'one-time investment'} of Rs {new_money:,.0f}:")
        for p in res["plan"]:
            lines.append(f"- Rs {p['Amount ₹']:,.0f} -> {p['Fund']} ({p['Bucket']}): {p['Why']}")
    lines.append("Course of action (rule-based):")
    lines += [f"- {a.replace('**', '')}" for a in res["actions"]]
    return "\n".join(lines)
