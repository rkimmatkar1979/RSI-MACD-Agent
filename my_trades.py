"""
💼 My Trades (19 Dec 2026): the stocks the user actually bought, tracked to the app's fixed exit -
sell at +8.5% (the GTT target), review after 90 calendar days (the 63-trading-day window).
Information only: nothing here changes a score, the Shortlist or the exit rule.

status_rows() is plain pandas (tested on its own); render() draws the tab.
"""
import datetime as dt

import pandas as pd
import streamlit as st

import config
import db_handler

TARGET_MULT = 1.085       # same +8.5% GTT target as the Shortlist
REVIEW_DAYS = 90          # calendar days ~ 63 trading days, same as the Shortlist's review date


def _ist_today():
    return pd.Timestamp.now(tz=config.MARKET_TIMEZONE).date()


def status_rows(trades, prices, today=None):
    """
    trades: DataFrame from db_handler.get_my_trades. prices: {ticker: daily OHLC DataFrame}.
    Returns (open_df, closed_df) with one row per trade and plain-number columns.
    Target reached = a day's High at or above buy x 1.085 on any session AFTER the buy date
    (a GTT sell order placed after buying would have filled).
    """
    today = today or _ist_today()
    open_rows, closed_rows = [], []
    for _, t in trades.iterrows():
        buy_d = pd.Timestamp(t["buy_date"]).date()
        buy, qty = float(t["buy_price"]), float(t["qty"])
        target = buy * TARGET_MULT
        review = buy_d + dt.timedelta(days=REVIEW_DAYS)
        base = {"id": t["id"], "ticker": t["ticker"], "buy_date": buy_d, "buy_price": buy, "qty": qty,
                "invested": buy * qty, "target": target, "review_date": review, "note": t.get("note") or ""}
        if pd.notna(t.get("sell_date")) and t.get("sell_date"):
            sell_d, sell = pd.Timestamp(t["sell_date"]).date(), float(t["sell_price"])
            closed_rows.append({**base, "sell_date": sell_d, "sell_price": sell, "pnl": (sell - buy) * qty,
                                "pnl_pct": sell / buy - 1, "days_held": (sell_d - buy_d).days})
            continue
        df = prices.get(t["ticker"])
        now, hit_date, low_since = None, None, None
        if df is not None and not df.empty:
            idx = pd.to_datetime(df.index)
            idx = idx.tz_localize(None) if idx.tz is not None else idx
            d = df.set_axis(idx)
            now = float(d["Close"].iloc[-1])
            after = d[d.index.date > buy_d]
            hits = after[after["High"] >= target]
            hit_date = hits.index[0].date() if len(hits) else None
            low_since = float(after["Low"].min()) if len(after) else None
        days = (today - buy_d).days
        if hit_date is not None:
            status = f"🎯 Target reached {hit_date:%d %b} - your GTT should have sold it; mark it sold"
        elif days > REVIEW_DAYS:
            status = f"⏰ Past its review date ({review:%d %b}) without reaching the target"
        elif now is not None:
            status = f"⏳ Waiting - {max(target / now - 1, 0) * 100:.1f}% to the target, {(review - today).days} days to review"
        else:
            status = "❔ No price right now"
        open_rows.append({**base, "price_now": now, "pnl": None if now is None else (now - buy) * qty,
                          "pnl_pct": None if now is None else now / buy - 1, "days_held": days,
                          "to_target_pct": None if now is None else target / now - 1,
                          "worst_pct": None if low_since is None else low_since / buy - 1,
                          "hit_date": hit_date, "status": status})
    return pd.DataFrame(open_rows), pd.DataFrame(closed_rows)


def _money(x):
    if x is None or pd.isna(x):
        return "—"
    return f"−₹{-x:,.0f}" if x < 0 else f"₹{x:,.0f}"


def _pct(x):
    return "—" if x is None or pd.isna(x) else f"{x * 100:+.1f}%"


def render(user_email, signals_df=None, scan_date=None):
    """The 💼 My Trades tab."""
    from ta_engine import fetch_data
    import news

    st.subheader("💼 My Trades")
    st.caption("Record what you actually bought and follow each one to the app's fixed exit: **sell at +8.5%** "
               "(your GTT target) and **review after 90 days** (about 63 trading days). Information only - it "
               "doesn't change any score. Saved to your login.")

    trades = db_handler.get_my_trades(user_email)

    # ---- add a trade --------------------------------------------------------------------------
    with st.expander("➕ Add a stock you bought", expanded=trades.empty):
        choices = sorted(set(config.SCAN_CANDIDATES) | set(config.GOLD_SILVER_TICKERS))
        default_t = None
        if signals_df is not None and len(signals_df):
            default_t = signals_df["ticker"].iloc[0]
        c1, c2 = st.columns(2)
        with c1:
            ticker = st.selectbox("Stock", choices, index=choices.index(default_t) if default_t in choices else 0,
                                  key="mt_ticker", accept_new_options=True,
                                  help="Pick from the scanned stocks, or type another NSE symbol (e.g. ZOMATO).")
            ticker = ticker.strip().upper()
            if ticker and not ticker.endswith(".NS"):
                ticker += ".NS"
            buy_date = st.date_input("Buy date", value=_ist_today(), max_value=_ist_today(), key="mt_date",
                                     format="DD/MM/YYYY")
        last = None
        try:
            px = fetch_data(ticker)
            last = float(px["Close"].iloc[-1]) if px is not None and not px.empty else None
        except Exception:
            px = None
        with c2:
            price = st.number_input("Buy price (₹ per share)", min_value=0.0, value=round(last or 0.0, 2),
                                    step=0.05, format="%.2f", key=f"mt_price_{ticker}",
                                    help="Defaults to the last close; change it to your actual fill price.")
            qty = st.number_input("Quantity (shares)", min_value=0.0, value=1.0, step=1.0, key="mt_qty")
        note = st.text_input("Note (optional)", key="mt_note", placeholder="e.g. bought on the weak-week banner")
        if last is None:
            st.caption(f"No price found for {ticker} - check the symbol.")
        elif price and qty:
            st.caption(f"Invested ₹{price * qty:,.0f} · target ₹{price * TARGET_MULT:,.2f} (+8.5%) · review on "
                       f"{buy_date + dt.timedelta(days=REVIEW_DAYS):%d %b %Y}")
        if st.button("Add trade", type="primary", key="mt_add", disabled=not (price > 0 and qty > 0 and last)):
            try:
                db_handler.add_my_trade(user_email, ticker, buy_date, price, qty, note)
                st.toast(f"Added {ticker.replace('.NS', '')}", icon="💼")
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't save the trade: {e}")

    if trades.empty:
        st.info("No trades yet. Add the stocks you've bought above to see how far each is from its target.")
        return

    # ---- prices and status --------------------------------------------------------------------
    open_t = trades[trades["sell_date"].isna() | (trades["sell_date"] == "")]
    prices = {}
    for t in open_t["ticker"].unique():
        try:
            prices[t] = fetch_data(t)
        except Exception:
            prices[t] = None
    open_df, closed_df = status_rows(trades, prices)

    # ---- summary ------------------------------------------------------------------------------
    invested = open_df["invested"].sum() if len(open_df) else 0
    open_pnl = open_df["pnl"].dropna().sum() if len(open_df) else 0
    realised = closed_df["pnl"].sum() if len(closed_df) else 0
    m = st.columns(4)
    m[0].metric("Open trades", len(open_df))
    m[1].metric("Money in open trades", _money(invested))
    m[2].metric("Open profit / loss", _money(open_pnl), _pct(open_pnl / invested) if invested else None)
    m[3].metric("Booked profit / loss", _money(realised),
                f"{int((closed_df['pnl'] > 0).sum())} of {len(closed_df)} sold at a profit" if len(closed_df) else None,
                delta_color="off")

    # ---- open trades --------------------------------------------------------------------------
    if len(open_df):
        st.markdown("#### Open trades")
        rank = {}
        if signals_df is not None and len(signals_df):
            for i, r in enumerate(signals_df.itertuples(), 1):
                rank[r.ticker] = (i, float(r.score))
        today = _ist_today()
        rows = []
        for r in open_df.sort_values("buy_date").itertuples():
            meets = news.bse_results_meetings(r.ticker)
            nxt = min((d for d in meets if d >= today), default=None)
            extra = []
            if nxt and (nxt - today).days <= 14:
                extra.append(f"📅 results {nxt:%d %b}")
            if r.ticker in rank:
                extra.append(f"in today's list: #{rank[r.ticker][0]}, Score {rank[r.ticker][1]:.0f}")
            rows.append({
                "Stock": r.ticker.replace(".NS", ""), "Status": r.status,
                "Now ₹": None if r.price_now is None else round(r.price_now, 2),
                "To target %": None if r.to_target_pct is None else round(max(r.to_target_pct, 0) * 100, 1),
                "P/L ₹": None if r.pnl is None else round(r.pnl), "P/L %": None if r.pnl_pct is None else round(r.pnl_pct * 100, 1),
                "Days held": r.days_held, "Review": f"{r.review_date:%d %b %y}",
                "Bought": f"{r.buy_date:%d %b %y}", "Buy ₹": round(r.buy_price, 2), "Qty": r.qty,
                "Target ₹": round(r.target, 2), "Also": " · ".join(extra), "Note": r.note,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
            "Stock": st.column_config.TextColumn(pinned=True),
            "P/L %": st.column_config.NumberColumn(format="%+.1f%%"),
            "To target %": st.column_config.NumberColumn(format="%.1f%%"),
            "P/L ₹": st.column_config.NumberColumn(format="%+d"),
            "Status": st.column_config.TextColumn(width="large"),
        })
        hit = open_df[open_df["hit_date"].notna()]
        if len(hit):
            st.success(f"🎯 {len(hit)} trade{'s' if len(hit) > 1 else ''} reached the +8.5% target: "
                       + ", ".join(t.replace(".NS", "") for t in hit["ticker"])
                       + ". If your GTT order sold it, mark it sold below.")
        late = open_df[(open_df["hit_date"].isna()) & (open_df["days_held"] > REVIEW_DAYS)]
        if len(late):
            st.warning("⏰ Past the 90-day review without reaching the target: "
                       + ", ".join(t.replace(".NS", "") for t in late["ticker"])
                       + ". The app's tested plan closes these at the review date.")

    # ---- mark sold / remove -------------------------------------------------------------------
    with st.expander("✅ Mark a trade sold, or remove one"):
        if len(open_df):
            labels = {r.id: f"{r.ticker.replace('.NS', '')} - bought {r.buy_date:%d %b %y} at ₹{r.buy_price:,.2f} x {r.qty:g}"
                      for r in open_df.itertuples()}
            tid = st.selectbox("Open trade", list(labels), format_func=labels.get, key="mt_sell_pick")
            row = open_df.set_index("id").loc[tid]
            c1, c2 = st.columns(2)
            sell_d = c1.date_input("Sell date", value=row["hit_date"] or _ist_today(), max_value=_ist_today(),
                                   min_value=row["buy_date"], key=f"mt_sell_date_{tid}", format="DD/MM/YYYY")
            sell_p = c2.number_input("Sell price (₹ per share)", min_value=0.0, step=0.05, format="%.2f",
                                     value=round(float(row["target"] if row["hit_date"] else (row["price_now"] or row["buy_price"])), 2),
                                     key=f"mt_sell_price_{tid}")
            if st.button("Mark sold", key="mt_sell_btn", disabled=not sell_p > 0):
                try:
                    db_handler.sell_my_trade(user_email, tid, sell_d, sell_p)
                    st.toast("Marked sold", icon="✅")
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't save: {e}")
        all_labels = {r.id: f"{r.ticker.replace('.NS', '')} - bought {pd.Timestamp(r.buy_date):%d %b %y}"
                      + (" (sold)" if isinstance(r.sell_date, str) and r.sell_date else "")
                      for r in trades.itertuples()}
        st.markdown("---")
        rid = st.selectbox("Remove a trade entered by mistake", list(all_labels), format_func=all_labels.get,
                           key="mt_del_pick")
        sure = st.checkbox("Yes, remove it (this can't be undone)", key="mt_del_sure")
        if st.button("Remove", key="mt_del_btn", disabled=not sure):
            try:
                db_handler.delete_my_trade(user_email, rid)
                st.session_state.pop("mt_del_sure", None)
                st.toast("Removed", icon="🗑️")
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't remove: {e}")

    # ---- sold trades --------------------------------------------------------------------------
    if len(closed_df):
        st.markdown("#### Sold trades")
        c = closed_df.sort_values("sell_date", ascending=False)
        st.dataframe(pd.DataFrame({
            "Stock": c["ticker"].str.replace(".NS", "", regex=False), "Bought": c["buy_date"].map(lambda d: f"{d:%d %b %y}"),
            "Buy ₹": c["buy_price"].round(2), "Sold": c["sell_date"].map(lambda d: f"{d:%d %b %y}"),
            "Sell ₹": c["sell_price"].round(2), "Qty": c["qty"], "P/L ₹": c["pnl"].round(0),
            "P/L %": (c["pnl_pct"] * 100).round(1), "Days held": c["days_held"],
        }), hide_index=True, use_container_width=True, column_config={
            "P/L %": st.column_config.NumberColumn(format="%+.1f%%"),
            "P/L ₹": st.column_config.NumberColumn(format="%+d"),
        })
        wins = closed_df[closed_df["pnl"] > 0]
        st.caption(f"{len(closed_df)} sold: {len(wins)} at a profit, booked {_money(realised)}, average "
                   f"{closed_df['days_held'].mean():.0f} days held (the 10-year test averaged about 35 days of "
                   "money tied up per trade). Brokerage and taxes aren't included.")
