        risk_amount=capital*risk_pct/100
        qty=math.floor(risk_amount/risk_per_share) if risk_per_share>0 else 0
        target=entry+2*risk_per_share
        a,b,c=st.columns(3)
        a.metric("Illustrative stop",money(stop))
        b.metric("Illustrative 2R target",money(target))
        c.metric("Position size",f"{qty:,} shares")
        st.caption(f"Estimated capital required: {money(qty*entry)} · Planned risk: {money(qty*risk_per_share)}")
        st.warning("Analytical position-sizing illustration only. Excludes taxes, brokerage, slippage, liquidity and gap risk.")

# 11 Scanner
elif page == "AI Stock Scanner":
    st.caption("Scans a curated starter universe, not every NSE listing. Add symbols separated by commas.")
    raw=st.text_input("NSE symbols","RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,ITC,SBIN,LT")
    rsi_max=st.slider("Maximum RSI",20,80,65)
    above_sma=st.checkbox("Only stocks above SMA50",value=False)
    if st.button("Run stock scan",type="primary"):
        results=[]
        for s in [clean_symbol(x) for x in raw.split(",") if x.strip()]:
            d=history(s,"1y")
            if len(d)<60: continue
            x=indicators(d); z=x.iloc[-1]
            if pd.isna(z.RSI) or pd.isna(z.SMA50): continue
            if z.RSI>rsi_max or (above_sma and z.Close<z.SMA50): continue
            results.append({"Symbol":s.replace(".NS",""),"Close":z.Close,"RSI":z.RSI,
                            "Above SMA50":z.Close>z.SMA50,"MACD bullish":z.MACD>z.MACD_Signal,
                            "1M momentum":z.Close/x.Close.iloc[-22]-1 if len(x)>22 else np.nan})
        if results: st.dataframe(pd.DataFrame(results).sort_values("1M momentum",ascending=False),use_container_width=True,hide_index=True)
        else: st.info("No stocks matched, or provider data was unavailable.")

# 12 Watchlist
elif page == "Watchlist & Alerts":
    st.subheader("Manage watchlist")
    symbol=clean_symbol(st.text_input("Add NSE symbol","RELIANCE"))
    if st.button("Add stock"): add_watch(symbol); st.success("Saved.")
    wl=get_watchlist()
    if wl:
        for s in wl:
            c1,c2,c3=st.columns([2,2,1])
            d=history(s,"5d")
            c1.write(s)
            c2.write(money(d.Close.iloc[-1]) if not d.empty else "Data unavailable")
            if c3.button("Remove",key="rm_"+s): remove_watch(s); st.rerun()
    else: st.info("Your watchlist is empty.")
    st.divider()
    st.subheader("Price alerts")
    with st.form("alert_form"):
        a_symbol=clean_symbol(st.text_input("Alert symbol","RELIANCE"))
        condition=st.selectbox("Condition",["Above","Below"])
        target=st.number_input("Target price (₹)",min_value=0.01,value=1000.0)
        submit=st.form_submit_button("Create alert")
        if submit: add_alert(a_symbol,condition,target); st.success("Alert saved.")
    with db() as c:
        alerts=pd.read_sql_query("SELECT id,symbol,condition,target,active,created_at FROM alerts ORDER BY id DESC",c)
    if not alerts.empty:
        for _,a in alerts.iterrows():
            d=history(a.symbol,"5d")
            price=float(d.Close.iloc[-1]) if not d.empty else np.nan
            triggered=(price>=a.target if a.condition=="Above" else price<=a.target) if np.isfinite(price) else False
            st.write(f"**{a.symbol}** {a.condition.lower()} ₹{a.target:,.2f} · Current: {money(price)} · {'TRIGGERED' if triggered else 'Not triggered'}")
    st.caption("Alerts are evaluated only when someone opens or refreshes this public app. No background monitoring or push notifications.")

# 13 News
elif page == "News & Sentiment":
    symbol=st.text_input("Company or ticker search","Reliance Industries")
    if st.button("Fetch news"):
        query=(symbol+" India stock").replace(" ","+")
        url=f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        feed=feedparser.parse(url)
        positive={"growth","profit","surge","rise","upgrade","record","strong","gain","expansion","wins"}
        negative={"loss","fall","drop","decline","fraud","probe","weak","downgrade","crash","debt"}
        if not feed.entries: st.info("No news results returned.")
        for entry in feed.entries[:20]:
            title=entry.get("title","")
            words=set(title.lower().split())
            p=len(words&positive); n=len(words&negative)
            label="Positive" if p>n else "Negative" if n>p else "Neutral"
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(f"{entry.get('source',{}).get('title','News source')} · {entry.get('published','Publication time unavailable')} · Rule-based headline sentiment: {label}")
                st.markdown(f"[Read article]({entry.get('link','#')})")
    st.caption("Headlines are retrieved from Google News RSS. Sentiment is a simple keyword heuristic, not an AI assessment.")

# 14 Settings
elif page == "Settings":
    st.subheader("Application settings")
    st.write("Deployment mode: Public, read-only research application")
    st.write("Market data provider: Yahoo Finance through yfinance")
    st.write("Database: SQLite")
    st.warning("This public version does not store or use your Kotak Neo credentials. Do not add personal brokerage credentials to shared Streamlit secrets.")
    st.markdown("**Data and security**")
    st.write("- No API keys are required for the basic public market-data path.")
    st.write("- Market data can be delayed, incomplete, rate-limited or unavailable.")
    st.write("- SQLite on Streamlit Community Cloud is ephemeral; saved watchlists and alerts may be lost on restart/redeploy.")
    st.write("- Public visitors share the app process and its local database. Do not store private financial or personal information here.")
    if st.button("Clear cached market data"):
        st.cache_data.clear()
        st.success("Cached market data cleared.")

st.divider()
st.markdown("<div style='text-align:center;color:#93A4B8;font-size:11px'>STOCKVISION AI · Public read-only research terminal · Not investment advice</div>",unsafe_allow_html=True)
