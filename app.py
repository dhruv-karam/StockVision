import io
import math
import sqlite3
import warnings
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import feedparser

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# STOCKVISION AI — public, read-only Indian equity research app
# ============================================================
st.set_page_config(page_title="STOCKVISION AI", page_icon="📈", layout="wide")
DB = "stockvision.db"
INDICES = {
    "NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT", "SENSEX": "^BSESN",
    "NIFTY MIDCAP 100": "^CNX".replace("^CNX", "^CNX"),
}
DEFAULT_SYMBOLS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
                   "INFY.NS", "ITC.NS", "SBIN.NS", "LT.NS", "BHARTIARTL.NS",
                   "TATAMOTORS.NS", "AXISBANK.NS", "HINDUNILVR.NS"]

# ---------- theme ----------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"
dark = st.session_state.theme == "Dark"
BG = "#0B1220" if dark else "#F4F7FB"
PANEL = "#111C2E" if dark else "#FFFFFF"
FG = "#E5EDF7" if dark else "#182235"
MUTED = "#93A4B8" if dark else "#64748B"
ACCENT = "#38BDF8" if dark else "#087EBD"
GRID = "#263449" if dark else "#DCE4EE"
st.markdown(f"""
<style>
.stApp{{background:{BG};color:{FG}}}
[data-testid="stSidebar"]{{background:{PANEL};border-right:1px solid {GRID}}}
.block-container{{max-width:1550px;padding-top:1.4rem}}
h1,h2,h3,p,label{{color:{FG}}}
.brand{{font-size:25px;font-weight:850;letter-spacing:1px;color:{ACCENT}}}
.subbrand{{font-size:10px;letter-spacing:3px;color:{MUTED}}}
.metricbox{{background:{PANEL};border:1px solid {GRID};border-radius:12px;padding:15px;min-height:105px}}
.metriclabel{{color:{MUTED};font-size:12px}}
.metricvalue{{color:{FG};font-size:23px;font-weight:800;margin-top:7px}}
.metricsub{{color:{MUTED};font-size:11px;margin-top:4px}}
.smallmuted{{color:{MUTED};font-size:12px}}
div[data-testid="stMetric"]{{background:{PANEL};border:1px solid {GRID};padding:12px;border-radius:10px}}
.stButton>button{{border-radius:8px}}
</style>
""", unsafe_allow_html=True)

# ---------- persistence ----------
def db():
    return sqlite3.connect(DB, check_same_thread=False)

def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS watchlist(
            symbol TEXT PRIMARY KEY, added_at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS alerts(
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
            condition TEXT NOT NULL, target REAL NOT NULL, active INTEGER DEFAULT 1,
            created_at TEXT NOT NULL)""")
init_db()

def get_watchlist():
    with db() as c:
        return [r[0] for r in c.execute("SELECT symbol FROM watchlist ORDER BY symbol").fetchall()]

def add_watch(symbol):
    with db() as c:
        c.execute("INSERT OR IGNORE INTO watchlist VALUES (?,?)",
                  (symbol, datetime.now().isoformat(timespec="seconds")))

def remove_watch(symbol):
    with db() as c:
        c.execute("DELETE FROM watchlist WHERE symbol=?", (symbol,))

def add_alert(symbol, condition, target):
    with db() as c:
        c.execute("INSERT INTO alerts(symbol,condition,target,created_at) VALUES(?,?,?,?)",
                  (symbol, condition, float(target), datetime.now().isoformat(timespec="seconds")))

# ---------- market data ----------
@st.cache_data(ttl=300, show_spinner=False)
def history(symbol, period="2y", interval="1d"):
    try:
        df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.rename(columns={x: x.title() for x in df.columns})
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def ticker_info(symbol):
    try:
        return yf.Ticker(symbol).info or {}
    except Exception:
        return {}

def clean_symbol(s):
    s = s.strip().upper()
    if not s:
        return ""
    return s if "." in s or s.startswith("^") else s + ".NS"

def fmt_num(x, digits=2):
    try:
        if x is None or pd.isna(x) or not np.isfinite(float(x)): return "—"
        return f"{float(x):,.{digits}f}"
    except Exception:
        return "—"

def money(x, currency="₹"):
    try:
        if x is None or pd.isna(x) or not np.isfinite(float(x)): return "—"
        return f"{currency}{float(x):,.2f}"
    except Exception:
        return "—"

def metric_card(label, value, note=""):
    st.markdown(f"""<div class="metricbox"><div class="metriclabel">{label}</div>
    <div class="metricvalue">{value}</div><div class="metricsub">{note}</div></div>""",
    unsafe_allow_html=True)

# ---------- analytics ----------
def indicators(df):
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["SMA20"] = c.rolling(20).mean()
    d["SMA50"] = c.rolling(50).mean()
    d["SMA200"] = c.rolling(200).mean()
    d["EMA12"] = c.ewm(span=12, adjust=False).mean()
    d["EMA26"] = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = d["EMA12"] - d["EMA26"]
    d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    d["BB_Upper"] = mid + 2 * std
    d["BB_Lower"] = mid - 2 * std
    prev = c.shift(1)
    tr = pd.concat([(h-l), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    typical = (h+l+c)/3
    d["VWAP"] = (typical*v).rolling(20).sum() / v.rolling(20).sum().replace(0,np.nan)
    return d

def risk_metrics(df):
    r = df["Close"].pct_change().dropna()
    if len(r) < 3: return {}
    wealth = (1+r).cumprod()
    dd = wealth / wealth.cummax() - 1
    downside = r[r < 0]
    vol = r.std() * np.sqrt(252)
    return {
        "Annualized volatility": vol,
        "Maximum drawdown": dd.min(),
        "Sharpe (rf=0)": (r.mean()*252)/(r.std()*np.sqrt(252)) if r.std() else np.nan,
        "Sortino (rf=0)": (r.mean()*252)/(downside.std()*np.sqrt(252)) if len(downside)>1 and downside.std() else np.nan,
        "Historical VaR 95% (daily)": r.quantile(.05),
        "Annualized return": wealth.iloc[-1]**(252/len(r))-1 if wealth.iloc[-1]>0 else np.nan,
    }

def feature_frame(df):
    d = indicators(df)
    close = d["Close"]
    for lag in [1,2,3,5,10,20]:
        d[f"ret_{lag}"] = close.pct_change(lag)
    d["volatility20"] = close.pct_change().rolling(20).std()
    d["volume_change"] = d["Volume"].pct_change().replace([np.inf,-np.inf],np.nan)
    d["price_sma20"] = close/d["SMA20"]-1
    d["price_sma50"] = close/d["SMA50"]-1
    d["rsi_feature"] = d["RSI"]/100
    d["macd_feature"] = d["MACD"]/close
    return d.replace([np.inf,-np.inf],np.nan)

def train_forecast(df, horizon, model_name="Random Forest"):
    d = feature_frame(df)
    features = ["ret_1","ret_2","ret_3","ret_5","ret_10","ret_20",
                "volatility20","volume_change","price_sma20","price_sma50",
                "rsi_feature","macd_feature"]
    d["target"] = d["Close"].shift(-horizon)/d["Close"]-1
    train = d.dropna(subset=features+["target"])
    if len(train) < 120:
        raise ValueError("At least 120 usable historical observations are required.")
    split = int(len(train)*.8)
    Xtr, Xte = train[features].iloc[:split], train[features].iloc[split:]
    ytr, yte = train["target"].iloc[:split], train["target"].iloc[split:]
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=250,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=-1),
        "Ridge": make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=10)),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=2,random_state=42),
    }
    model = models[model_name]
    model.fit(Xtr,ytr)
    pred = model.predict(Xte)
    # Evaluate against the zero-return baseline on the same held-out chronological sample.
    mae = mean_absolute_error(yte,pred)
    rmse = np.sqrt(mean_squared_error(yte,pred))
    base_mae = mean_absolute_error(yte,np.zeros(len(yte)))
    direction = np.mean(np.sign(pred)==np.sign(yte))
    last = d.dropna(subset=features).iloc[-1]
    forecast_return = float(model.predict(pd.DataFrame([last[features]],columns=features))[0])
    current = float(df["Close"].iloc[-1])
    predicted = current*(1+forecast_return)
    # Empirical held-out residual quantiles, not a calibrated confidence interval.
    residual = yte.to_numpy()-pred
    qlo,qhi = np.quantile(residual,[.1,.9]) if len(residual)>10 else (-np.nan,np.nan)
    return {
        "price": predicted, "return": forecast_return, "current": current,
        "low": current*(1+forecast_return+qlo) if np.isfinite(qlo) else np.nan,
        "high": current*(1+forecast_return+qhi) if np.isfinite(qhi) else np.nan,
        "mae": mae, "rmse": rmse, "baseline_mae": base_mae,
        "direction": direction, "model": model, "features": features,
        "feature_importance": getattr(model,"feature_importances_",None),
        "test_dates": yte.index, "actual": yte, "predicted_returns": pred,
        "n_train": len(Xtr), "n_test": len(Xte),
    }

# ---------- chart helpers ----------
def price_chart(df, title, show_smas=True):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index,open=df["Open"],high=df["High"],
        low=df["Low"],close=df["Close"],name="Price"))
    if show_smas:
        for col in ["SMA20","SMA50","SMA200"]:
            if col in df: fig.add_trace(go.Scatter(x=df.index,y=df[col],name=col,mode="lines"))
    fig.update_layout(title=title,height=560,xaxis_rangeslider_visible=False,
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor=PANEL,plot_bgcolor=PANEL,font_color=FG,legend_orientation="h")
    return fig

# ---------- app navigation ----------
PAGES = ["Market Dashboard","Explore Stocks","Market Data Explorer","Technical Analysis",
"Fundamental Analysis","Company Comparison","AI Forecasting","Valuation Centre",
"Risk Analysis","Trading Planner","AI Stock Scanner","Watchlist & Alerts","News & Sentiment","Settings"]

with st.sidebar:
    st.markdown('<div class="brand">STOCKVISION AI</div><div class="subbrand">INDIAN EQUITY INTELLIGENCE</div>',unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigation",PAGES,label_visibility="collapsed")
    st.divider()
    st.caption("DATA POLICY")
    st.caption("Public, read-only market research. Prices and financials depend on third-party data availability.")
    st.selectbox("Appearance",["Dark","Light"],key="theme")
    st.divider()
    st.caption("Market data: Yahoo Finance via yfinance")
    st.caption("Unofficial source · May be delayed or rate-limited")

st.markdown(f"<div class='smallmuted'>STOCKVISION AI / RESEARCH TERMINAL</div><h1 style='margin-top:0'>{page}</h1>",unsafe_allow_html=True)

def get_symbol(default="RELIANCE.NS", key="symbol"):
    raw = st.text_input("NSE symbol (e.g. RELIANCE or TCS)",default.replace(".NS",""),key=key)
    return clean_symbol(raw)

def load_symbol(symbol, period="2y"):
    with st.spinner(f"Retrieving {symbol} market history..."):
        d = history(symbol,period)
    if d.empty:
        st.error(f"No market history was returned for {symbol}. Check the symbol or try again later.")
        return None
    return d

# 1 Dashboard
if page == "Market Dashboard":
    st.caption("Live/delayed data availability is controlled by the upstream provider. Last refresh is shown per dataset.")
    symbols = list(INDICES.items())
    cols = st.columns(4)
    for col,(name,sym) in zip(cols,symbols):
        d = history(sym,"5d")
        with col:
            if not d.empty:
                last = d.Close.iloc[-1]
                change = (last/d.Close.iloc[-2]-1)*100 if len(d)>1 else np.nan
                st.metric(name,money(last),f"{change:+.2f}%" if np.isfinite(change) else None)
            else:
                st.metric(name,"Unavailable","Provider returned no data")
    st.caption(f"Index data checked: {datetime.now().strftime('%d %b %Y %H:%M:%S')} · Source: Yahoo Finance")
    st.subheader("Market watch")
    watch = get_watchlist() or DEFAULT_SYMBOLS[:8]
    rows=[]
    for sym in watch[:20]:
        d=history(sym,"5d")
        if not d.empty and len(d)>1:
            rows.append({"Symbol":sym.replace(".NS",""),"Last":d.Close.iloc[-1],
                         "Change %":(d.Close.iloc[-1]/d.Close.iloc[-2]-1)*100,
                         "Volume":d.Volume.iloc[-1]})
    if rows: st.dataframe(pd.DataFrame(rows).style.format({"Last":"₹{:,.2f}","Change %":"{:+.2f}%","Volume":"{:,.0f}"}),use_container_width=True,hide_index=True)
    else: st.info("Market watch data is currently unavailable.")
    st.subheader("Market breadth proxy")
    st.caption("A small default watchlist is not representative of the full NSE market. Add broader index constituents in a future data-provider integration.")

# 2 Explorer
elif page == "Explore Stocks":
    symbol=get_symbol()
    period=st.selectbox("Historical period",["1mo","3mo","6mo","1y","2y","5y","10y"],index=4)
    d=load_symbol(symbol,period)
    if d is not None:
        info=ticker_info(symbol)
        last=d.Close.iloc[-1]; prev=d.Close.iloc[-2] if len(d)>1 else last
        cols=st.columns(4)
        vals=[("Last close",money(last)),("Daily change",f"{(last/prev-1)*100:+.2f}%"),("52-week high",money(info.get("fiftyTwoWeekHigh"))),("52-week low",money(info.get("fiftyTwoWeekLow")))]
        for c,(a,b) in zip(cols,vals):
            with c: st.metric(a,b)
        st.plotly_chart(price_chart(indicators(d),f"{symbol} · {period}"),use_container_width=True)
        st.subheader("Company profile")
        st.write(info.get("longBusinessSummary","Company description not available from the selected data provider."))
        st.json({k:info.get(k) for k in ["shortName","sector","industry","marketCap","currency","website","exchange"] if info.get(k) is not None})
        if st.button("Add to watchlist"): add_watch(symbol); st.success(f"Added {symbol}")

# 3 Data explorer
elif page == "Market Data Explorer":
    symbol=get_symbol()
    period=st.selectbox("Period",["1mo","3mo","6mo","1y","2y","5y"],index=3)
    d=load_symbol(symbol,period)
    if d is not None:
        st.caption(f"Rows: {len(d)} · Latest record: {d.index[-1]} · Provider: Yahoo Finance")
        st.dataframe(d.sort_index(ascending=False),use_container_width=True)
        st.download_button("Download displayed data",d.to_csv().encode(),file_name=f"{symbol}_history.csv",mime="text/csv")

# 4 Technical
elif page == "Technical Analysis":
    symbol=get_symbol()
    d=load_symbol(symbol,"2y")
    if d is not None:
        x=indicators(d)
        st.plotly_chart(price_chart(x,f"{symbol} technical chart"),use_container_width=True)
        c1,c2,c3=st.columns(3)
        last=x.iloc[-1]
        c1.metric("RSI (14)",fmt_num(last.RSI))
        c2.metric("MACD",fmt_num(last.MACD))
        c3.metric("ATR (14)",fmt_num(last.ATR))
        f=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.08,row_heights=[.55,.45])
        f.add_trace(go.Scatter(x=x.index,y=x.RSI,name="RSI"),row=1,col=1)
        f.add_hline(y=70,line_dash="dash",row=1,col=1); f.add_hline(y=30,line_dash="dash",row=1,col=1)
        f.add_trace(go.Bar(x=x.index,y=x.MACD,name="MACD"),row=2,col=1)
        f.add_trace(go.Scatter(x=x.index,y=x.MACD_Signal,name="Signal"),row=2,col=1)
        f.update_layout(height=500,template="plotly_dark" if dark else "plotly_white",paper_bgcolor=PANEL,plot_bgcolor=PANEL,font_color=FG)
        st.plotly_chart(f,use_container_width=True)
        signals=[]
        if last.RSI<30: signals.append("RSI is below 30 (oversold zone)")
        elif last.RSI>70: signals.append("RSI is above 70 (overbought zone)")
        if last.Close>last.SMA50: signals.append("Close is above SMA50")
        else: signals.append("Close is below SMA50")
        if last.MACD>last.MACD_Signal: signals.append("MACD is above signal line")
        else: signals.append("MACD is below signal line")
        st.subheader("Indicator observations")
        for s in signals: st.write("• "+s)
        st.caption("Indicator observations are descriptive, not guaranteed trading signals.")

# 5 Fundamentals
elif page == "Fundamental Analysis":
    symbol=get_symbol()
    info=ticker_info(symbol)
    if not info:
        st.warning("Fundamental data unavailable from the current provider for this symbol.")
    else:
        st.subheader(info.get("longName",symbol))
        fields={"Market capitalization":"marketCap","Trailing P/E":"trailingPE","Forward P/E":"forwardPE",
        "Price / Book":"priceToBook","EPS":"trailingEps","ROE":"returnOnEquity","ROA":"returnOnAssets",
        "Operating margin":"operatingMargins","Profit margin":"profitMargins","Debt / Equity":"debtToEquity",
        "Current ratio":"currentRatio","Revenue growth":"revenueGrowth","Earnings growth":"earningsGrowth",
        "Dividend yield":"dividendYield","Free cash flow":"freeCashflow"}
        rows=[]
        for label,key in fields.items():
            v=info.get(key)
            rows.append({"Metric":label,"Value":fmt_num(v*100,2)+"%" if key in ["returnOnEquity","returnOnAssets","operatingMargins","profitMargins","revenueGrowth","earningsGrowth","dividendYield"] and v is not None else fmt_num(v)})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        for label,attr in [("Income statement","income_stmt"),("Balance sheet","balance_sheet"),("Cash flow","cashflow")]:
            with st.expander(label):
                try:
                    frame=getattr(yf.Ticker(symbol),attr)
                    if frame is not None and not frame.empty: st.dataframe(frame,use_container_width=True)
                    else: st.info(f"{label} not available from provider.")
                except Exception: st.info(f"{label} not available from provider.")
        st.caption("Fundamental data is third-party sourced, may be incomplete, and should be checked against company filings.")

# 6 Comparison
elif page == "Company Comparison":
    raw=st.text_input("Enter 2–5 NSE symbols separated by commas","RELIANCE,TCS,HDFCBANK")
    symbols=[clean_symbol(s) for s in raw.split(",") if s.strip()][:5]
    if len(symbols)<2: st.info("Enter at least two symbols.")
    else:
        rows=[]
        for sym in symbols:
            i=ticker_info(sym); d=history(sym,"1y")
            rows.append({"Symbol":sym.replace(".NS",""),"Last":d.Close.iloc[-1] if not d.empty else np.nan,
                "1Y return":d.Close.iloc[-1]/d.Close.iloc[0]-1 if len(d)>1 else np.nan,
                "Market cap":i.get("marketCap"),"P/E":i.get("trailingPE"),"ROE":i.get("returnOnEquity"),
                "Profit margin":i.get("profitMargins"),"Debt/equity":i.get("debtToEquity")})
        out=pd.DataFrame(rows)
        st.dataframe(out.style.format({"Last":"₹{:,.2f}","1Y return":"{:.2%}","Market cap":"{:,.0f}","P/E":"{:.2f}","ROE":"{:.2%}","Profit margin":"{:.2%}","Debt/equity":"{:.2f}"}),use_container_width=True,hide_index=True)
        fig=go.Figure()
        for sym in symbols:
            d=history(sym,"1y")
            if not d.empty: fig.add_trace(go.Scatter(x=d.index,y=d.Close/d.Close.iloc[0]*100,name=sym))
        fig.update_layout(title="Normalized performance (start = 100)",template="plotly_dark" if dark else "plotly_white",paper_bgcolor=PANEL,plot_bgcolor=PANEL,font_color=FG,height=430)
        st.plotly_chart(fig,use_container_width=True)

# 7 Forecasting
elif page == "AI Forecasting":
    symbol=get_symbol()
    horizon=st.selectbox("Forecast horizon (trading days)",[5,21,63],index=1)
    model_name=st.selectbox("Model",["Random Forest","Extra Trees","Ridge","Gradient Boosting"])
    d=load_symbol(symbol,"5y")
    if d is not None and st.button("Train and generate forecast",type="primary"):
        try:
            with st.spinner("Training chronological model..."):
                result=train_forecast(d,horizon,model_name)
            a,b,c,dcol=st.columns(4)
            a.metric("Last close",money(result["current"]))
            b.metric("Model estimate",money(result["price"]),f"{result['return']:+.2%}")
            c.metric("Holdout MAE",fmt_num(result["mae"]))
            dcol.metric("Directional accuracy",f"{result['direction']:.1%}")
            st.warning("Forecasts are uncertain model estimates, not calibrated confidence intervals or investment recommendations.")
            st.write(f"Empirical residual range (10th–90th percentile, held-out sample): {money(result['low'])} – {money(result['high'])}")
            st.write(f"Baseline zero-return MAE: {fmt_num(result['baseline_mae'])} · Test observations: {result['n_test']}")
            chart=go.Figure()
            chart.add_trace(go.Scatter(x=result["test_dates"],y=result["actual"],name="Actual forward returns"))
            chart.add_trace(go.Scatter(x=result["test_dates"],y=result["predicted_returns"],name="Predicted forward returns"))
            chart.update_layout(title="Chronological holdout: actual vs predicted forward returns",height=400,template="plotly_dark" if dark else "plotly_white",paper_bgcolor=PANEL,plot_bgcolor=PANEL,font_color=FG)
            st.plotly_chart(chart,use_container_width=True)
            if result["feature_importance"] is not None:
                fi=pd.DataFrame({"Feature":result["features"],"Importance":result["feature_importance"]}).sort_values("Importance",ascending=False)
                st.subheader("Feature importance")
                st.bar_chart(fi.set_index("Feature"))
        except Exception as e: st.error(f"Forecast could not be generated: {e}")

# 8 Valuation
elif page == "Valuation Centre":
    symbol=get_symbol()
    info=ticker_info(symbol)
    eps=info.get("trailingEps")
    st.caption("Scenario valuation is a user-assumption model, not an analyst target price.")
    if eps is None or eps<=0:
        st.warning("A positive trailing EPS is required for this simple P/E valuation model.")
    else:
        st.write(f"Reported trailing EPS from provider: {money(eps)}")
        c1,c2,c3=st.columns(3)
        with c1: bear_growth=st.number_input("Bear EPS growth (%)",-30.0,50.0,-5.0)
        with c2: base_growth=st.number_input("Base EPS growth (%)",-30.0,80.0,10.0)
        with c3: bull_growth=st.number_input("Bull EPS growth (%)",-30.0,100.0,18.0)
        years=st.slider("Projection years",1,10,5)
        p1,p2,p3=st.columns(3)
        with p1: bear_pe=st.number_input("Bear exit P/E",1.0,100.0,12.0)
        with p2: base_pe=st.number_input("Base exit P/E",1.0,100.0,20.0)
        with p3: bull_pe=st.number_input("Bull exit P/E",1.0,150.0,28.0)
        price=history(symbol,"5d")
        current=float(price.Close.iloc[-1]) if not price.empty else np.nan
        scenarios=[]
        for name,g,pe in [("Bear",bear_growth,bear_pe),("Base",base_growth,base_pe),("Bull",bull_growth,bull_pe)]:
            future_eps=eps*(1+g/100)**years
            fair=future_eps*pe
            cagr=(fair/current)**(1/years)-1 if current>0 and fair>0 else np.nan
            scenarios.append({"Scenario":name,"Projected EPS":future_eps,"Fair value":fair,"CAGR":cagr,"Margin of safety":1-current/fair if fair>0 else np.nan})
        st.dataframe(pd.DataFrame(scenarios).style.format({"Projected EPS":"₹{:.2f}","Fair value":"₹{:.2f}","CAGR":"{:.2%}","Margin of safety":"{:.2%}"}),use_container_width=True,hide_index=True)
        st.caption("Assumptions are entirely user-defined. No intrinsic value is guaranteed.")

# 9 Risk
elif page == "Risk Analysis":
    symbol=get_symbol()
    d=load_symbol(symbol,"5y")
    if d is not None:
        r=risk_metrics(d)
        cols=st.columns(3)
        for col,(k,v) in zip(cols,r.items()):
            with col: st.metric(k, f"{v:.2%}" if pd.notna(v) else "—")
        ret=d.Close.pct_change().dropna()
        wealth=(1+ret).cumprod()
        dd=wealth/wealth.cummax()-1
        fig=go.Figure(go.Scatter(x=dd.index,y=dd,fill="tozeroy",name="Drawdown"))
        fig.update_layout(title="Historical drawdown",height=400,template="plotly_dark" if dark else "plotly_white",paper_bgcolor=PANEL,plot_bgcolor=PANEL,font_color=FG)
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Historical risk statistics do not predict future risk.")

# 10 Trading planner
elif page == "Trading Planner":
    symbol=get_symbol()
    d=load_symbol(symbol,"1y")
    if d is not None:
        x=indicators(d); last=x.iloc[-1]
        entry=st.number_input("Planned entry price (₹)",min_value=0.01,value=float(last.Close),step=1.0)
        capital=st.number_input("Trading capital (₹)",min_value=100.0,value=100000.0,step=1000.0)
        risk_pct=st.slider("Capital risk per trade (%)",0.1,5.0,1.0)
        atr_mult=st.slider("ATR stop multiplier",0.5,5.0,2.0)
        stop=max(0.01,entry-float(last.ATR)*atr_mult)
        risk_per_share=entry-stop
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
