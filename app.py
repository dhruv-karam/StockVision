
from __future__ import annotations

from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    APP_NAME, APP_VERSION, APP_TAGLINE, NAVIGATION,
    INDEX_SYMBOLS, DEFAULT_UNIVERSE, DISCLAIMER, DATA_PROVIDER,
)
from market_data import (
    history, company_info, statements, normalize_symbol,
    status_for, latest_quote, provider_diagnostics,
)
from technical import (
    enrich, candle_patterns, pivot_levels, breakout_state,
    signal_summary, indicator_snapshot,
)
from fundamentals import (
    fundamentals_snapshot, financial_health_score,
    statement_growth, peer_table, ratio_explanations,
)
from quant_engine import (
    evaluate_forecast, walk_forward_evaluation, risk_metrics,
    simulate_moving_average_strategy, position_size,
)
from valuation import (
    eps_multiple_scenarios, dcf_value, dcf_sensitivity, trade_levels,
)
from intelligence import fetch_news, rank_universe
from storage import (
    initialize, add_watch, remove_watch, get_watchlist,
    create_alert, get_alerts, set_alert_active, delete_alert,
    save_note, get_notes, evaluate_alert,
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="STOCKVISION AI | Equity Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize()

if "sv_theme" not in st.session_state:
    st.session_state.sv_theme = "Dark"

if "sv_symbol" not in st.session_state:
    st.session_state.sv_symbol = "RELIANCE"


# ============================================================
# DESIGN TOKENS
# ============================================================

DARK = st.session_state.sv_theme == "Dark"

THEME = {
    "bg": "#0B0E13" if DARK else "#F3F6FA",
    "sidebar": "#10151E" if DARK else "#FFFFFF",
    "surface": "#151B25" if DARK else "#FFFFFF",
    "surface2": "#1C2532" if DARK else "#EDF2F8",
    "surface3": "#222D3C" if DARK else "#E4EAF2",
    "border": "#303B4B" if DARK else "#DCE4ED",
    "text": "#E9EEF5" if DARK else "#182334",
    "muted": "#8C9AAD" if DARK else "#6D7B8E",
    "accent": "#36C9A5" if DARK else "#008C70",
    "blue": "#75AFFF" if DARK else "#246FC0",
    "purple": "#B49AFF",
    "green": "#37C997",
    "red": "#EF777D",
    "yellow": "#E8BC65",
    "grid": "#273241" if DARK else "#E1E7EF",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --bg: {THEME['bg']};
        --sidebar: {THEME['sidebar']};
        --surface: {THEME['surface']};
        --surface2: {THEME['surface2']};
        --border: {THEME['border']};
        --text: {THEME['text']};
        --muted: {THEME['muted']};
        --accent: {THEME['accent']};
    }}

    html, body, [class*="css"] {{
        font-family: 'Manrope', sans-serif;
    }}

    .stApp {{
        background: var(--bg);
        color: var(--text);
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stSidebar"] {{
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.4rem;
    }}

    .block-container {{
        max-width: 1600px;
        padding: 1.5rem 2rem 3rem 2rem;
    }}

    h1, h2, h3, h4 {{
        color: var(--text) !important;
        font-family: 'Manrope', sans-serif !important;
        letter-spacing: -0.035em;
    }}

    h1 {{
        font-size: 2rem !important;
        font-weight: 800 !important;
    }}

    h2 {{
        font-size: 1.4rem !important;
        font-weight: 800 !important;
    }}

    h3 {{
        font-size: 1.05rem !important;
        font-weight: 750 !important;
    }}

    p, label {{
        color: var(--text);
    }}

    [data-testid="stMetric"] {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 17px 18px;
        min-height: 112px;
        box-shadow: 0 5px 20px rgba(0,0,0,.06);
    }}

    [data-testid="stMetricLabel"] p {{
        font-size: .68rem !important;
        text-transform: uppercase;
        letter-spacing: .09em;
        font-weight: 800 !important;
        color: var(--muted) !important;
    }}

    [data-testid="stMetricValue"] {{
        font-family: 'DM Mono', monospace;
        font-size: 1.55rem !important;
        font-weight: 500;
        letter-spacing: -.04em;
    }}

    [data-testid="stMetricDelta"] {{
        font-family: 'DM Mono', monospace;
        font-size: .77rem !important;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        border-radius: 8px;
        min-height: 2.45rem;
        font-weight: 750;
        border: 1px solid var(--border);
        transition: all .18s ease;
    }}

    .stButton > button[kind="primary"] {{
        background: var(--accent);
        color: #06130F;
        border: 1px solid var(--accent);
    }}

    .stButton > button:hover {{
        border-color: var(--accent);
        transform: translateY(-1px);
    }}

    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea {{
        border-radius: 8px !important;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }}

    [data-testid="stExpander"] {{
        border: 1px solid var(--border);
        border-radius: 10px;
        background: var(--surface);
    }}

    div[data-baseweb="tab-list"] {{
        gap: 7px;
    }}

    button[data-baseweb="tab"] {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 8px 18px;
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        background: var(--accent);
        color: #07150F;
        border-color: var(--accent);
    }}

    hr {{
        border-color: var(--border);
        opacity: .85;
    }}

    .sv-logo {{
        font-size: 1.25rem;
        font-weight: 850;
        letter-spacing: .04em;
        color: var(--text);
    }}

    .sv-logo span {{
        color: var(--accent);
    }}

    .sv-tagline {{
        color: var(--muted);
        font-size: .65rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        line-height: 1.7;
        margin-top: 5px;
    }}

    .sv-kicker {{
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: .17em;
        font-size: .67rem;
        font-weight: 850;
        margin-bottom: 7px;
    }}

    .sv-subtitle {{
        color: var(--muted);
        font-size: .85rem;
        margin-top: -8px;
        margin-bottom: 24px;
    }}

    .sv-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 17px;
    }}

    .sv-card-label {{
        font-size: .66rem;
        font-weight: 850;
        letter-spacing: .09em;
        color: var(--muted);
        text-transform: uppercase;
    }}

    .sv-card-value {{
        font-family: 'DM Mono', monospace;
        font-size: 1.5rem;
        font-weight: 500;
        margin-top: 10px;
        color: var(--text);
    }}

    .sv-card-foot {{
        color: var(--muted);
        font-size: .69rem;
        margin-top: 7px;
    }}

    .sv-pill {{
        display: inline-block;
        padding: 4px 9px;
        border: 1px solid var(--border);
        border-radius: 30px;
        background: var(--surface2);
        color: var(--muted);
        font-size: .66rem;
        font-weight: 800;
        letter-spacing: .06em;
    }}

    .sv-panel-title {{
        font-weight: 800;
        font-size: 1rem;
        color: var(--text);
        margin-bottom: 4px;
    }}

    .sv-panel-caption {{
        font-size: .72rem;
        color: var(--muted);
        margin-bottom: 12px;
    }}

    .sv-positive {{
        color: {THEME['green']};
    }}

    .sv-negative {{
        color: {THEME['red']};
    }}

    .sv-muted {{
        color: var(--muted);
    }}

    footer {{
        visibility: hidden;
    }}

    #MainMenu {{
        visibility: hidden;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def frame_or_empty(value):
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if value is None:
        return pd.DataFrame()
    try:
        return pd.DataFrame(value)
    except Exception:
        return pd.DataFrame()


def symbol_or_default(value, default="RELIANCE"):
    value = str(value or "").strip()
    if not value:
        value = default
    return normalize_symbol(value)


def symbol_input(key, default="RELIANCE"):
    value = st.text_input(
        "NSE ticker",
        value=default,
        key=key,
        placeholder="RELIANCE, TCS, INFY, HDFCBANK",
    )
    try:
        return symbol_or_default(value, default)
    except ValueError:
        st.warning("Enter a valid ticker symbol.")
        return symbol_or_default(default)


def inr(value, digits=2):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "—"
        return f"₹{value:,.{digits}f}"
    except Exception:
        return "—"


def number(value, digits=2):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "—"
        return f"{value:,.{digits}f}"
    except Exception:
        return "—"


def percent(value, signed=True):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "—"
        return f"{value:+.2%}" if signed else f"{value:.2%}"
    except Exception:
        return "—"


def page_header(title, subtitle, category="EQUITY INTELLIGENCE"):
    st.markdown(
        f"""
        <div class="sv-kicker">{category}</div>
        <h1>{title}</h1>
        <div class="sv-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def panel_heading(title, caption=None):
    st.markdown(
        f'<div class="sv-panel-title">{title}</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(
            f'<div class="sv-panel-caption">{caption}</div>',
            unsafe_allow_html=True,
        )


def plot_layout(fig, height=390, legend=True):
    fig.update_layout(
        template="plotly_dark" if DARK else "plotly_white",
        paper_bgcolor=THEME["surface"],
        plot_bgcolor=THEME["surface"],
        font=dict(
            family="Manrope",
            color=THEME["text"],
            size=11,
        ),
        height=height,
        margin=dict(l=15, r=15, t=50, b=15),
        hovermode="x unified",
        xaxis=dict(
            showgrid=False,
            linecolor=THEME["border"],
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor=THEME["grid"],
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            visible=legend,
        ),
    )
    return fig


def get_price_data(symbol, period="2y"):
    try:
        with st.spinner(f"Retrieving {symbol} market history…"):
            df = history(symbol, period)

        if df is None or df.empty:
            st.warning(f"No historical price data is available for {symbol}.")
            return None

        required = ["Open", "High", "Low", "Close", "Volume"]
        missing = [column for column in required if column not in df.columns]

        if missing:
            st.error("Provider data is missing required fields: " + ", ".join(missing))
            return None

        return df.dropna(subset=["Close"]).copy()

    except Exception as exc:
        st.error(f"Market data could not be retrieved: {exc}")
        return None


def get_watchlist():
    return frame_or_empty(get_watchlist())


def get_alert_table():
    return frame_or_empty(get_alerts())


def get_note_table():
    return frame_or_empty(get_notes())


def latest_close(df):
    if df is None or df.empty:
        return np.nan
    return float(df["Close"].iloc[-1])


def price_figure(df, title, moving_averages=True):
    enriched = enrich(df)
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=enriched.index,
            open=enriched["Open"],
            high=enriched["High"],
            low=enriched["Low"],
            close=enriched["Close"],
            name="Price",
            increasing_line_color=THEME["green"],
            decreasing_line_color=THEME["red"],
        )
    )

    if moving_averages:
        for column in ["SMA_20", "SMA_50", "SMA_200", "EMA_21"]:
            if column in enriched.columns:
                fig.add_trace(
                    go.Scatter(
                        x=enriched.index,
                        y=enriched[column],
                        name=column.replace("_", " "),
                        mode="lines",
                        line=dict(width=1.4),
                    )
                )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
    )
    return plot_layout(fig, 480)


def show_data_source(symbol, df):
    try:
        info = status_for(symbol, df)
        st.caption(
            f"Provider: {info.provider} · "
            f"Latest observation: {info.latest_timestamp or 'Unavailable'} · "
            f"Status: {info.status}"
        )
    except Exception:
        st.caption("Provider metadata is unavailable.")


def csv_button(df, filename):
    if df is None or df.empty:
        return
    st.download_button(
        "Export CSV",
        data=df.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def card_metric(label, value, foot="", color=None):
    color_style = f"color:{color};" if color else ""
    st.markdown(
        f"""
        <div class="sv-card">
            <div class="sv-card-label">{label}</div>
            <div class="sv-card-value" style="{color_style}">{value}</div>
            <div class="sv-card-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_metric(column, label, value, delta=None):
    with column:
        st.metric(label, value, delta)


def empty_state(message):
    st.markdown(
        f"""
        <div class="sv-card">
            <div class="sv-panel-title">No data available</div>
            <div class="sv-panel-caption">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        '<div class="sv-logo">STOCK<span>VISION</span> AI</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sv-tagline">{APP_TAGLINE}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("RESEARCH WORKSPACE")

    page = st.radio(
        "Navigation",
        NAVIGATION,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("QUICK ACCESS")

    quick_symbol = st.text_input(
        "Ticker",
        value=st.session_state.sv_symbol,
        key="sv_quick_ticker",
    )

    if st.button("Use ticker", use_container_width=True):
        try:
            st.session_state.sv_symbol = symbol_or_default(quick_symbol)
            st.success("Ticker updated.")
        except ValueError:
            st.error("Invalid ticker.")

    st.markdown("---")
    st.caption("APPEARANCE")

    theme_choice = st.selectbox(
        "Theme",
        ["Dark", "Light"],
        index=0 if DARK else 1,
        label_visibility="collapsed",
    )

    if theme_choice != st.session_state.sv_theme:
        st.session_state.sv_theme = theme_choice
        st.rerun()

    st.markdown("---")
    st.markdown(
        '<span class="sv-pill">PUBLIC DATA MODE</span>',
        unsafe_allow_html=True,
    )
    st.caption("Research only · No order placement")
    st.caption(f"Version {APP_VERSION}")


# ============================================================
# MARKET DASHBOARD
# ============================================================

if page == "Market Dashboard":

    page_header(
        "Market overview",
        "Your daily command centre for Indian equity markets, benchmarks and tracked stocks.",
        "MARKET INTELLIGENCE / INDIA",
    )

    st.markdown(
        f'<span class="sv-pill">MARKET DATA · {DATA_PROVIDER}</span> '
        f'<span class="sv-pill">AS OF {datetime.now().strftime("%d %b %Y · %H:%M")}</span>',
        unsafe_allow_html=True,
    )

    index_data = []

    for name, symbol in INDEX_SYMBOLS.items():
        try:
            quote = latest_quote(symbol)
            if quote.get("available"):
                index_data.append((name, quote))
        except Exception:
            continue

    st.markdown("### Benchmark snapshot")

    if index_data:
        cols = st.columns(min(len(index_data), 5))
        for i, (name, quote) in enumerate(index_data):
            change = quote.get("change")
            safe_metric(
                cols[i % len(cols)],
                name,
                inr(quote.get("close")),
                percent(change),
            )
    else:
        empty_state("Benchmark quotes are currently unavailable.")

    st.markdown("---")

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        panel_heading(
            "Tracked market universe",
            "Latest available provider quotes for configured stocks.",
        )

        watch = frame_or_empty(get_watchlist())

        if not watch.empty and "symbol" in watch.columns:
            universe = watch["symbol"].dropna().astype(str).tolist()
        else:
            universe = list(DEFAULT_UNIVERSE)

        records = []

        for symbol in universe[:30]:
            try:
                quote = latest_quote(symbol)
                if quote.get("available"):
                    records.append({
                        "Ticker": symbol.replace(".NS", ""),
                        "Last close": quote.get("close"),
                        "Daily return": quote.get("change"),
                        "Volume": quote.get("volume"),
                    })
            except Exception:
                continue

        if records:
            table = pd.DataFrame(records)
            table = table.sort_values(
                "Daily return",
                ascending=False,
                na_position="last",
            )

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                    "Daily return": st.column_config.NumberColumn(format="%.2%"),
                    "Volume": st.column_config.NumberColumn(format="localized"),
                },
            )
        else:
            empty_state("No quotes were returned for the selected universe.")

    with right:
        panel_heading(
            "Relative benchmark performance",
            "Six-month normalized performance. Starting value = 100.",
        )

        fig = go.Figure()
        chart_count = 0

        for name, symbol in list(INDEX_SYMBOLS.items())[:4]:
            try:
                df = history(symbol, "6mo")
                if df is not None and not df.empty:
                    series = df["Close"] / df["Close"].iloc[0] * 100
                    fig.add_trace(
                        go.Scatter(
                            x=series.index,
                            y=series.values,
                            name=name,
                            mode="lines",
                            line=dict(width=2),
                        )
                    )
                    chart_count += 1
            except Exception:
                continue

        if chart_count:
            fig.update_layout(title="Benchmark comparison")
            st.plotly_chart(
                plot_layout(fig, 370),
                use_container_width=True,
            )
        else:
            empty_state("Benchmark history could not be loaded.")

    st.markdown("---")

    panel_heading(
        "Market breadth",
        "Exchange-wide breadth requires a verified exchange data source.",
    )

    st.info(
        "Official advances, declines, sector breadth, circuit limits and "
        "exchange-wide market statistics are not fabricated. Connect a verified "
        "market data provider to enable these panels."
    )


# ============================================================
# EXPLORE STOCKS
# ============================================================

elif page == "Explore Stocks":

    page_header(
        "Explore stocks",
        "Company intelligence, historical price behaviour and market profile.",
    )

    a, b = st.columns([1, 2])

    with a:
        symbol = symbol_input("explore_symbol", st.session_state.sv_symbol)

    with b:
        period = st.selectbox(
            "Historical range",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
            index=4,
        )

    df = get_price_data(symbol, period)

    if df is not None:

        info = company_info(symbol) or {}

        close = latest_close(df)
        previous = float(df["Close"].iloc[-2]) if len(df) > 1 else np.nan
        change = close / previous - 1 if previous else np.nan

        cols = st.columns(5)

        safe_metric(cols[0], "Latest close", inr(close), percent(change))
        safe_metric(cols[1], "Market cap", number(info.get("marketCap"), 0))
        safe_metric(cols[2], "Trailing P/E", number(info.get("trailingPE")))
        safe_metric(cols[3], "52-week high", inr(info.get("fiftyTwoWeekHigh")))
        safe_metric(cols[4], "52-week low", inr(info.get("fiftyTwoWeekLow")))

        st.plotly_chart(
            price_figure(df, f"{symbol} · price history"),
            use_container_width=True,
        )

        show_data_source(symbol, df)

        left, right = st.columns([1.4, 1], gap="large")

        with left:
            panel_heading("Company profile")
            st.markdown(
                f"**{info.get('longName') or symbol}**"
            )
            st.write(
                info.get("longBusinessSummary")
                or "A company description is unavailable from the current provider."
            )

        with right:
            panel_heading("Company information")
            st.write(f"**Sector:** {info.get('sector') or '—'}")
            st.write(f"**Industry:** {info.get('industry') or '—'}")
            st.write(f"**Exchange:** {info.get('exchange') or '—'}")
            st.write(f"**Website:** {info.get('website') or '—'}")

        if st.button("＋ Add to watchlist", type="primary"):
            add_watch(symbol, info.get("longName", ""))
            st.success(f"{symbol} added to your watchlist.")


# ============================================================
# MARKET DATA EXPLORER
# ============================================================

elif page == "Market Data Explorer":

    page_header(
        "Market data explorer",
        "Inspect OHLCV history, provider observations and data quality.",
    )

    a, b = st.columns([1, 2])

    with a:
        symbol = symbol_input("market_data_symbol", st.session_state.sv_symbol)

    with b:
        period = st.selectbox(
            "Data range",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
            index=3,
        )

    df = get_price_data(symbol, period)

    if df is not None:

        cols = st.columns(4)

        safe_metric(cols[0], "Observations", f"{len(df):,}")
        safe_metric(cols[1], "First observation", str(df.index.min().date()))
        safe_metric(cols[2], "Latest observation", str(df.index.max().date()))
        safe_metric(cols[3], "Last close", inr(latest_close(df)))

        show_data_source(symbol, df)

        panel_heading("Historical OHLCV records")

        st.dataframe(
            df.sort_index(ascending=False),
            use_container_width=True,
        )

        csv_button(df, f"{symbol.replace('.', '_')}_history.csv")


# ============================================================
# TECHNICAL ANALYSIS
# ============================================================

elif page == "Technical Analysis":

    page_header(
        "Technical analysis",
        "Trend, momentum, volatility and price structure in one research workspace.",
    )

    symbol = symbol_input("technical_symbol", st.session_state.sv_symbol)
    df = get_price_data(symbol, "3y")

    if df is not None:

        enriched = enrich(df)
        last = enriched.iloc[-1]

        st.plotly_chart(
            price_figure(df, f"{symbol} · candlestick and moving averages"),
            use_container_width=True,
        )

        st.markdown("### Indicator snapshot")

        definitions = [
            ("RSI 14", "RSI_14"),
            ("MACD", "MACD"),
            ("ATR 14", "ATR_14"),
            ("ADX 14", "ADX_14"),
            ("SMA 50", "SMA_50"),
            ("SMA 200", "SMA_200"),
        ]

        cols = st.columns(6)

        for col, (label, key) in zip(cols, definitions):
            value = last.get(key, np.nan)
            safe_metric(col, label, number(value))

        st.markdown("---")

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=.045,
            row_heights=[.34, .33, .33],
        )

        if "RSI_14" in enriched:
            fig.add_trace(
                go.Scatter(
                    x=enriched.index,
                    y=enriched["RSI_14"],
                    name="RSI",
                    line=dict(color=THEME["purple"], width=1.5),
                ),
                row=1,
                col=1,
            )

            fig.add_hline(y=70, line_dash="dot", row=1, col=1)
            fig.add_hline(y=30, line_dash="dot", row=1, col=1)

        if "MACD" in enriched:
            fig.add_trace(
                go.Scatter(
                    x=enriched.index,
                    y=enriched["MACD"],
                    name="MACD",
                ),
                row=2,
                col=1,
            )

        if "MACD_SIGNAL" in enriched:
            fig.add_trace(
                go.Scatter(
                    x=enriched.index,
                    y=enriched["MACD_SIGNAL"],
                    name="Signal",
                ),
                row=2,
                col=1,
            )

        fig.add_trace(
            go.Bar(
                x=enriched.index,
                y=enriched["Volume"],
                name="Volume",
            ),
            row=3,
            col=1,
        )

        st.plotly_chart(
            plot_layout(fig, 650),
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown("### Price structure")

        support = pivot_levels(df)
        breakout = breakout_state(df)
        signals = signal_summary(enriched)

        a, b, c = st.columns(3)

        safe_metric(a, "Support", inr(support.get("support")))
        safe_metric(b, "Resistance", inr(support.get("resistance")))
        safe_metric(c, "Breakout condition", breakout.get("state", "—"))

        st.markdown(
            f"**Technical bias:** {signals.get('bias', 'Unavailable')}"
        )

        st.caption(
            f"Rule-based score: {signals.get('score', '—')} / "
            f"{signals.get('max_score', '—')}"
        )

        for reason in signals.get("reasons", []):
            st.write("• " + str(reason))

        with st.expander("Candlestick pattern observations"):
            patterns = candle_patterns(df)
            if patterns is not None and not patterns.empty:
                st.dataframe(
                    patterns.tail(20),
                    use_container_width=True,
                )
            else:
                st.info("No candlestick observations available.")


# ============================================================
# FUNDAMENTAL ANALYSIS
# ============================================================

elif page == "Fundamental Analysis":

    page_header(
        "Fundamental analysis",
        "Financial ratios, statements, growth and a transparent company health assessment.",
    )

    symbol = symbol_input("fund_symbol", st.session_state.sv_symbol)

    try:
        snap = fundamentals_snapshot(symbol) or {}
    except Exception as exc:
        snap = {}
        st.error(f"Fundamental data retrieval failed: {exc}")

    st.markdown(f"### {snap.get('company') or symbol}")

    try:
        health = financial_health_score(snap) or {}
    except Exception:
        health = {}

    score = health.get("score")

    cols = st.columns(4)

    score_text = (
        f"{float(score):.0f}/100"
        if score is not None and np.isfinite(float(score))
        else "Not assessed"
    )

    safe_metric(cols[0], "Heuristic health score", score_text)
    safe_metric(cols[1], "Passed checks", str(health.get("passed_checks", "—")))
    safe_metric(cols[2], "Available checks", str(health.get("available_checks", "—")))
    safe_metric(cols[3], "Sector", snap.get("sector") or "—")

    st.caption(
        "The health score is a heuristic summary, not an audited rating "
        "or a prediction of future returns."
    )

    st.markdown("---")
    st.markdown("### Financial ratios")

    fields = [
        "Market capitalization",
        "Trailing P/E",
        "Forward P/E",
        "Price / book",
        "EPS (TTM)",
        "ROE",
        "ROA",
        "Operating margin",
        "Profit margin",
        "Gross margin",
        "Debt / equity",
        "Current ratio",
        "Revenue growth",
        "Earnings growth",
        "Dividend yield",
        "Free cash flow",
    ]

    percentage_fields = {
        "ROE", "ROA", "Operating margin", "Profit margin",
        "Gross margin", "Revenue growth", "Earnings growth",
        "Dividend yield",
    }

    for start in range(0, len(fields), 4):
        cols = st.columns(4)

        for col, label in zip(cols, fields[start:start + 4]):
            value = snap.get(label)

            if value is None:
                display = "—"
            elif label in percentage_fields:
                display = percent(value, signed=False)
            else:
                display = number(value)

            with col:
                st.metric(label, display)

    st.markdown("---")
    st.markdown("### Growth analysis")

    try:
        growth = statement_growth(symbol)
        if growth:
            st.dataframe(
                pd.DataFrame([growth]),
                use_container_width=True,
            )
        else:
            empty_state("Statement growth is unavailable.")
    except Exception:
        empty_state("Statement growth could not be calculated.")

    try:
        statement_data = statements(symbol) or {}
    except Exception:
        statement_data = {}

    for key, label in [
        ("income", "Income statement"),
        ("balance", "Balance sheet"),
        ("cashflow", "Cash flow statement"),
    ]:
        with st.expander(label):
            statement_df = frame_or_empty(statement_data.get(key))

            if statement_df.empty:
                st.info("No statement data is available from the current provider.")
            else:
                st.dataframe(
                    statement_df,
                    use_container_width=True,
                )

    with st.expander("Ratio explanations"):
        try:
            explanations = ratio_explanations()
            for name, explanation in explanations.items():
                st.write(f"**{name}:** {explanation}")
        except Exception:
            st.info("Ratio explanations are unavailable.")

    st.caption(
        "Missing financial data is not estimated. Verify reported values "
        "against company filings before making investment decisions."
    )


# ============================================================
# COMPANY COMPARISON
# ============================================================

elif page == "Company Comparison":

    page_header(
        "Company comparison",
        "Compare listed companies across performance, growth, profitability and valuation.",
    )

    raw = st.text_input(
        "Enter 2–5 NSE tickers separated by commas",
        "RELIANCE,TCS,HDFCBANK,ICICIBANK",
    )

    symbols = []

    for item in raw.split(","):
        if item.strip():
            try:
                symbols.append(normalize_symbol(item.strip()))
            except Exception:
                st.warning(f"Invalid ticker skipped: {item}")

    symbols = list(dict.fromkeys(symbols))[:5]

    if len(symbols) < 2:
        st.info("Enter at least two valid tickers.")
    else:

        try:
            comparison = frame_or_empty(peer_table(symbols))
        except Exception as exc:
            comparison = pd.DataFrame()
            st.error(f"Comparison could not be calculated: {exc}")

        if comparison.empty:
            empty_state("The provider did not return sufficient comparable data.")
        else:
            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("---")
        st.markdown("### Relative market performance")

        fig = go.Figure()
        count = 0

        for symbol in symbols:
            try:
                df = history(symbol, "1y")
                if df is not None and not df.empty:
                    series = df["Close"] / df["Close"].iloc[0] * 100

                    fig.add_trace(
                        go.Scatter(
                            x=series.index,
                            y=series.values,
                            name=symbol,
                            mode="lines",
                            line=dict(width=2),
                        )
                    )
                    count += 1
            except Exception:
                continue

        if count:
            fig.update_layout(
                title="Relative price performance · normalized to 100"
            )
            st.plotly_chart(
                plot_layout(fig, 430),
                use_container_width=True,
            )


# ============================================================
# AI FORECASTING
# ============================================================

elif page == "AI Forecasting":

    page_header(
        "Forecasting laboratory",
        "Chronological holdout evaluation and model-based forward-return estimates.",
    )

    a, b, c = st.columns(3)

    with a:
        symbol = symbol_input("forecast_symbol", st.session_state.sv_symbol)

    with b:
        horizon = st.selectbox("Forecast horizon", [5, 21, 63], index=1)

    with c:
        model = st.selectbox(
            "Model",
            ["Random Forest", "Extra Trees", "Gradient Boosting", "Ridge"],
        )

    df = get_price_data(symbol, "10y")

    if df is not None:

        if st.button("Run forecast evaluation", type="primary"):

            try:
                with st.spinner("Training and evaluating model…"):
                    result = evaluate_forecast(
                        df,
                        symbol,
                        horizon,
                        model,
                    )

                cols = st.columns(5)

                safe_metric(cols[0], "Last close", inr(result.last_close))
                safe_metric(
                    cols[1],
                    "Model estimate",
                    inr(result.forecast_price),
                    percent(result.forecast_return),
                )
                safe_metric(cols[2], "Holdout MAE", number(result.mae))
                safe_metric(cols[3], "Baseline MAE", number(result.baseline_mae))
                safe_metric(
                    cols[4],
                    "Directional accuracy",
                    percent(result.directional_accuracy, signed=False),
                )

                st.markdown("---")

                st.markdown("### Holdout predictions")

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=result.evaluation.index,
                        y=result.evaluation.actual,
                        name="Actual",
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=result.evaluation.index,
                        y=result.evaluation.predicted,
                        name="Predicted",
                    )
                )

                st.plotly_chart(
                    plot_layout(fig, 400),
                    use_container_width=True,
                )

                st.warning(
                    "Forecasts are model estimates, not guaranteed outcomes. "
                    "Historical holdout performance does not establish future accuracy."
                )

                if (
                    result.feature_importance is not None
                    and not result.feature_importance.empty
                ):
                    importance = result.feature_importance.sort_values(
                        "importance"
                    )

                    fig = go.Figure(
                        go.Bar(
                            x=importance["importance"],
                            y=importance["feature"],
                            orientation="h",
                        )
                    )

                    fig.update_layout(title="Feature importance")

                    st.plotly_chart(
                        plot_layout(fig, 350),
                        use_container_width=True,
                    )

                with st.expander("Walk-forward evaluation"):
                    folds = walk_forward_evaluation(
                        df,
                        horizon,
                        model,
                        min_train=250,
                        step=30,
                        max_folds=10,
                    )
                    st.dataframe(
                        folds,
                        use_container_width=True,
                    )

            except Exception as exc:
                st.error(f"Forecast evaluation failed: {exc}")


# ============================================================
# VALUATION CENTRE
# ============================================================

elif page == "Valuation Centre":

    page_header(
        "Valuation centre",
        "Scenario analysis, earnings multiples and discounted cash-flow modelling.",
    )

    symbol = symbol_input("valuation_symbol", st.session_state.sv_symbol)

    try:
        info = company_info(symbol) or {}
    except Exception:
        info = {}

    eps = info.get("trailingEps")

    try:
        price_df = history(symbol, "5d")
        spot = latest_close(price_df)
    except Exception:
        spot = np.nan

    cols = st.columns(3)

    safe_metric(cols[0], "Trailing EPS", inr(eps))
    safe_metric(cols[1], "Latest available close", inr(spot))
    safe_metric(cols[2], "Trailing P/E", number(info.get("trailingPE")))

    st.markdown("---")
    st.markdown("### Earnings multiple scenarios")

    if eps is None or not np.isfinite(eps) or eps <= 0:

        st.warning(
            "Positive trailing EPS is unavailable. EPS-multiple valuation "
            "scenarios cannot be calculated."
        )

    else:

        years = st.slider("Projection period", 1, 10, 5)

        st.markdown("#### Earnings growth assumptions")

        a, b, c = st.columns(3)

        bear_growth = a.number_input("Bear growth (%)", value=-5.0)
        base_growth = b.number_input("Base growth (%)", value=10.0)
        bull_growth = c.number_input("Bull growth (%)", value=18.0)

        st.markdown("#### Exit P/E assumptions")

        a, b, c = st.columns(3)

        bear_pe = a.number_input("Bear P/E", 1.0, 100.0, 12.0)
        base_pe = b.number_input("Base P/E", 1.0, 100.0, 20.0)
        bull_pe = c.number_input("Bull P/E", 1.0, 150.0, 28.0)

        try:
            scenarios = eps_multiple_scenarios(
                eps,
                spot,
                years,
                {
                    "Bear": (bear_growth, bear_pe),
                    "Base": (base_growth, base_pe),
                    "Bull": (bull_growth, bull_pe),
                },
            )

            st.dataframe(
                scenarios,
                use_container_width=True,
                hide_index=True,
            )

        except Exception as exc:
            st.error(f"Scenario valuation failed: {exc}")

    st.markdown("---")
    st.markdown("### Discounted cash-flow model")

    with st.form("sv_dcf_form"):

        a, b = st.columns(2)

        with a:
            fcf = st.number_input(
                "Current free cash flow",
                min_value=0.0,
                value=1000.0,
            )
            growth = st.number_input(
                "Annual FCF growth (%)",
                value=8.0,
            ) / 100
            discount = st.number_input(
                "Discount rate (%)",
                value=12.0,
            ) / 100

        with b:
            terminal = st.number_input(
                "Terminal growth (%)",
                value=4.0,
            ) / 100
            years_dcf = st.number_input(
                "Forecast years",
                min_value=1,
                max_value=15,
                value=5,
            )
            net_debt = st.number_input("Net debt", value=0.0)
            shares = st.number_input(
                "Shares outstanding",
                min_value=0.000001,
                value=100.0,
            )

        submit_dcf = st.form_submit_button(
            "Calculate intrinsic value",
            type="primary",
        )

    if submit_dcf:

        try:
            result = dcf_value(
                fcf,
                growth,
                discount,
                terminal,
                int(years_dcf),
                net_debt,
                shares,
            )

            st.json(result)

            sensitivity = dcf_sensitivity(
                fcf,
                growth,
                discount,
                terminal,
                int(years_dcf),
                net_debt,
                shares,
            )

            st.markdown("### DCF sensitivity analysis")

            st.dataframe(
                sensitivity,
                use_container_width=True,
            )

        except Exception as exc:
            st.error(f"DCF calculation failed: {exc}")


# ============================================================
# RISK ANALYSIS
# ============================================================

elif page == "Risk Analysis":

    page_header(
        "Risk analytics",
        "Historical volatility, drawdown, return distribution and benchmark-relative risk.",
    )

    a, b = st.columns([1, 2])

    with a:
        symbol = symbol_input("risk_symbol", st.session_state.sv_symbol)

    with b:
        period = st.selectbox(
            "Lookback period",
            ["6mo", "1y", "2y", "5y", "10y"],
            index=3,
        )

    df = get_price_data(symbol, period)

    if df is not None:

        benchmark_symbol = st.selectbox(
            "Benchmark",
            ["^NSEI", "^NSEBANK", "^BSESN"],
        )

        benchmark = history(benchmark_symbol, period)

        metrics = risk_metrics(
            df["Close"],
            benchmark["Close"]
            if benchmark is not None and not benchmark.empty
            else None,
        )

        st.markdown("### Risk statistics")

        cols = st.columns(4)

        for i, (label, value) in enumerate(metrics.items()):
            with cols[i % 4]:
                st.metric(label, percent(value))

        returns = df["Close"].pct_change().dropna()
        wealth = (1 + returns).cumprod()
        drawdown = wealth / wealth.cummax() - 1

        st.markdown("---")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                name="Drawdown",
                fill="tozeroy",
                line=dict(color=THEME["red"]),
            )
        )

        fig.update_layout(
            title="Historical drawdown",
            yaxis_tickformat=".0%",
        )

        st.plotly_chart(
            plot_layout(fig, 380),
            use_container_width=True,
        )

        fig = go.Figure(
            go.Histogram(
                x=returns,
                nbinsx=50,
                name="Daily returns",
            )
        )

        fig.update_layout(
            title="Daily return distribution",
            xaxis_tickformat=".0%",
        )

        st.plotly_chart(
            plot_layout(fig, 350),
            use_container_width=True,
        )

        st.caption(
            "Historical volatility and drawdown describe observed past behaviour. "
            "They do not establish a maximum future loss."
        )


# ============================================================
# TRADING PLANNER
# ============================================================

elif page == "Trading Planner":

    page_header(
        "Trading planner",
        "Build an illustrative risk plan with entry, stop, target and position sizing.",
    )

    symbol = symbol_input("planner_symbol", st.session_state.sv_symbol)
    df = get_price_data(symbol, "1y")

    if df is not None:

        enriched = enrich(df)
        last = enriched.iloc[-1]

        st.metric("Latest close", inr(last["Close"]))

        a, b, c = st.columns(3)

        with a:
            entry = st.number_input(
                "Planned entry price",
                min_value=.01,
                value=float(last["Close"]),
            )

        with b:
            capital = st.number_input(
                "Trading capital",
                min_value=1000.0,
                value=100000.0,
                step=5000.0,
            )

        with c:
            risk_pct = st.number_input(
                "Risk budget (%)",
                min_value=.1,
                max_value=5.0,
                value=1.0,
            )

        atr = last.get("ATR_14", np.nan)

        if pd.isna(atr) or atr <= 0:

            st.warning("ATR is unavailable. Stop calculation cannot proceed.")

        else:

            a, b, c = st.columns(3)

            with a:
                atr_multiple = st.slider(
                    "ATR stop multiple",
                    .5,
                    5.0,
                    2.0,
                    .25,
                )

            with b:
                reward_multiple = st.slider(
                    "Reward multiple",
                    1.0,
                    5.0,
                    2.0,
                    .25,
                )

            with c:
                direction = st.selectbox(
                    "Trade direction",
                    ["Long", "Short"],
                )

            stop = (
                entry - float(atr) * atr_multiple
                if direction == "Long"
                else entry + float(atr) * atr_multiple
            )

            try:
                sizing = position_size(
                    capital,
                    risk_pct,
                    entry,
                    stop,
                    100,
                )

                levels = trade_levels(
                    entry,
                    stop,
                    reward_multiple,
                )

                target = (
                    levels["target"]
                    if direction == "Long"
                    else entry + (entry - stop) * reward_multiple
                )

                cols = st.columns(4)

                safe_metric(cols[0], "Entry", inr(entry))
                safe_metric(cols[1], "Stop", inr(stop))
                safe_metric(cols[2], "Target", inr(target))
                safe_metric(cols[3], "Quantity", number(sizing["quantity"], 0))

                st.markdown("---")

                a, b = st.columns(2)

                safe_metric(a, "Risk budget", inr(sizing["risk_budget"]))
                safe_metric(b, "Planned notional", inr(sizing["notional"]))

            except Exception as exc:
                st.error(f"Position sizing failed: {exc}")

        st.warning(
            "This is a planning calculator, not an order execution system. "
            "It excludes slippage, brokerage, taxes, liquidity, gap risk and "
            "portfolio correlation."
        )


# ============================================================
# STOCK SCANNER
# ============================================================

elif page == "AI Stock Scanner":

    page_header(
        "Stock scanner",
        "Rank a defined equity universe using available factor information.",
    )

    raw = st.text_area(
        "Ticker universe",
        ",".join(
            str(x).replace(".NS", "")
            for x in DEFAULT_UNIVERSE
        ),
        height=100,
    )

    st.markdown("### Factor configuration")

    a, b, c = st.columns(3)

    wt = a.slider("Technical weight", 0.0, 1.0, .25)
    wm = b.slider("Momentum weight", 0.0, 1.0, .20)
    wg = c.slider("Growth weight", 0.0, 1.0, .15)

    a, b, c = st.columns(3)

    wp = a.slider("Profitability weight", 0.0, 1.0, .15)
    wv = b.slider("Valuation weight", 0.0, 1.0, .15)
    wr = c.slider("Risk weight", 0.0, 1.0, .10)

    if st.button("Run stock scan", type="primary"):

        symbols = []

        for item in raw.split(","):
            if item.strip():
                try:
                    symbols.append(normalize_symbol(item.strip()))
                except Exception:
                    continue

        symbols = list(dict.fromkeys(symbols))[:60]

        if not symbols:
            st.warning("Enter at least one valid ticker.")
        else:

            weights = {
                "Technical": wt,
                "Momentum": wm,
                "Growth": wg,
                "Profitability": wp,
                "Valuation": wv,
                "Risk": wr,
            }

            try:
                with st.spinner("Scanning the selected universe…"):
                    results = frame_or_empty(
                        rank_universe(symbols, weights)
                    )

                if results.empty:
                    empty_state("No sufficient data was returned for this scan.")
                else:
                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True,
                    )

                    csv_button(results, "stockvision_scan.csv")

            except Exception as exc:
                st.error(f"Stock scan failed: {exc}")

    st.caption(
        "Factor rankings are heuristic. Coverage gaps and provider data quality "
        "can materially affect the ranking."
    )


# ============================================================
# WATCHLIST AND ALERTS
# ============================================================

elif page == "Watchlist & Alerts":

    page_header(
        "Watchlist and alerts",
        "Your saved research universe, price conditions and company notes.",
    )

    tab_watch, tab_alerts, tab_notes = st.tabs(
        ["Watchlist", "Price alerts", "Research notes"]
    )

    with tab_watch:

        st.markdown("### Add a company")

        with st.form("sv_watch_add"):
            a, b = st.columns([1, 2])

            with a:
                raw_symbol = st.text_input("Ticker", "RELIANCE")

            with b:
                label = st.text_input("Company label", "")

            submitted = st.form_submit_button(
                "Add to watchlist",
                type="primary",
            )

        if submitted:
            try:
                add_watch(symbol_or_default(raw_symbol), label)
                st.success("Company added.")
                st.rerun()
            except Exception as exc:
                st.error(f"Unable to add company: {exc}")

        watch = frame_or_empty(get_watchlist())

        if watch.empty or "symbol" not in watch.columns:
            empty_state("Your watchlist is empty.")
        else:

            rows = []

            for _, item in watch.iterrows():
                symbol = str(item.get("symbol", ""))

                try:
                    quote = latest_quote(symbol)
                except Exception:
                    quote = {}

                rows.append({
                    "Ticker": symbol,
                    "Company": item.get("label", ""),
                    "Last close": quote.get("close"),
                    "Daily change": quote.get("change"),
                })

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

            selected = st.selectbox(
                "Remove ticker",
                watch["symbol"].astype(str).tolist(),
            )

            if st.button("Remove selected company"):
                remove_watch(selected)
                st.rerun()

    with tab_alerts:

        st.markdown("### Create an alert")

        with st.form("sv_create_alert"):

            a, b, c = st.columns(3)

            with a:
                alert_symbol = st.text_input("Ticker", "TCS")

            with b:
                alert_type = st.selectbox("Alert metric", ["price", "rsi"])

            with c:
                operator = st.selectbox("Condition", ["above", "below"])

            threshold = st.number_input("Threshold", value=1000.0)

            submitted = st.form_submit_button("Create alert")

        if submitted:
            try:
                create_alert(
                    symbol_or_default(alert_symbol),
                    alert_type,
                    operator,
                    threshold,
                )
                st.success("Alert created.")
                st.rerun()
            except Exception as exc:
                st.error(f"Alert creation failed: {exc}")

        alerts = frame_or_empty(get_alerts())

        if alerts.empty:
            empty_state("No saved alerts.")
        else:

            for _, alert in alerts.iterrows():

                symbol = str(alert.get("symbol", ""))
                alert_id = alert.get("id")

                with st.container(border=True):

                    a, b, c = st.columns([3, 2, 1])

                    with a:
                        st.markdown(
                            f"**{symbol}** · "
                            f"{alert.get('alert_type')} "
                            f"{alert.get('operator')} "
                            f"{alert.get('threshold')}"
                        )

                    with b:
                        st.caption(
                            "Active"
                            if alert.get("active", True)
                            else "Inactive"
                        )

                    with c:
                        if st.button(
                            "Delete",
                            key=f"sv_delete_alert_{alert_id}",
                        ):
                            delete_alert(int(alert_id))
                            st.rerun()

        st.caption(
            "Alerts are evaluated when the page is opened or refreshed. "
            "They are not continuous background notifications."
        )

    with tab_notes:

        st.markdown("### Save a research note")

        with st.form("sv_note_form"):

            symbol = st.text_input("Ticker", "RELIANCE")
            title = st.text_input("Note title")
            body = st.text_area("Research note", height=140)

            submitted = st.form_submit_button("Save note")

        if submitted:

            if not title.strip() or not body.strip():
                st.warning("Enter a title and note content.")
            else:
                try:
                    save_note(
                        symbol_or_default(symbol),
                        title,
                        body,
                    )
                    st.success("Research note saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save note: {exc}")

        notes = frame_or_empty(get_notes())

        if notes.empty:
            empty_state("No saved research notes.")
        else:
            st.dataframe(
                notes,
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# NEWS AND SENTIMENT
# ============================================================

elif page == "News & Sentiment":

    page_header(
        "News and sentiment",
        "Company and market headlines with source attribution and keyword-based sentiment labels.",
    )

    a, b = st.columns([3, 1])

    with a:
        query = st.text_input(
            "Search topic",
            "Indian stock market",
        )

    with b:
        limit = st.slider("Headlines", 5, 40, 20)

    if st.button("Retrieve headlines", type="primary"):

        try:
            with st.spinner("Retrieving available headlines…"):
                items = fetch_news(query, limit)

            if not items:
                empty_state("No headlines were returned.")

            for item in items:

                with st.container(border=True):

                    left, right = st.columns([5, 1])

                    with left:
                        st.markdown(
                            f"**{item.get('title', 'Untitled')}**"
                        )

                        st.caption(
                            f"{item.get('source', 'Unknown source')} · "
                            f"{item.get('published', 'Date unavailable')}"
                        )

                        if item.get("link"):
                            st.markdown(
                                f"[Read original article]({item['link']})"
                            )

                    with right:
                        st.markdown(
                            f"**{str(item.get('label', 'neutral')).upper()}**"
                        )

                    st.caption(
                        "Positive terms: "
                        + ", ".join(item.get("positive_terms", []))
                        + " · Negative terms: "
                        + ", ".join(item.get("negative_terms", []))
                    )

        except Exception as exc:
            st.error(f"News retrieval failed: {exc}")

    st.caption(
        "Headline sentiment is a keyword heuristic. It does not represent "
        "a full-article language-model analysis."
    )


# ============================================================
# SETTINGS
# ============================================================

elif page == "Settings":

    page_header(
        "Settings and data governance",
        "Provider configuration, security, persistence and application diagnostics.",
    )

    st.markdown("### Data provider")

    card_metric(
        "Configured market data provider",
        str(DATA_PROVIDER).upper(),
        "Provider availability and timestamps can vary.",
        THEME["blue"],
    )

    st.warning(
        "If yfinance is configured, it is an unofficial data source. "
        "Quotes may be delayed, incomplete, rate-limited or unavailable."
    )

    if st.button("Run provider diagnostics", type="primary"):

        try:
            st.json(provider_diagnostics())
        except Exception as exc:
            st.error(f"Diagnostics failed: {exc}")

    st.markdown("---")
    st.markdown("### Broker integration")

    st.info(
        "Broker order placement is disabled. A future Kotak Neo connection "
        "must be verified against official API documentation and account "
        "entitlements. Credentials must remain server-side."
    )

    st.markdown("---")
    st.markdown("### Database and deployment")

    st.write(
        "The current application uses SQLite for local watchlists, alerts "
        "and research notes. Streamlit Community Cloud does not guarantee "
        "persistence of local filesystem changes. A multi-user public "
        "deployment needs a persistent database and authentication."
    )

    st.markdown("---")
    st.markdown("### Data integrity")

    st.write(
        "Missing observations are not fabricated. Forecast outputs are "
        "estimates, not guaranteed results. Historical performance does "
        "not establish future returns."
    )

    st.markdown("---")
    st.markdown("### Cache")

    if st.button("Clear cached data"):
        st.cache_data.clear()
        st.success("Streamlit data cache cleared.")

    st.markdown("---")
    st.markdown("### Application information")

    st.write(f"**Application:** {APP_NAME}")
    st.write(f"**Version:** {APP_VERSION}")
    st.write(f"**Provider:** {DATA_PROVIDER}")
    st.write(f"**Runtime:** Python / Streamlit")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    f"{APP_NAME} · {APP_VERSION} · "
    "Indian equity research and quantitative analysis. "
    + DISCLAIMER
)
