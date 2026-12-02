
from __future__ import annotations

from datetime import datetime
import math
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
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=f"{APP_NAME} | Equity Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize()

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

dark = st.session_state.theme == "Dark"

C = {
    "bg": "#080D17" if dark else "#F4F7FB",
    "sidebar": "#0D1523" if dark else "#FFFFFF",
    "panel": "#111C2D" if dark else "#FFFFFF",
    "panel2": "#172438" if dark else "#EDF2F8",
    "border": "#26364C" if dark else "#DCE4EF",
    "text": "#EAF0F8" if dark else "#17243A",
    "muted": "#91A1B7" if dark else "#687991",
    "accent": "#36D6B2" if dark else "#07866F",
    "blue": "#73AEFF" if dark else "#1769AA",
    "green": "#36C99A",
    "red": "#F07878",
    "gold": "#E9B85D",
    "grid": "#26364C" if dark else "#E3EAF2",
}


# ============================================================
# GLOBAL DESIGN SYSTEM
# ============================================================

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --sv-bg: {C['bg']};
        --sv-sidebar: {C['sidebar']};
        --sv-panel: {C['panel']};
        --sv-panel2: {C['panel2']};
        --sv-border: {C['border']};
        --sv-text: {C['text']};
        --sv-muted: {C['muted']};
        --sv-accent: {C['accent']};
    }}

    html, body, [class*="css"] {{
        font-family: 'Manrope', sans-serif;
    }}

    .stApp {{
        background: var(--sv-bg);
        color: var(--sv-text);
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stSidebar"] {{
        background: var(--sv-sidebar);
        border-right: 1px solid var(--sv-border);
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.2rem;
    }}

    .block-container {{
        max-width: 1580px;
        padding-top: 1.6rem;
        padding-bottom: 3.5rem;
    }}

    h1, h2, h3 {{
        font-family: 'Manrope', sans-serif !important;
        color: var(--sv-text) !important;
        letter-spacing: -0.035em;
    }}

    h1 {{
        font-size: 2rem !important;
        font-weight: 800 !important;
    }}

    h2 {{
        font-size: 1.35rem !important;
        font-weight: 750 !important;
    }}

    h3 {{
        font-size: 1.05rem !important;
        font-weight: 750 !important;
    }}

    p, label, li {{
        color: var(--sv-text);
    }}

    [data-testid="stMetric"] {{
        background: var(--sv-panel);
        border: 1px solid var(--sv-border);
        border-radius: 13px;
        padding: 15px 17px;
        min-height: 108px;
    }}

    [data-testid="stMetricLabel"] p {{
        color: var(--sv-muted) !important;
        font-size: .70rem !important;
        font-weight: 800 !important;
        letter-spacing: .07em;
        text-transform: uppercase;
    }}

    [data-testid="stMetricValue"] {{
        font-family: 'DM Mono', monospace;
        font-size: 1.45rem !important;
        font-weight: 500;
    }}

    [data-testid="stMetricDelta"] {{
        font-family: 'DM Mono', monospace;
        font-size: .78rem !important;
    }}

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {{
        border: 1px solid var(--sv-border);
        border-radius: 12px;
        overflow: hidden;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        border-radius: 9px;
        min-height: 2.55rem;
        font-weight: 750;
        border: 1px solid var(--sv-border);
        transition: all .15s ease;
    }}

    .stButton > button[kind="primary"] {{
        background: var(--sv-accent);
        color: #061711;
        border: 0;
    }}

    .stButton > button:hover {{
        border-color: var(--sv-accent);
        transform: translateY(-1px);
    }}

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"],
    .stTextArea textarea {{
        border-radius: 9px !important;
    }}

    [data-testid="stExpander"] {{
        border: 1px solid var(--sv-border);
        border-radius: 11px;
        background: var(--sv-panel);
    }}

    hr {{
        border-color: var(--sv-border);
        opacity: .8;
    }}

    .sv-brand {{
        font-size: 1.24rem;
        font-weight: 850;
        letter-spacing: .055em;
        color: var(--sv-text);
    }}

    .sv-brand span {{
        color: var(--sv-accent);
    }}

    .sv-tagline {{
        font-size: .66rem;
        line-height: 1.6;
        color: var(--sv-muted);
        letter-spacing: .08em;
        text-transform: uppercase;
        margin-top: .35rem;
    }}

    .sv-kicker {{
        color: var(--sv-accent);
        font-size: .68rem;
        font-weight: 850;
        letter-spacing: .17em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }}

    .sv-subtitle {{
        color: var(--sv-muted);
        font-size: .88rem;
        margin-top: -.4rem;
        margin-bottom: 1.35rem;
    }}

    .sv-panel {{
        background: var(--sv-panel);
        border: 1px solid var(--sv-border);
        border-radius: 13px;
        padding: 16px 18px;
    }}

    .sv-status {{
        display: inline-block;
        padding: 4px 9px;
        border-radius: 20px;
        background: var(--sv-panel2);
        border: 1px solid var(--sv-border);
        color: var(--sv-muted);
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .07em;
    }}

    .sv-small {{
        color: var(--sv-muted);
        font-size: .75rem;
    }}

    .sv-number {{
        font-family: 'DM Mono', monospace;
        font-size: 1.2rem;
        font-weight: 500;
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
# SHARED HELPERS
# ============================================================

def storage_frame(data):
    """Convert SQLite storage output into a DataFrame safely."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if data is None:
        return pd.DataFrame()
    try:
        return pd.DataFrame(data)
    except (TypeError, ValueError):
        return pd.DataFrame()


def safe_symbol(raw, default="RELIANCE"):
    """Normalize a symbol without allowing blank input to crash a page."""
    value = str(raw or "").strip()
    if not value:
        value = default
    return normalize_symbol(value)


def get_symbol(key, default="RELIANCE"):
    raw = st.text_input(
        "NSE ticker",
        value=default,
        key=key,
        placeholder="Example: RELIANCE, TCS, INFY",
        help="Enter an NSE ticker. The app retrieves data from its configured provider.",
    )
    return safe_symbol(raw, default)


def header(title, subtitle, kicker="STOCKVISION AI / RESEARCH"):
    st.markdown(
        f"""
        <div class="sv-kicker">{kicker}</div>
        <h1>{title}</h1>
        <div class="sv-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def section(title, note=None):
    st.markdown(f"### {title}")
    if note:
        st.caption(note)


def fmt_inr(value):
    try:
        number = float(value)
        return f"₹{number:,.2f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def fmt_pct(value, signed=True):
    try:
        number = float(value)
        if not np.isfinite(number):
            return "—"
        return f"{number:+.2%}" if signed else f"{number:.2%}"
    except (TypeError, ValueError):
        return "—"


def fmt_number(value, digits=2):
    try:
        number = float(value)
        return f"{number:,.{digits}f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def load_history(symbol, period="2y"):
    with st.spinner(f"Loading historical data for {symbol}…"):
        frame = history(symbol, period)

    if frame is None or frame.empty:
        st.warning(
            f"No historical observations were returned for {symbol}. "
            "Check the ticker or try again later."
        )
        return None

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(set(frame.columns)):
        st.error("The selected data provider returned an incomplete OHLCV dataset.")
        return None

    return frame.dropna(subset=["Close"]).copy()


def chart_style(fig, height=420):
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=height,
        paper_bgcolor=C["panel"],
        plot_bgcolor=C["panel"],
        font=dict(
            family="Manrope",
            color=C["text"],
            size=11,
        ),
        margin=dict(l=12, r=12, t=48, b=12),
        xaxis=dict(
            showgrid=False,
            linecolor=C["border"],
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor=C["grid"],
            zeroline=False,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.10,
            x=0,
        ),
    )
    return fig


def price_chart(frame, title, overlays=True):
    enriched = enrich(frame)
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=enriched.index,
            open=enriched["Open"],
            high=enriched["High"],
            low=enriched["Low"],
            close=enriched["Close"],
            name="Price",
            increasing_line_color=C["green"],
            decreasing_line_color=C["red"],
        )
    )

    if overlays:
        for column in ["SMA_20", "SMA_50", "SMA_200", "EMA_21"]:
            if column in enriched.columns and enriched[column].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=enriched.index,
                        y=enriched[column],
                        name=column.replace("_", " "),
                        line=dict(width=1.3),
                    )
                )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
    )
    return chart_style(fig, 490)


def data_caption(frame, symbol):
    try:
        meta = status_for(symbol, frame)
        st.caption(
            f"Data source: {meta.provider} · "
            f"Latest observation: {meta.latest_timestamp or 'unavailable'} · "
            f"Status: {meta.status}. Provider data may be delayed."
        )
    except Exception:
        st.caption("Provider timestamp information is unavailable.")


def download_table(frame, filename):
    if frame is None or frame.empty:
        return
    st.download_button(
        "Download CSV",
        data=frame.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def safe_metric(col, label, value, delta=None):
    with col:
        st.metric(label, value, delta)


def get_watchlist_frame():
    return storage_frame(get_watchlist())


def get_alerts_frame():
    return storage_frame(get_alerts())


def get_notes_frame():
    return storage_frame(get_notes())


# ============================================================
# SIDEBAR / APP NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        '<div class="sv-brand">STOCK<span>VISION</span> AI</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sv-tagline">{APP_TAGLINE}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        NAVIGATION,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("PREFERENCES")

    selected_theme = st.selectbox(
        "Appearance",
        ["Dark", "Light"],
        index=0 if dark else 1,
    )

    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

    st.markdown("---")
    st.markdown(
        '<span class="sv-status">PUBLIC DATA MODE</span>',
        unsafe_allow_html=True,
    )
    st.caption("Research only · No broker order placement")
    st.caption(f"Version {APP_VERSION}")


# ============================================================
# 1. MARKET DASHBOARD
# ============================================================

if page == "Market Dashboard":
    header(
        "Market overview",
        "A consolidated view of Indian benchmark indices and your tracked equity universe.",
        "MARKET INTELLIGENCE / INDIA",
    )

    index_items = list(INDEX_SYMBOLS.items())
    index_columns = st.columns(min(len(index_items), 5))

    for i, (name, symbol) in enumerate(index_items):
        quote = latest_quote(symbol)
        if quote.get("available"):
            safe_metric(
                index_columns[i % len(index_columns)],
                name,
                fmt_inr(quote.get("close")),
                fmt_pct(quote.get("change")),
            )
        else:
            safe_metric(index_columns[i % len(index_columns)], name, "—", "Unavailable")

    st.caption(
        f"Retrieved {datetime.now().strftime('%d %b %Y · %H:%M')} "
        "local server time. Index timestamps may differ."
    )

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        section(
            "Tracked equity universe",
            "Saved watchlist when available; otherwise the configured sample universe.",
        )

        watch = get_watchlist_frame()
        if not watch.empty and "symbol" in watch.columns:
            symbols = watch["symbol"].dropna().astype(str).tolist()
        else:
            symbols = list(DEFAULT_UNIVERSE)

        rows = []
        for symbol in symbols[:25]:
            quote = latest_quote(symbol)
            if quote.get("available"):
                rows.append({
                    "Symbol": symbol.replace(".NS", ""),
                    "Last close": quote.get("close"),
                    "Daily change": quote.get("change"),
                    "Volume": quote.get("volume"),
                })

        if rows:
            table = pd.DataFrame(rows).sort_values(
                "Daily change",
                ascending=False,
                na_position="last",
            )
            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                    "Daily change": st.column_config.NumberColumn(format="%.2%"),
                    "Volume": st.column_config.NumberColumn(format="localized"),
                },
            )
        else:
            st.info("No tracked-universe quotes are currently available.")

    with right:
        section(
            "Benchmark performance",
            "Normalized price performance. Each index begins at 100.",
        )
        series = {}

        for name, symbol in index_items[:4]:
            frame = history(symbol, "6mo")
            if frame is not None and not frame.empty:
                series[name] = frame["Close"] / frame["Close"].iloc[0] * 100

        if series:
            fig = go.Figure()
            for name, values in series.items():
                fig.add_trace(
                    go.Scatter(
                        x=values.index,
                        y=values.values,
                        name=name,
                        mode="lines",
                    )
                )
            fig.update_layout(title="Six-month relative performance")
            st.plotly_chart(chart_style(fig, 370), use_container_width=True)
        else:
            st.info("Benchmark history is currently unavailable.")

    st.markdown("---")
    section("Market breadth")
    st.info(
        "Official exchange-wide advances, declines, sector breadth and "
        "gainers/losers require a verified exchange data feed. These values "
        "are not estimated from the sample universe."
    )
    st.caption(DISCLAIMER)


# ============================================================
# 2. EXPLORE STOCKS
# ============================================================

elif page == "Explore Stocks":
    header(
        "Explore equities",
        "Research an individual listed company using historical prices and available company information.",
    )

    top_left, top_right = st.columns([1, 2])
    with top_left:
        symbol = get_symbol("explore_symbol")

    with top_right:
        period = st.selectbox(
            "Historical range",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
            index=4,
            key="explore_period",
        )

    frame = load_history(symbol, period)

    if frame is not None:
        info = company_info(symbol)
        last = float(frame["Close"].iloc[-1])
        previous = float(frame["Close"].iloc[-2]) if len(frame) > 1 else np.nan
        daily_change = last / previous - 1 if previous else np.nan

        metrics = st.columns(5)
        safe_metric(metrics[0], "Last close", fmt_inr(last), fmt_pct(daily_change))
        safe_metric(metrics[1], "Market cap", fmt_number(info.get("marketCap"), 0))
        safe_metric(metrics[2], "Trailing P/E", fmt_number(info.get("trailingPE")))
        safe_metric(metrics[3], "52-week high", fmt_inr(info.get("fiftyTwoWeekHigh")))
        safe_metric(metrics[4], "52-week low", fmt_inr(info.get("fiftyTwoWeekLow")))

        st.plotly_chart(
            price_chart(frame, f"{symbol} · historical price structure"),
            use_container_width=True,
        )
        data_caption(frame, symbol)

        left, right = st.columns([1.4, 1], gap="large")
        with left:
            section("Company overview")
            st.write(
                info.get("longBusinessSummary")
                or "A company description is not available from the configured provider."
            )

        with right:
            section("Company profile")
            st.write(f"**Name:** {info.get('longName') or '—'}")
            st.write(f"**Sector:** {info.get('sector') or '—'}")
            st.write(f"**Industry:** {info.get('industry') or '—'}")
            st.write(f"**Exchange:** {info.get('exchange') or '—'}")

        if st.button("＋ Add to watchlist", type="primary"):
            add_watch(symbol, info.get("longName", ""))
            st.success(f"{symbol} added to your watchlist.")


# ============================================================
# 3. MARKET DATA EXPLORER
# ============================================================

elif page == "Market Data Explorer":
    header(
        "Market data explorer",
        "Inspect historical OHLCV observations, provider freshness and downloadable price history.",
    )

    a, b = st.columns([1, 2])
    with a:
        symbol = get_symbol("data_symbol")
    with b:
        period = st.selectbox(
            "Data range",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
            index=3,
            key="data_period",
        )

    frame = load_history(symbol, period)

    if frame is not None:
        data_caption(frame, symbol)

        metrics = st.columns(3)
        safe_metric(metrics[0], "Observations", f"{len(frame):,}")
        safe_metric(metrics[1], "First date", str(frame.index.min().date()))
        safe_metric(metrics[2], "Last date", str(frame.index.max().date()))

        section("Historical observations")
        st.dataframe(
            frame.sort_index(ascending=False),
            use_container_width=True,
        )
        download_table(frame, f"{symbol.replace('.', '_')}_ohlcv.csv")


# ============================================================
# 4. TECHNICAL ANALYSIS
# ============================================================

elif page == "Technical Analysis":
    header(
        "Technical analysis",
        "Trend, momentum, volatility, volume and price-structure indicators.",
    )

    symbol = get_symbol("technical_symbol")
    frame = load_history(symbol, "3y")

    if frame is not None:
        enriched = enrich(frame)
        latest = enriched.iloc[-1]

        st.plotly_chart(
            price_chart(frame, f"{symbol} · price and moving averages"),
            use_container_width=True,
        )

        indicator_names = [
            ("RSI 14", "RSI_14"),
            ("MACD", "MACD"),
            ("ATR 14", "ATR_14"),
            ("ADX 14", "ADX_14"),
            ("SMA 50", "SMA_50"),
            ("SMA 200", "SMA_200"),
        ]

        metric_cols = st.columns(6)
        for col, (label, key) in zip(metric_cols, indicator_names):
            value = latest.get(key, np.nan)
            display = fmt_inr(value) if key in ("ATR_14", "SMA_50", "SMA_200") else fmt_number(value)
            safe_metric(col, label, display)

        section("Momentum and volume")
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.4, 0.3, 0.3],
        )

        if "RSI_14" in enriched:
            fig.add_trace(
                go.Scatter(x=enriched.index, y=enriched["RSI_14"], name="RSI 14"),
                row=1, col=1,
            )
            fig.add_hline(y=70, line_dash="dot", row=1, col=1)
            fig.add_hline(y=30, line_dash="dot", row=1, col=1)

        if "MACD" in enriched:
            fig.add_trace(
                go.Scatter(x=enriched.index, y=enriched["MACD"], name="MACD"),
                row=2, col=1,
            )
        if "MACD_SIGNAL" in enriched:
            fig.add_trace(
                go.Scatter(x=enriched.index, y=enriched["MACD_SIGNAL"], name="Signal"),
                row=2, col=1,
            )
        fig.add_trace(
            go.Bar(x=enriched.index, y=enriched["Volume"], name="Volume"),
            row=3, col=1,
        )

        st.plotly_chart(chart_style(fig, 640), use_container_width=True)

        support = pivot_levels(frame)
        breakout = breakout_state(frame)
        signals = signal_summary(enriched)

        a, b, c = st.columns(3)
        safe_metric(a, "20-day support", fmt_inr(support.get("support")))
        safe_metric(b, "20-day resistance", fmt_inr(support.get("resistance")))
        safe_metric(c, "Breakout state", breakout.get("state", "—"))

        st.subheader(
            f"Technical condition · {signals.get('bias', 'Unavailable')}"
        )
        st.caption(
            f"Rule-based score: {signals.get('score', '—')} / "
            f"{signals.get('max_score', '—')}"
        )
        for reason in signals.get("reasons", []):
            st.write(f"• {reason}")

        section("Recent candlestick labels")
        patterns = candle_patterns(frame).tail(15)
        if "PATTERN" in patterns.columns:
            st.dataframe(
                patterns[["Open", "High", "Low", "Close", "PATTERN"]],
                use_container_width=True,
            )
        else:
            st.dataframe(patterns, use_container_width=True)


# ============================================================
# 5. FUNDAMENTAL ANALYSIS
# ============================================================

elif page == "Fundamental Analysis":
    header(
        "Fundamental analysis",
        "Company ratios, available financial statements, growth and transparent health scoring.",
    )

    symbol = get_symbol("fund_symbol")
    snap = fundamentals_snapshot(symbol) or {}

    if not snap.get("sector") and not snap.get("company"):
        st.warning("The provider did not return a complete fundamental profile for this ticker.")

    st.subheader(snap.get("company") or symbol)

    score = financial_health_score(snap) or {}
    score_value = score.get("score", np.nan)

    left, right = st.columns([1, 2], gap="large")

    with left:
        score_display = (
            f"{score_value:.0f}/100"
            if score_value is not None and np.isfinite(score_value)
            else "Not assessed"
        )
        st.metric("Heuristic health score", score_display)
        st.caption(
            f"{score.get('passed_checks', 0)} passed of "
            f"{score.get('available_checks', 0)} available checks. "
            "This is not a credit rating."
        )
        st.write(f"**Sector:** {snap.get('sector') or '—'}")
        st.write(f"**Industry:** {snap.get('industry') or '—'}")

    with right:
        fields = [
            "Market capitalization", "Trailing P/E", "Forward P/E",
            "Price / book", "EPS (TTM)", "ROE", "ROA",
            "Operating margin", "Profit margin", "Gross margin",
            "Debt / equity", "Current ratio", "Revenue growth",
            "Earnings growth", "Dividend yield", "Free cash flow",
        ]

        percentage_fields = {
            "ROE", "ROA", "Operating margin", "Profit margin",
            "Gross margin", "Revenue growth", "Earnings growth",
            "Dividend yield",
        }

        cols = st.columns(4)
        for index, label in enumerate(fields):
            value = snap.get(label)
            if value is None or not np.isfinite(value):
                display = "—"
            elif label in percentage_fields:
                display = fmt_pct(value, signed=False)
            else:
                display = fmt_number(value)

            with cols[index % 4]:
                st.metric(label, display)

    section("Statement-derived growth")
    growth = statement_growth(symbol)
    if growth:
        st.dataframe(pd.DataFrame([growth]), use_container_width=True)

    statement_data = statements(symbol) or {}
    for key, title in [
        ("income", "Income statement"),
        ("balance", "Balance sheet"),
        ("cashflow", "Cash flow statement"),
    ]:
        with st.expander(title):
            table = statement_data.get(key, pd.DataFrame())
            if table is None or table.empty:
                st.info("This statement is not available from the current provider.")
            else:
                st.dataframe(table, use_container_width=True)

    with st.expander("Ratio definitions and limitations"):
        for name, description in ratio_explanations().items():
            st.write(f"**{name}:** {description}")

    st.caption(
        "Unavailable ratios are left blank rather than estimated. "
        "Verify provider data against audited company filings."
    )


# ============================================================
# 6. COMPANY COMPARISON
# ============================================================

elif page == "Company Comparison":
    header(
        "Company comparison",
        "Compare companies across price performance, profitability, growth and valuation.",
    )

    raw = st.text_input(
        "Enter 2–5 NSE tickers, separated by commas",
        "RELIANCE,TCS,HDFCBANK,ICICIBANK",
        key="comparison_symbols",
    )

    symbols = []
    for item in raw.split(","):
        if item.strip():
            try:
                symbols.append(normalize_symbol(item.strip()))
            except ValueError:
                st.warning(f"Skipped invalid ticker: {item}")

    symbols = list(dict.fromkeys(symbols))[:5]

    if len(symbols) < 2:
        st.info("Enter at least two valid tickers to compare.")
    else:
        with st.spinner("Collecting comparable company data…"):
            frame = peer_table(symbols)

        if frame is None or frame.empty:
            st.warning("The provider did not return enough comparable data.")
        else:
            display_columns = [
                "symbol", "company", "Last close", "1Y price return",
                "Market capitalization", "Trailing P/E", "Forward P/E",
                "ROE", "Operating margin", "Profit margin",
                "Debt / equity", "Revenue growth", "Financial health score",
            ]
            visible = [column for column in display_columns if column in frame.columns]
            st.dataframe(
                frame[visible],
                use_container_width=True,
                hide_index=True,
            )

            price_series = {}
            for item in symbols:
                hist = history(item, "1y")
                if hist is not None and not hist.empty:
                    price_series[item] = hist["Close"] / hist["Close"].iloc[0] * 100

            if price_series:
                fig = go.Figure()
                for name, values in price_series.items():
                    fig.add_trace(
                        go.Scatter(x=values.index, y=values.values, name=name)
                    )
                fig.update_layout(title="Relative price performance · first observation = 100")
                st.plotly_chart(chart_style(fig), use_container_width=True)

        st.caption(
            "Ratios may not be directly comparable across sectors. "
            "The health score is heuristic and is not an investment recommendation."
        )


# ============================================================
# 7. AI FORECASTING
# ============================================================

elif page == "AI Forecasting":
    header(
        "Forecasting laboratory",
        "Chronological model evaluation using historical market features.",
    )

    a, b, c = st.columns(3)
    with a:
        symbol = get_symbol("forecast_symbol")
    with b:
        horizon = st.selectbox("Forecast horizon", [5, 21, 63], index=1)
    with c:
        model = st.selectbox(
            "Estimator",
            ["Random Forest", "Extra Trees", "Gradient Boosting", "Ridge"],
        )

    frame = load_history(symbol, "10y")

    if frame is not None and st.button("Run model evaluation", type="primary"):
        try:
            with st.spinner("Training and evaluating the model…"):
                result = evaluate_forecast(frame, symbol, horizon, model)

            cols = st.columns(5)
            safe_metric(cols[0], "Last close", fmt_inr(result.last_close))
            safe_metric(
                cols[1], "Model estimate",
                fmt_inr(result.forecast_price),
                fmt_pct(result.forecast_return),
            )
            safe_metric(cols[2], "Holdout MAE", fmt_inr(result.mae))
            safe_metric(cols[3], "Baseline MAE", fmt_inr(result.baseline_mae))
            safe_metric(
                cols[4], "Directional accuracy",
                fmt_pct(result.directional_accuracy, signed=False),
            )

            st.warning(
                "The residual band is empirical and based on holdout errors. "
                "It is not a calibrated prediction interval or a probability guarantee."
            )
            st.write(
                f"Empirical residual band: **{fmt_inr(result.empirical_low)} "
                f"to {fmt_inr(result.empirical_high)}**"
            )

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=result.evaluation.index,
                    y=result.evaluation.actual,
                    name="Actual forward return",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=result.evaluation.index,
                    y=result.evaluation.predicted,
                    name="Predicted forward return",
                )
            )
            st.plotly_chart(chart_style(fig), use_container_width=True)

            st.caption(
                f"{result.holdout_size} holdout observations · "
                f"{result.model} · {result.horizon} trading days."
            )

            if result.feature_importance is not None and not result.feature_importance.empty:
                importance = result.feature_importance.sort_values("importance")
                fig = go.Figure(
                    go.Bar(
                        x=importance["importance"],
                        y=importance["feature"],
                        orientation="h",
                    )
                )
                fig.update_layout(title="Model feature importance")
                st.plotly_chart(chart_style(fig, 360), use_container_width=True)

            with st.expander("Walk-forward evaluation"):
                folds = walk_forward_evaluation(
                    frame,
                    horizon,
                    model,
                    min_train=250,
                    step=30,
                    max_folds=10,
                )
                st.dataframe(folds, use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Forecast evaluation could not be completed: {exc}")


# ============================================================
# 8. VALUATION CENTRE
# ============================================================

elif page == "Valuation Centre":
    header(
        "Valuation centre",
        "Explore transparent earnings-multiple scenarios and a simplified discounted cash-flow model.",
    )

    symbol = get_symbol("valuation_symbol")
    info = company_info(symbol) or {}
    eps = info.get("trailingEps")
    price_history = history(symbol, "5d")
    spot = (
        float(price_history["Close"].iloc[-1])
        if price_history is not None and not price_history.empty
        else np.nan
    )

    if eps is None or not np.isfinite(eps) or eps <= 0:
        st.warning(
            "Positive trailing EPS is unavailable. EPS-multiple scenarios "
            "cannot be calculated for this company."
        )
    else:
        cols = st.columns(2)
        safe_metric(cols[0], "Trailing EPS", fmt_inr(eps))
        safe_metric(cols[1], "Latest available close", fmt_inr(spot))

        years = st.slider("Projection period · years", 1, 10, 5)

        a, b, c = st.columns(3)
        bear_growth = a.number_input("Bear EPS CAGR (%)", -40.0, 60.0, -5.0)
        base_growth = b.number_input("Base EPS CAGR (%)", -40.0, 80.0, 10.0)
        bull_growth = c.number_input("Bull EPS CAGR (%)", -40.0, 100.0, 18.0)

        a, b, c = st.columns(3)
        bear_pe = a.number_input("Bear exit P/E", 1.0, 100.0, 12.0)
        base_pe = b.number_input("Base exit P/E", 1.0, 100.0, 20.0)
        bull_pe = c.number_input("Bull exit P/E", 1.0, 150.0, 28.0)

        result = eps_multiple_scenarios(
            eps,
            spot,
            years,
            {
                "Bear": (bear_growth, bear_pe),
                "Base": (base_growth, base_pe),
                "Bull": (bull_growth, bull_pe),
            },
        )

        st.dataframe(result, use_container_width=True, hide_index=True)

    st.markdown("---")
    section(
        "Discounted cash-flow calculator",
        "Enter normalized cash flow, debt and share count using consistent currency units.",
    )

    with st.form("dcf_form"):
        a, b = st.columns(2)
        with a:
            fcf = st.number_input("Current free cash flow", min_value=0.0, value=1000.0)
            growth = st.number_input("Annual FCF growth (%)", value=8.0) / 100
            discount = st.number_input("Discount rate (%)", value=12.0) / 100
        with b:
            terminal = st.number_input("Terminal growth (%)", value=4.0) / 100
            years_dcf = st.number_input("Forecast years", 1, 15, 5)
            net_debt = st.number_input("Net debt", value=0.0)
            shares = st.number_input(
                "Shares outstanding",
                min_value=0.000001,
                value=100.0,
            )

        run_dcf = st.form_submit_button("Calculate DCF", type="primary")

    if run_dcf:
        try:
            result = dcf_value(
                fcf, growth, discount, terminal,
                int(years_dcf), net_debt, shares,
            )
            st.json(result)

            sensitivity = dcf_sensitivity(
                fcf, growth, discount, terminal,
                int(years_dcf), net_debt, shares,
            )
            st.dataframe(sensitivity, use_container_width=True)
        except Exception as exc:
            st.error(f"DCF calculation failed: {exc}")


# ============================================================
# 9. RISK ANALYSIS
# ============================================================

elif page == "Risk Analysis":
    header(
        "Risk analytics",
        "Historical volatility, drawdown, return distribution and benchmark-relative risk.",
    )

    a, b = st.columns([1, 2])
    with a:
        symbol = get_symbol("risk_symbol")
    with b:
        period = st.selectbox(
            "Lookback period",
            ["6mo", "1y", "2y", "5y", "10y"],
            index=3,
        )

    frame = load_history(symbol, period)

    if frame is not None:
        benchmark_symbol = st.selectbox(
            "Benchmark index",
            ["^NSEI", "^NSEBANK", "^BSESN"],
        )
        benchmark = history(benchmark_symbol, period)

        metrics = risk_metrics(
            frame["Close"],
            benchmark["Close"] if benchmark is not None and not benchmark.empty else None,
        )

        cols = st.columns(4)
        for i, (name, value) in enumerate(metrics.items()):
            with cols[i % 4]:
                st.metric(name, fmt_pct(value))

        returns = frame["Close"].pct_change().dropna()
        wealth = (1 + returns).cumprod()
        drawdown = wealth / wealth.cummax() - 1

        fig = go.Figure(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                fill="tozeroy",
                name="Drawdown",
                line=dict(color=C["red"]),
            )
        )
        fig.update_layout(title="Historical drawdown", yaxis_tickformat=".0%")
        st.plotly_chart(chart_style(fig), use_container_width=True)

        fig = go.Figure(
            go.Histogram(x=returns, nbinsx=50, name="Daily returns")
        )
        fig.update_layout(title="Daily return distribution", xaxis_tickformat=".0%")
        st.plotly_chart(chart_style(fig), use_container_width=True)

        st.caption(
            "Historical risk is not a forecast. Value-at-Risk is a historical "
            "quantile, not a maximum-loss bound."
        )


# ============================================================
# 10. TRADING PLANNER
# ============================================================

elif page == "Trading Planner":
    header(
        "Trading planner",
        "Illustrative stop, target and position sizing using a defined risk budget.",
    )

    symbol = get_symbol("planner_symbol")
    frame = load_history(symbol, "1y")

    if frame is not None:
        enriched = enrich(frame)
        latest = enriched.iloc[-1]

        a, b, c = st.columns(3)
        entry = a.number_input(
            "Planned entry · ₹",
            min_value=0.01,
            value=float(latest["Close"]),
        )
        capital = b.number_input(
            "Capital · ₹",
            min_value=1000.0,
            value=100000.0,
            step=5000.0,
        )
        risk_pct = c.number_input(
            "Risk budget · %",
            min_value=0.1,
            max_value=5.0,
            value=1.0,
            step=0.1,
        )

        atr_value = latest.get("ATR_14", np.nan)
        if pd.isna(atr_value) or atr_value <= 0:
            st.warning("ATR is unavailable. A stop level cannot be calculated.")
        else:
            atr_multiple = st.slider("ATR stop multiple", 0.5, 5.0, 2.0, 0.25)
            direction = st.radio(
                "Position direction",
                ["Long", "Short"],
                horizontal=True,
            )
            reward_multiple = st.slider("Reward multiple", 1.0, 5.0, 2.0, 0.25)

            stop = (
                entry - float(atr_value) * atr_multiple
                if direction == "Long"
                else entry + float(atr_value) * atr_multiple
            )

            try:
                levels = trade_levels(entry, stop, reward_multiple)
                size = position_size(capital, risk_pct, entry, stop, 100)

                target = (
                    levels["target"]
                    if direction == "Long"
                    else entry + (entry - stop) * reward_multiple
                )

                cols = st.columns(4)
                safe_metric(cols[0], "Illustrative stop", fmt_inr(stop))
                safe_metric(cols[1], "Illustrative target", fmt_inr(target))
                safe_metric(cols[2], "Position quantity", f"{size['quantity']:,}")
                safe_metric(cols[3], "Notional value", fmt_inr(size["notional"]))

                st.write(
                    f"Risk budget: **{fmt_inr(size['risk_budget'])}** · "
                    f"Planned loss at stop: **{fmt_inr(size['planned_loss'])}**"
                )

            except Exception as exc:
                st.error(f"Position sizing failed: {exc}")

        st.warning(
            "Illustrative calculations only. Excludes charges, slippage, "
            "liquidity, taxes, gap risk, portfolio correlation and margin rules. "
            "No order is placed."
        )


# ============================================================
# 11. AI STOCK SCANNER
# ============================================================

elif page == "AI Stock Scanner":
    header(
        "Equity scanner",
        "Rank a selected universe using configurable, coverage-dependent factor weights.",
    )

    raw = st.text_area(
        "NSE ticker universe · comma separated",
        ",".join(str(x).replace(".NS", "") for x in DEFAULT_UNIVERSE),
        height=95,
    )

    st.caption("The scan is limited to the symbols entered here and supported by the data provider.")

    a, b, c = st.columns(3)
    wt = a.slider("Technical weight", 0.0, 1.0, 0.25)
    wm = b.slider("Momentum weight", 0.0, 1.0, 0.20)
    wg = c.slider("Growth weight", 0.0, 1.0, 0.15)

    a, b, c = st.columns(3)
    wp = a.slider("Profitability weight", 0.0, 1.0, 0.15)
    wv = b.slider("Valuation weight", 0.0, 1.0, 0.15)
    wr = c.slider("Risk weight", 0.0, 1.0, 0.10)

    if st.button("Run factor scan", type="primary"):
        symbols = []

        for item in raw.split(","):
            if item.strip():
                try:
                    symbols.append(normalize_symbol(item.strip()))
                except ValueError:
                    pass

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

            with st.spinner(f"Scanning {len(symbols)} tickers…"):
                result = rank_universe(symbols, weights)

            if result is None or result.empty:
                st.info("No sufficient provider data was returned for this scan.")
            else:
                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "Scores are heuristic and depend on available provider fields. "
                    "They are not investment recommendations."
                )


# ============================================================
# 12. WATCHLIST & ALERTS
# ============================================================

elif page == "Watchlist & Alerts":
    header(
        "Watchlist and alerts",
        "Manage saved tickers, threshold alerts and research notes.",
    )

    section("Your watchlist")

    with st.form("watch_add_form"):
        a, b = st.columns([1, 2])
        with a:
            raw_watch = st.text_input("NSE ticker", "RELIANCE")
        with b:
            label = st.text_input("Company label (optional)", "")
        add_submitted = st.form_submit_button("Add to watchlist", type="primary")

    if add_submitted:
        try:
            add_watch(safe_symbol(raw_watch), label)
            st.success("Watchlist updated.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not add ticker: {exc}")

    watch = get_watchlist_frame()

    if watch.empty or "symbol" not in watch.columns:
        st.info("Your watchlist is empty. Add a ticker above.")
    else:
        rows = []
        for _, item in watch.iterrows():
            symbol = str(item.get("symbol", ""))
            quote = latest_quote(symbol)
            rows.append({
                "Symbol": symbol,
                "Label": item.get("label", ""),
                "Last close": quote.get("close", np.nan),
                "Daily change": quote.get("change", np.nan),
            })

        watch_table = pd.DataFrame(rows)
        st.dataframe(watch_table, use_container_width=True, hide_index=True)

        if not watch.empty:
            remove_symbol = st.selectbox(
                "Select ticker to remove",
                watch["symbol"].astype(str).tolist(),
            )
            if st.button("Remove selected ticker"):
                remove_watch(remove_symbol)
                st.rerun()

    st.markdown("---")
    section("Create a price or RSI alert")

    with st.form("new_alert_form"):
        a, b, c = st.columns(3)
        alert_symbol_raw = a.text_input("Alert ticker", "TCS")
        alert_type = b.selectbox("Alert type", ["price", "rsi"])
        operator = c.selectbox("Condition", ["above", "below"])
        threshold = st.number_input("Threshold", value=1000.0)
        alert_submit = st.form_submit_button("Save alert")

    if alert_submit:
        try:
            create_alert(
                safe_symbol(alert_symbol_raw),
                alert_type,
                operator,
                threshold,
            )
            st.success("Alert saved.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save alert: {exc}")

    alerts = get_alerts_frame()

    if not alerts.empty:
        section("Saved alerts")

        for _, alert in alerts.iterrows():
            symbol = str(alert.get("symbol", ""))
            hist = history(symbol, "5d")
            enriched = enrich(hist) if hist is not None and not hist.empty else pd.DataFrame()

            price = (
                float(hist["Close"].iloc[-1])
                if hist is not None and not hist.empty
                else np.nan
            )
            rsi_value = (
                float(enriched["RSI_14"].iloc[-1])
                if not enriched.empty
                and "RSI_14" in enriched
                and pd.notna(enriched["RSI_14"].iloc[-1])
                else None
            )

            try:
                triggered = evaluate_alert(alert.to_dict(), price, rsi_value)
            except Exception:
                triggered = False

            alert_id = alert.get("id")
            with st.container(border=True):
                a, b, c = st.columns([3, 2, 1])
                with a:
                    st.write(
                        f"**{symbol}** · {alert.get('alert_type')} "
                        f"{alert.get('operator')} {alert.get('threshold')}"
                    )
                    st.caption(f"Current price: {fmt_inr(price)}")
                with b:
                    st.write("TRIGGERED" if triggered else "Not triggered")
                    st.caption("Evaluated when this page is opened or refreshed")
                with c:
                    if st.button("Delete", key=f"delete_alert_{alert_id}"):
                        delete_alert(int(alert_id))
                        st.rerun()

    st.markdown("---")
    section("Research notes")

    with st.form("research_note_form"):
        note_symbol_raw = st.text_input("Note ticker", "RELIANCE")
        note_title = st.text_input("Note title")
        note_body = st.text_area("Research note", height=120)
        note_submit = st.form_submit_button("Save research note")

    if note_submit:
        if not note_title.strip() or not note_body.strip():
            st.warning("Enter both a note title and note content.")
        else:
            try:
                save_note(safe_symbol(note_symbol_raw), note_title, note_body)
                st.success("Research note saved.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save note: {exc}")

    notes = get_notes_frame()
    if not notes.empty:
        st.dataframe(notes, use_container_width=True, hide_index=True)

    st.caption(
        "Alerts are evaluated when the page is refreshed; they are not a "
        "continuous notification service. Local SQLite persistence on a "
        "public cloud deployment is not guaranteed."
    )


# ============================================================
# 13. NEWS & SENTIMENT
# ============================================================

elif page == "News & Sentiment":
    header(
        "News and sentiment",
        "Review available headlines with source attribution and transparent keyword-based sentiment labels.",
    )

    a, b = st.columns([2, 1])
    with a:
        query = st.text_input("Company, ticker or market topic", "Reliance Industries")
    with b:
        limit = st.slider("Maximum headlines", 5, 40, 20)

    if st.button("Fetch headlines", type="primary"):
        with st.spinner("Retrieving RSS headlines…"):
            items = fetch_news(query, limit)

        if not items:
            st.info("No headlines were returned by the configured RSS sources.")

        for item in items:
            with st.container(border=True):
                left, right = st.columns([5, 1])

                with left:
                    st.markdown(f"**{item.get('title', 'Untitled headline')}**")
                    st.caption(
                        f"{item.get('source', 'Unknown source')} · "
                        f"{item.get('published', 'Publication time unavailable')}"
                    )
                    link = item.get("link")
                    if link:
                        st.markdown(f"[Read original article]({link})")

                with right:
                    st.write(f"**{str(item.get('label', 'neutral')).upper()}**")

                positive = item.get("positive_terms", [])
                negative = item.get("negative_terms", [])

                st.caption(
                    f"Positive keyword matches: {', '.join(positive) or 'None'} · "
                    f"Negative keyword matches: {', '.join(negative) or 'None'}"
                )

    st.caption(
        "Sentiment is a headline keyword heuristic, not an AI assessment of "
        "the full article. Publisher coverage and timestamps may vary."
    )


# ============================================================
# 14. SETTINGS
# ============================================================

elif page == "Settings":
    header(
        "Settings and data governance",
        "Review provider configuration, deployment constraints and data integrity rules.",
    )

    section("Market data provider")
    st.markdown(
        f'<div class="sv-panel"><b>Configured provider</b><br>'
        f'<span class="sv-number">{DATA_PROVIDER}</span></div>',
        unsafe_allow_html=True,
    )

    st.warning(
        "Yahoo Finance through yfinance is an unofficial data source. "
        "It may be delayed, incomplete, rate-limited or unavailable. "
        "Do not describe it as a guaranteed live NSE feed."
    )

    if st.button("Check provider connectivity", type="primary"):
        try:
            st.json(provider_diagnostics())
        except Exception as exc:
            st.error(f"Provider diagnostics failed: {exc}")

    st.markdown("---")
    section("Broker integration")
    st.write(
        "Kotak Neo is not enabled in this public build. Integration must be "
        "verified against current official API documentation, account "
        "entitlements and secure server-side credential handling. Never put "
        "broker API keys, MPIN or TOTP secrets in source code or a public repository."
    )

    section("Storage and persistence")
    st.write(
        "SQLite is used for watchlists, alerts and research notes. "
        "Streamlit Community Cloud local filesystem persistence is not "
        "guaranteed. A multi-user public service needs a persistent external "
        "database and appropriate user authentication."
    )

    section("Data integrity")
    st.write(
        "Missing values remain missing. The app does not fabricate prices, "
        "financial statements, official exchange breadth, forecast accuracy "
        "or investment returns."
    )

    section("Security")
    st.write(
        "This application does not place broker orders or request brokerage "
        "credentials from visitors."
    )

    if st.button("Clear cached market data"):
        st.cache_data.clear()
        st.success("Streamlit data cache cleared.")

    st.markdown("---")
    st.caption(DISCLAIMER)


# ============================================================
# GLOBAL FOOTER
# ============================================================

st.markdown("---")
st.caption(
    f"{APP_NAME} {APP_VERSION} · {APP_TAGLINE} · "
    "Market data may be delayed or incomplete. " + DISCLAIMER
)
