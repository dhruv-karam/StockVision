
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    APP_NAME,
    APP_VERSION,
    APP_TAGLINE,
    NAVIGATION,
    INDEX_SYMBOLS,
    DEFAULT_UNIVERSE,
    DISCLAIMER,
    DATA_PROVIDER,
)

from market_data import (
    history,
    company_info,
    statements,
    normalize_symbol,
    status_for,
    latest_quote,
    provider_diagnostics,
)

from technical import (
    enrich,
    candle_patterns,
    pivot_levels,
    breakout_state,
    signal_summary,
    indicator_snapshot,
)

from fundamentals import (
    fundamentals_snapshot,
    financial_health_score,
    statement_growth,
    peer_table,
    ratio_explanations,
)

from quant_engine import (
    evaluate_forecast,
    walk_forward_evaluation,
    risk_metrics,
    simulate_moving_average_strategy,
    position_size,
)

from valuation import (
    eps_multiple_scenarios,
    dcf_value,
    dcf_sensitivity,
    trade_levels,
)

from intelligence import (
    fetch_news,
    rank_universe,
)

from storage import (
    initialize,
    add_watch,
    remove_watch,
    get_watchlist,
    create_alert,
    get_alerts,
    set_alert_active,
    delete_alert,
    save_note,
    get_notes,
    evaluate_alert,
)


# ============================================================
# STORAGE COMPATIBILITY
# ============================================================

def storage_frame(data):
    """
    Convert storage results into a Pandas DataFrame.

    Supports:
    - Pandas DataFrame
    - List of dictionaries
    - Empty or missing results
    """

    if isinstance(data, pd.DataFrame):
        return data.copy()

    if data is None:
        return pd.DataFrame()

    try:
        return pd.DataFrame(data)
    except (TypeError, ValueError):
        return pd.DataFrame()


# ============================================================
# APPLICATION INITIALIZATION
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize()

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

dark = st.session_state.theme == "Dark"

palette = {
    "bg": "#080D18" if dark else "#F3F6FB",
    "panel": "#101827" if dark else "#FFFFFF",
    "panel2": "#162235" if dark else "#EAF0F7",
    "border": "#28364B" if dark else "#DCE4EF",
    "text": "#E8EEF8" if dark else "#17243A",
    "muted": "#91A1B8" if dark else "#687991",
    "accent": "#48C8B3" if dark else "#087F73",
    "blue": "#68A9FF" if dark else "#1769AA",
    "red": "#F07878",
    "green": "#48C9A0",
    "gold": "#E8B65B",
    "grid": "#28364B" if dark else "#E1E8F0",
}


# ============================================================
# GLOBAL STYLING
# ============================================================

st.markdown(
    f"""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap'
);

:root {{
    --bg: {palette['bg']};
    --panel: {palette['panel']};
    --border: {palette['border']};
    --text: {palette['text']};
    --muted: {palette['muted']};
    --accent: {palette['accent']};
}}

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
}}

.stApp {{
    background: var(--bg);
    color: var(--text);
}}

[data-testid="stSidebar"] {{
    background: var(--panel);
    border-right: 1px solid var(--border);
}}

.block-container {{
    max-width: 1680px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}}

h1 {{
    font-size: 1.7rem !important;
    font-weight: 800 !important;
    letter-spacing: -.045em;
}}

h2 {{
    font-size: 1.12rem !important;
    font-weight: 750 !important;
}}

div[data-testid="stMetric"] {{
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 13px 15px;
    border-radius: 12px;
}}

div[data-testid="stMetricLabel"] p {{
    color: var(--muted) !important;
    font-size: .68rem !important;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
}}

div[data-testid="stMetricValue"] {{
    font-family: 'DM Mono', monospace;
    font-size: 1.35rem !important;
}}

.stButton>button,
.stDownloadButton>button {{
    border-radius: 8px;
    border: 1px solid var(--border);
    font-weight: 650;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}}

hr {{
    border-color: var(--border);
}}

.svbrand {{
    font-size: 1.22rem;
    font-weight: 850;
    letter-spacing: .07em;
}}

.svbrand b {{
    color: var(--accent);
}}

.kicker {{
    font-size: .65rem;
    letter-spacing: .17em;
    text-transform: uppercase;
    color: var(--accent);
    font-weight: 800;
}}

.subtitle {{
    color: var(--muted);
    font-size: .82rem;
    margin-bottom: 1rem;
}}

.panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 17px;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# REUSABLE INTERFACE FUNCTIONS
# ============================================================

def header(title, subtitle, kicker="RESEARCH WORKSPACE"):
    st.markdown(
        f"<div class='kicker'>{title if False else kicker}</div>"
        f"<h1>{title}</h1>"
        f"<div class='subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def section(title, note=""):
    st.markdown(f"### {title}")

    if note:
        st.caption(note)


def fmt_inr(x):
    try:
        value = float(x)

        if np.isfinite(value):
            return f"₹{value:,.2f}"

        return "—"

    except (TypeError, ValueError):
        return "—"


def fmt_pct(x):
    try:
        value = float(x)

        if np.isfinite(value):
            return f"{value:+.2%}"

        return "—"

    except (TypeError, ValueError):
        return "—"


def get_symbol(key, default="RELIANCE"):
    raw = st.text_input(
        "NSE ticker or Yahoo symbol",
        default,
        key=key,
    )

    return normalize_symbol(raw)


def load(symbol, period="2y"):
    with st.spinner(f"Retrieving {symbol} history…"):
        frame = history(symbol, period)

    if frame is None or frame.empty:
        st.error(
            f"No observations returned for {symbol}. "
            "Check the symbol or retry later."
        )
        return None

    return frame


def chart_style(fig, height=420):
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=height,
        paper_bgcolor=palette["panel"],
        plot_bgcolor=palette["panel"],
        font=dict(
            family="DM Sans",
            color=palette["text"],
            size=11,
        ),
        margin=dict(
            l=10,
            r=10,
            t=42,
            b=10,
        ),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=palette["grid"]),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.08,
            x=0,
        ),
    )

    return fig


def price_chart(frame, title, overlays=True):
    d = enrich(frame)

    fig = go.Figure(
        go.Candlestick(
            x=d.index,
            open=d.Open,
            high=d.High,
            low=d.Low,
            close=d.Close,
            name="OHLC",
            increasing_line_color=palette["green"],
            decreasing_line_color=palette["red"],
        )
    )

    if overlays:
        for col in [
            "SMA_20",
            "SMA_50",
            "SMA_200",
            "EMA_21",
        ]:
            if col in d and d[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=d.index,
                        y=d[col],
                        name=col.replace("_", " "),
                        line=dict(width=1.3),
                    )
                )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
    )

    return chart_style(fig, 500)


def data_caption(frame, symbol):
    meta = status_for(symbol, frame)

    st.caption(
        f"Source: {meta.provider} · "
        f"Latest observation: "
        f"{meta.latest_timestamp or 'unavailable'} · "
        f"{meta.status}; not guaranteed real-time."
    )


def dataframe_download(frame, name):
    st.download_button(
        "Download table",
        frame.to_csv(index=True).encode("utf-8"),
        file_name=name,
        mime="text/csv",
    )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        "<div class='svbrand'>STOCK<b>VISION</b> AI</div>",
        unsafe_allow_html=True,
    )

    st.caption(APP_TAGLINE.upper())
    st.markdown("---")

    st.caption("NAVIGATION")

    page = st.radio(
        "Workspace",
        NAVIGATION,
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.session_state.theme = st.selectbox(
        "Appearance",
        ["Dark", "Light"],
        index=0 if dark else 1,
    )

    st.caption("PUBLIC DATA MODE")
    st.caption("No broker order placement")

    st.markdown("---")
    st.caption(f"Version {APP_VERSION}")


# ============================================================
# 1. MARKET DASHBOARD
# ============================================================

if page == "Market Dashboard":

    header(
        "Indian market dashboard",
        "Index pulse, tracked universe and market context.",
        "MARKET INTELLIGENCE / INDIA",
    )

    cols = st.columns(len(INDEX_SYMBOLS))

    for col, (name, symbol) in zip(cols, INDEX_SYMBOLS.items()):

        q = latest_quote(symbol)

        with col:
            if q.get("available"):
                st.metric(
                    name,
                    fmt_inr(q["close"]),
                    fmt_pct(q["change"]),
                )
            else:
                st.metric(
                    name,
                    "—",
                    "Unavailable",
                )

    st.caption(
        f"Provider check time: "
        f"{datetime.now().strftime('%d %b %Y %H:%M')} "
        "· Data timestamps may differ."
    )

    left, right = st.columns([1.5, 1])

    with left:

        section(
            "Tracked universe",
            "Default sample universe or your saved watchlist; "
            "not an exchange-wide ranking.",
        )

        # Compatibility fix:
        # storage may return either a DataFrame or a list of dictionaries.
        watch = storage_frame(get_watchlist())

        if not watch.empty and "symbol" in watch.columns:
            symbols = (
                watch["symbol"]
                .dropna()
                .astype(str)
                .tolist()
            )
        else:
            symbols = DEFAULT_UNIVERSE

        rows = []

        for symbol in symbols[:25]:

            q = latest_quote(symbol)

            if q.get("available"):
                rows.append(
                    {
                        "Symbol": symbol.replace(".NS", ""),
                        "Last close": q["close"],
                        "Daily change": q["change"],
                        "Volume": q["volume"],
                    }
                )

        if rows:

            frame = pd.DataFrame(rows).sort_values(
                "Daily change",
                ascending=False,
            )

            st.dataframe(
                frame.style.format(
                    {
                        "Last close": "₹{:,.2f}",
                        "Daily change": "{:+.2%}",
                        "Volume": "{:,.0f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info(
                "No tracked-universe observations are currently available."
            )

    with right:

        section(
            "Index performance",
            "Normalized to 100 at the start of the selected window.",
        )

        series = {}

        for name, symbol in list(INDEX_SYMBOLS.items())[:4]:

            d = history(symbol, "6mo")

            if d is not None and not d.empty:
                series[name] = (
                    d.Close / d.Close.iloc[0] * 100
                )

        if series:

            fig = go.Figure()

            for name, s in series.items():
                fig.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        name=name,
                    )
                )

            st.plotly_chart(
                chart_style(fig, 380),
                use_container_width=True,
            )

        else:
            st.info("Index history unavailable.")

    section("Market breadth & official exchange rankings")

    st.info(
        "Exchange-wide advances/declines, official gainers/losers "
        "and sector breadth are not inferred from this sample. "
        "They require a verified NSE/Kotak data feed with "
        "appropriate access."
    )

    st.caption(DISCLAIMER)


# ============================================================
# 2. EXPLORE STOCKS
# ============================================================

elif page == "Explore Stocks":

    header(
        "Explore stocks",
        "Single-company research with quote history, "
        "company profile and market ratios.",
    )

    symbol = get_symbol("explore_symbol")

    period = st.selectbox(
        "Historical window",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
        index=4,
    )

    d = load(symbol, period)

    if d is not None:

        info = company_info(symbol)

        last = d.Close.iloc[-1]
        prev = d.Close.iloc[-2] if len(d) > 1 else np.nan

        c = st.columns(5)

        c[0].metric(
            "Last close",
            fmt_inr(last),
            fmt_pct(last / prev - 1)
            if pd.notna(prev) and prev != 0
            else None,
        )

        c[1].metric(
            "Market cap",
            f"{info.get('marketCap'):,}"
            if info.get("marketCap")
            else "—",
        )

        c[2].metric(
            "Trailing P/E",
            f"{info.get('trailingPE'):.2f}"
            if info.get("trailingPE")
            else "—",
        )

        c[3].metric(
            "52W high",
            fmt_inr(info.get("fiftyTwoWeekHigh")),
        )

        c[4].metric(
            "52W low",
            fmt_inr(info.get("fiftyTwoWeekLow")),
        )

        st.plotly_chart(
            price_chart(
                d,
                f"{symbol} · adjusted historical price",
            ),
            use_container_width=True,
        )

        data_caption(d, symbol)

        a, b = st.columns([1.4, 1])

        with a:

            section("Company description")

            st.write(
                info.get("longBusinessSummary")
                or "Company description unavailable."
            )

        with b:

            section("Company classification")

            st.write(
                f"**Name:** {info.get('longName') or '—'}"
            )

            st.write(
                f"**Sector:** {info.get('sector') or '—'}"
            )

            st.write(
                f"**Industry:** {info.get('industry') or '—'}"
            )

            st.write(
                f"**Exchange:** {info.get('exchange') or '—'}"
            )

        if st.button("Add to watchlist", type="primary"):

            add_watch(
                symbol,
                info.get("longName", ""),
            )

            st.success("Saved.")


# ============================================================
# 3. MARKET DATA EXPLORER
# ============================================================

elif page == "Market Data Explorer":

    header(
        "Market data explorer",
        "Inspect provider OHLCV history, data validation "
        "and observation freshness.",
    )

    symbol = get_symbol("data_symbol")

    period = st.selectbox(
        "Period",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
        index=3,
    )

    d = load(symbol, period)

    if d is not None:

        data_caption(d, symbol)

        st.write(
            f"{len(d):,} observations · "
            f"{d.index.min().date()} "
            f"to {d.index.max().date()}"
        )

        st.dataframe(
            d.sort_index(ascending=False),
            use_container_width=True,
        )

        dataframe_download(
            d,
            f"{symbol.replace('.', '_')}_ohlcv.csv",
        )


# ============================================================
# 4. TECHNICAL ANALYSIS
# ============================================================

elif page == "Technical Analysis":

    header(
        "Technical analysis lab",
        "Trend, momentum, volatility, volume, price structure "
        "and candle patterns.",
    )

    symbol = get_symbol("technical_symbol")

    d = load(symbol, "3y")

    if d is not None:

        x = enrich(d)
        z = x.iloc[-1]

        st.plotly_chart(
            price_chart(
                d,
                f"{symbol} · technical structure",
            ),
            use_container_width=True,
        )

        c = st.columns(6)

        labels = [
            "RSI 14",
            "MACD",
            "ATR 14",
            "ADX 14",
            "SMA 50",
            "SMA 200",
        ]

        keys = [
            "RSI_14",
            "MACD",
            "ATR_14",
            "ADX_14",
            "SMA_50",
            "SMA_200",
        ]

        for col, label, key in zip(c, labels, keys):

            value = z[key]

            if pd.isna(value):
                display = "—"

            elif "SMA" in key or key == "ATR_14":
                display = fmt_inr(value)

            else:
                display = f"{value:.2f}"

            col.metric(label, display)

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.4, 0.3, 0.3],
        )

        fig.add_trace(
            go.Scatter(
                x=x.index,
                y=x.RSI_14,
                name="RSI",
            ),
            row=1,
            col=1,
        )

        fig.add_hline(
            y=70,
            line_dash="dot",
            row=1,
            col=1,
        )

        fig.add_hline(
            y=30,
            line_dash="dot",
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=x.index,
                y=x.MACD,
                name="MACD",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=x.index,
                y=x.MACD_SIGNAL,
                name="Signal",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Bar(
                x=x.index,
                y=x.Volume,
                name="Volume",
            ),
            row=3,
            col=1,
        )

        st.plotly_chart(
            chart_style(fig, 650),
            use_container_width=True,
        )

        a, b, c = st.columns(3)

        levels = pivot_levels(d)
        breakout = breakout_state(d)
        signals = signal_summary(x)

        a.metric(
            "20-day support",
            fmt_inr(levels.get("support")),
        )

        b.metric(
            "20-day resistance",
            fmt_inr(levels.get("resistance")),
        )

        c.metric(
            "Breakout state",
            breakout.get("state", "—"),
        )

        st.subheader(
            f"Technical condition: "
            f"{signals['bias']} · "
            f"{signals['score']}/{signals['max_score']}"
        )

        for reason in signals["reasons"]:
            st.write(reason)

        volume_ratio = breakout.get(
            "volume_ratio",
            np.nan,
        )

        if np.isfinite(volume_ratio):
            st.write(
                f"Breakout volume ratio: {volume_ratio:.2f}"
            )
        else:
            st.write("Breakout volume ratio unavailable.")

        patterns = candle_patterns(d).tail(15)[
            ["Open", "High", "Low", "Close", "PATTERN"]
        ]

        section(
            "Recent candlestick pattern labels",
            "Rule-based pattern heuristics; not predictive guarantees.",
        )

        st.dataframe(
            patterns,
            use_container_width=True,
        )


# ============================================================
# 5. FUNDAMENTAL ANALYSIS
# ============================================================

elif page == "Fundamental Analysis":

    header(
        "Fundamental analysis",
        "Provider financial ratios, statements, growth "
        "and transparent health scoring.",
    )

    symbol = get_symbol("fund_symbol")

    snap = fundamentals_snapshot(symbol)

    if not snap.get("sector") and not snap.get("company"):
        st.warning("No fundamental profile returned.")

    st.subheader(snap.get("company", symbol))

    score = financial_health_score(snap)

    a, b = st.columns([1, 2])

    with a:

        score_value = score["score"]

        score_display = (
            f"{score_value:.0f}/100"
            if np.isfinite(score_value)
            else "Not assessed"
        )

        st.metric(
            "Heuristic health score",
            score_display,
        )

        st.caption(
            f"{score['passed_checks']} passed of "
            f"{score['available_checks']} available checks. "
            "Not a credit rating."
        )

        st.write(
            f"**Sector:** {snap.get('sector') or '—'}"
        )

        st.write(
            f"**Industry:** {snap.get('industry') or '—'}"
        )

    with b:

        cols = st.columns(4)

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
            "ROE",
            "ROA",
            "Operating margin",
            "Profit margin",
            "Gross margin",
            "Revenue growth",
            "Earnings growth",
            "Dividend yield",
        }

        for i, label in enumerate(fields):

            value = snap.get(label)

            with cols[i % 4]:

                if (
                    value is None
                    or not np.isfinite(value)
                ):
                    st.metric(label, "—")

                elif label in percentage_fields:
                    st.metric(
                        label,
                        f"{value:.2%}",
                    )

                else:
                    st.metric(
                        label,
                        f"{value:,.2f}",
                    )

    growth = statement_growth(symbol)

    st.subheader("Statement-derived growth")

    st.dataframe(
        pd.DataFrame([growth]).style.format("{:.2%}"),
        use_container_width=True,
    )

    for kind, title in [
        ("income", "Income statement"),
        ("balance", "Balance sheet"),
        ("cashflow", "Cash flow statement"),
    ]:

        with st.expander(title):

            frame = statements(symbol).get(
                kind,
                pd.DataFrame(),
            )

            if frame is None or frame.empty:
                st.info(
                    "Statement not available from this provider."
                )
            else:
                st.dataframe(
                    frame,
                    use_container_width=True,
                )

    with st.expander("Ratio definitions and caveats"):

        for name, description in ratio_explanations().items():
            st.write(f"**{name}:** {description}")

    st.caption(
        "ROCE and other ratios requiring unavailable statement "
        "fields are not fabricated. Confirm provider values "
        "against audited company filings."
    )


# ============================================================
# 6. COMPANY COMPARISON
# ============================================================

elif page == "Company Comparison":

    header(
        "Company comparison",
        "Compare 2–5 companies across price performance, "
        "profitability, growth and valuation.",
    )

    raw = st.text_input(
        "Tickers separated by commas",
        "RELIANCE,TCS,HDFCBANK,ICICIBANK",
    )

    symbols = [
        normalize_symbol(x)
        for x in raw.split(",")
        if x.strip()
    ][:5]

    if len(symbols) < 2:

        st.info("Enter at least two valid symbols.")

    else:

        with st.spinner("Gathering comparable fields…"):
            frame = peer_table(symbols)

        display = [
            "symbol",
            "company",
            "Last close",
            "1Y price return",
            "Market capitalization",
            "Trailing P/E",
            "Forward P/E",
            "ROE",
            "Operating margin",
            "Profit margin",
            "Debt / equity",
            "Revenue growth",
            "Financial health score",
        ]

        visible = [
            c for c in display
            if c in frame.columns
        ]

        st.dataframe(
            frame[visible].style.format(
                {
                    "Last close": "₹{:,.2f}",
                    "1Y price return": "{:+.2%}",
                    "ROE": "{:.2%}",
                    "Operating margin": "{:.2%}",
                    "Profit margin": "{:.2%}",
                    "Revenue growth": "{:.2%}",
                    "Financial health score": "{:.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        price_series = {}

        for symbol in symbols:

            hist = history(symbol, "1y")

            if hist is not None and not hist.empty:
                price_series[symbol] = (
                    hist.Close / hist.Close.iloc[0] * 100
                )

        if price_series:

            fig = go.Figure()

            for name, series in price_series.items():

                fig.add_trace(
                    go.Scatter(
                        x=series.index,
                        y=series.values,
                        name=name,
                    )
                )

            fig.update_layout(
                title="Relative price performance · start = 100"
            )

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True,
            )

        st.caption(
            "Peer ratios can be sector-dependent and provider "
            "definitions may differ. The health score is a "
            "heuristic, not a recommendation."
        )


# ============================================================
# 7. AI FORECASTING
# ============================================================

elif page == "AI Forecasting":

    header(
        "AI forecasting & evaluation",
        "Train an estimator on historical features and "
        "evaluate it on later observations.",
    )

    a, b, c = st.columns(3)

    with a:
        symbol = get_symbol("forecast_symbol")

    with b:
        horizon = st.selectbox(
            "Forecast horizon · trading days",
            [5, 21, 63],
            index=1,
        )

    with c:
        model = st.selectbox(
            "Estimator",
            [
                "Random Forest",
                "Extra Trees",
                "Gradient Boosting",
                "Ridge",
            ],
        )

    d = load(symbol, "10y")

    if d is not None and st.button(
        "Run chronological evaluation",
        type="primary",
    ):

        try:

            with st.spinner("Training and evaluating model…"):

                result = evaluate_forecast(
                    d,
                    symbol,
                    horizon,
                    model,
                )

            k = st.columns(5)

            k[0].metric(
                "Last close",
                fmt_inr(result.last_close),
            )

            k[1].metric(
                "Model estimate",
                fmt_inr(result.forecast_price),
                fmt_pct(result.forecast_return),
            )

            k[2].metric(
                "Holdout MAE",
                fmt_inr(result.mae),
            )

            k[3].metric(
                "Zero-return MAE",
                fmt_inr(result.baseline_mae),
            )

            k[4].metric(
                "Directional accuracy",
                f"{result.directional_accuracy:.1%}",
            )

            st.warning(
                "Empirical residual band is based on the holdout "
                "residual distribution. It is not a calibrated "
                "prediction interval or a probability guarantee."
            )

            st.write(
                f"Residual band: "
                f"**{fmt_inr(result.empirical_low)} "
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

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True,
            )

            st.caption(
                f"{result.holdout_size} holdout observations · "
                f"{result.model} · "
                f"{result.horizon} trading days."
            )

            if (
                result.feature_importance is not None
                and not result.feature_importance.empty
            ):

                imp = result.feature_importance.sort_values(
                    "importance"
                )

                fig = go.Figure(
                    go.Bar(
                        x=imp.importance,
                        y=imp.feature,
                        orientation="h",
                    )
                )

                st.plotly_chart(
                    chart_style(fig, 360),
                    use_container_width=True,
                )

            with st.expander("Walk-forward validation"):

                folds = walk_forward_evaluation(
                    d,
                    horizon,
                    model,
                    min_train=250,
                    step=30,
                    max_folds=10,
                )

                if isinstance(folds, pd.DataFrame):
                    st.dataframe(
                        folds,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.write(folds)

        except Exception as exc:
            st.error(
                f"Forecast evaluation unavailable: {exc}"
            )


# ============================================================
# 8. VALUATION CENTRE
# ============================================================

elif page == "Valuation Centre":

    header(
        "Valuation centre",
        "Transparent EPS-multiple scenarios and a simplified "
        "discounted cash-flow model.",
    )

    symbol = get_symbol("valuation_symbol")

    info = company_info(symbol)

    eps = info.get("trailingEps")

    hist = history(symbol, "5d")

    spot = (
        float(hist.Close.iloc[-1])
        if hist is not None and not hist.empty
        else np.nan
    )

    if (
        eps is None
        or not np.isfinite(eps)
        or eps <= 0
    ):

        st.warning(
            "Positive trailing EPS is unavailable; EPS-multiple "
            "scenarios cannot be calculated."
        )

    else:

        st.write(
            f"Trailing EPS: **{fmt_inr(eps)}** · "
            f"Latest close: **{fmt_inr(spot)}**"
        )

        years = st.slider(
            "Projection years",
            1,
            10,
            5,
        )

        a, b, c = st.columns(3)

        bear_g = a.number_input(
            "Bear EPS CAGR (%)",
            -40.0,
            60.0,
            -5.0,
        )

        base_g = b.number_input(
            "Base EPS CAGR (%)",
            -40.0,
            80.0,
            10.0,
        )

        bull_g = c.number_input(
            "Bull EPS CAGR (%)",
            -40.0,
            100.0,
            18.0,
        )

        a, b, c = st.columns(3)

        bear_pe = a.number_input(
            "Bear exit P/E",
            1.0,
            100.0,
            12.0,
        )

        base_pe = b.number_input(
            "Base exit P/E",
            1.0,
            100.0,
            20.0,
        )

        bull_pe = c.number_input(
            "Bull exit P/E",
            1.0,
            150.0,
            28.0,
        )

        result = eps_multiple_scenarios(
            eps,
            spot,
            years,
            {
                "Bear": (bear_g, bear_pe),
                "Base": (base_g, base_pe),
                "Bull": (bull_g, bull_pe),
            },
        )

        st.dataframe(
            result.style.format(
                {
                    "EPS growth": "{:.1%}",
                    "Projected EPS": "₹{:.2f}",
                    "Exit P/E": "{:.1f}",
                    "Illustrative value": "₹{:.2f}",
                    "CAGR": "{:.1%}",
                    "Margin of safety": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    section(
        "Optional DCF calculator",
        "Enter normalized free cash flow and share count "
        "in the same currency units.",
    )

    with st.form("dcf_form"):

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

        net_debt = st.number_input(
            "Net debt (same currency units)",
            value=0.0,
        )

        shares = st.number_input(
            "Shares outstanding (same scale as FCF)",
            min_value=0.000001,
            value=100.0,
        )

        run_dcf = st.form_submit_button(
            "Calculate DCF"
        )

    if run_dcf:

        try:

            dcf = dcf_value(
                fcf,
                growth,
                discount,
                terminal,
                int(years_dcf),
                net_debt,
                shares,
            )

            st.json(dcf)

            sens = dcf_sensitivity(
                fcf,
                growth,
                discount,
                terminal,
                int(years_dcf),
                net_debt,
                shares,
            )

            st.dataframe(
                sens,
                use_container_width=True,
            )

        except Exception as exc:
            st.error(str(exc))


# ============================================================
# 9. RISK ANALYSIS
# ============================================================

elif page == "Risk Analysis":

    header(
        "Risk analytics",
        "Historical return distribution, volatility, drawdown "
        "and benchmark-relative beta.",
    )

    symbol = get_symbol("risk_symbol")

    period = st.selectbox(
        "Lookback period",
        ["6mo", "1y", "2y", "5y", "10y"],
        index=3,
    )

    d = load(symbol, period)

    if d is not None:

        benchmark_symbol = st.selectbox(
            "Benchmark",
            ["^NSEI", "^NSEBANK", "^BSESN"],
        )

        benchmark = history(
            benchmark_symbol,
            period,
        )

        metrics = risk_metrics(
            d.Close,
            benchmark.Close
            if benchmark is not None and not benchmark.empty
            else None,
        )

        cols = st.columns(4)

        for i, (name, value) in enumerate(metrics.items()):

            with cols[i % 4]:
                st.metric(
                    name,
                    fmt_pct(value),
                )

        returns = d.Close.pct_change().dropna()

        wealth = (1 + returns).cumprod()

        dd = wealth / wealth.cummax() - 1

        fig = go.Figure(
            go.Scatter(
                x=dd.index,
                y=dd.values,
                fill="tozeroy",
                name="Drawdown",
                line=dict(color=palette["red"]),
            )
        )

        fig.update_layout(
            title="Historical drawdown",
            yaxis_tickformat=".0%",
        )

        st.plotly_chart(
            chart_style(fig),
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
            chart_style(fig),
            use_container_width=True,
        )

        st.caption(
            "Historical risk is not a forecast. VaR is a "
            "historical quantile, not a maximum-loss bound."
        )


# ============================================================
# 10. TRADING PLANNER
# ============================================================

elif page == "Trading Planner":

    header(
        "Trading planner",
        "ATR-based stop, target and risk-budget position sizing.",
    )

    symbol = get_symbol("planner_symbol")

    d = load(symbol, "1y")

    if d is not None:

        x = enrich(d)

        latest = x.iloc[-1]

        if pd.isna(latest.ATR_14) or latest.ATR_14 <= 0:

            st.warning(
                "ATR is unavailable for this symbol. "
                "A risk calculation cannot be performed."
            )

        else:

            a, b, c = st.columns(3)

            entry = a.number_input(
                "Planned entry · ₹",
                min_value=0.01,
                value=float(latest.Close),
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

            atr_multiple = st.slider(
                "ATR stop multiple",
                0.5,
                5.0,
                2.0,
                0.25,
            )

            direction = st.radio(
                "Position direction",
                ["Long", "Short"],
                horizontal=True,
            )

            stop = (
                entry - float(latest.ATR_14) * atr_multiple
                if direction == "Long"
                else entry + float(latest.ATR_14) * atr_multiple
            )

            reward_multiple = st.slider(
                "Reward multiple",
                1.0,
                5.0,
                2.0,
                0.25,
            )

            try:

                levels = trade_levels(
                    entry,
                    stop,
                    reward_multiple,
                )

                size = position_size(
                    capital,
                    risk_pct,
                    entry,
                    stop,
                    100,
                )

                target = (
                    levels["target"]
                    if direction == "Long"
                    else entry - (stop - entry) * reward_multiple
                )

                k = st.columns(4)

                k[0].metric(
                    "ATR stop",
                    fmt_inr(stop),
                )

                k[1].metric(
                    "Illustrative target",
                    fmt_inr(target),
                )

                k[2].metric(
                    "Position quantity",
                    f"{size['quantity']:,}",
                )

                k[3].metric(
                    "Notional",
                    fmt_inr(size["notional"]),
                )

                st.write(
                    f"Risk budget: "
                    f"{fmt_inr(size['risk_budget'])} · "
                    f"Planned stop loss: "
                    f"{fmt_inr(size['planned_loss'])}"
                )

                st.warning(
                    "Excludes transaction charges, slippage, "
                    "liquidity constraints, gap risk, taxes and "
                    "portfolio correlation. Short-selling mechanics "
                    "and margin requirements are not modeled."
                )

            except Exception as exc:
                st.error(str(exc))


# ============================================================
# 11. AI STOCK SCANNER
# ============================================================

elif page == "AI Stock Scanner":

    header(
        "AI stock scanner",
        "Configurable multi-factor ranking over a declared ticker universe.",
    )

    raw = st.text_area(
        "NSE ticker universe · comma separated",
        ",".join(
            x.replace(".NS", "")
            for x in DEFAULT_UNIVERSE
        ),
        height=90,
    )

    a, b, c = st.columns(3)

    with a:
        wt = st.slider(
            "Technical weight",
            0.0,
            1.0,
            0.25,
        )

    with b:
        wm = st.slider(
            "Momentum weight",
            0.0,
            1.0,
            0.20,
        )

    with c:
        wg = st.slider(
            "Growth weight",
            0.0,
            1.0,
            0.15,
        )

    a, b, c = st.columns(3)

    with a:
        wp = st.slider(
            "Profitability weight",
            0.0,
            1.0,
            0.15,
        )

    with b:
        wv = st.slider(
            "Valuation weight",
            0.0,
            1.0,
            0.15,
        )

    with c:
        wr = st.slider(
            "Risk weight",
            0.0,
            1.0,
            0.10,
        )

    if st.button("Run factor scan", type="primary"):

        symbols = [
            normalize_symbol(x)
            for x in raw.split(",")
            if x.strip()
        ][:60]

        weights = {
            "Technical": wt,
            "Momentum": wm,
            "Growth": wg,
            "Profitability": wp,
            "Valuation": wv,
            "Risk": wr,
        }

        with st.spinner(
            f"Scanning {len(symbols)} symbols…"
        ):

            result = rank_universe(
                symbols,
                weights,
            )

        if result is None or result.empty:

            st.info(
                "No sufficient provider data returned."
            )

        else:

            st.dataframe(
                result.style.format(
                    {
                        c: "{:.1f}"
                        for c in result.columns
                        if c != "Symbol"
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Scores are heuristic, coverage-adjusted and "
                "depend on provider fields. They are not "
                "investment recommendations."
            )


# ============================================================
# 12. WATCHLIST & ALERTS
# ============================================================

elif page == "Watchlist & Alerts":

    header(
        "Watchlist & alerts",
        "Persist saved symbols, price thresholds, "
        "technical alerts and research notes.",
    )

    # --------------------------------------------------------
    # ADD WATCHLIST SYMBOL
    # --------------------------------------------------------

    with st.form("watch_add"):

        raw = st.text_input(
            "Add ticker",
            "RELIANCE",
        )

        label = st.text_input(
            "Optional company label",
            "",
        )

        submitted = st.form_submit_button(
            "Add symbol"
        )

    if submitted:

        normalized = normalize_symbol(raw)

        if normalized:

            add_watch(
                normalized,
                label,
            )

            st.success("Watchlist updated.")

        else:
            st.error("Enter a valid ticker symbol.")

    # --------------------------------------------------------
    # WATCHLIST TABLE
    # --------------------------------------------------------

    watch = storage_frame(get_watchlist())

    if watch.empty or "symbol" not in watch.columns:

        st.info("Your watchlist is empty.")

    else:

        rows = []

        for symbol in watch["symbol"].dropna().astype(str):

            q = latest_quote(symbol)

            matching = watch.loc[
                watch["symbol"] == symbol
            ]

            label_value = ""

            if (
                "label" in watch.columns
                and not matching.empty
            ):
                label_value = matching["label"].iloc[0]

            rows.append(
                {
                    "Symbol": symbol,
                    "Label": label_value or "",
                    "Last close": q.get("close", np.nan),
                    "Daily change": q.get("change", np.nan),
                }
            )

        if rows:

            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {
                        "Last close": "₹{:,.2f}",
                        "Daily change": "{:+.2%}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        remove = st.selectbox(
            "Remove symbol",
            watch["symbol"].dropna().astype(str).tolist(),
        )

        if st.button("Remove selected"):

            remove_watch(remove)

            st.rerun()

    # --------------------------------------------------------
    # CREATE ALERT
    # --------------------------------------------------------

    st.subheader("Create alert")

    with st.form("new_alert"):

        alert_symbol = normalize_symbol(
            st.text_input(
                "Alert ticker",
                "TCS",
            )
        )

        alert_type = st.selectbox(
            "Alert type",
            ["price", "rsi"],
        )

        operator = st.selectbox(
            "Condition",
            ["above", "below"],
        )

        threshold = st.number_input(
            "Threshold",
            value=1000.0,
        )

        create = st.form_submit_button(
            "Save alert"
        )

    if create:

        if alert_symbol:

            create_alert(
                alert_symbol,
                alert_type,
                operator,
                threshold,
            )

            st.success("Alert saved.")

        else:
            st.error("Enter a valid alert ticker.")

    # --------------------------------------------------------
    # DISPLAY AND EVALUATE ALERTS
    # --------------------------------------------------------

    alerts = storage_frame(get_alerts())

    if not alerts.empty:

        for _, alert in alerts.iterrows():

            d = history(
                alert.symbol,
                "5d",
            )

            x = (
                enrich(d)
                if d is not None and not d.empty
                else pd.DataFrame()
            )

            price = (
                float(d.Close.iloc[-1])
                if d is not None and not d.empty
                else np.nan
            )

            rsi_value = (
                float(x.RSI_14.iloc[-1])
                if (
                    not x.empty
                    and pd.notna(x.RSI_14.iloc[-1])
                )
                else None
            )

            hit = evaluate_alert(
                alert.to_dict(),
                price,
                rsi_value,
            )

            active = bool(
                alert.get("active", 1)
            )

            st.write(
                f"**{alert.symbol}** · "
                f"{alert.alert_type} "
                f"{alert.operator} "
                f"{alert.threshold} · "
                f"Current {fmt_inr(price)} · "
                f"{'TRIGGERED' if hit and active else 'Not triggered'}"
            )

            col1, col2 = st.columns([1, 5])

            with col1:

                if st.button(
                    "Delete",
                    key=f"del_{alert.id}",
                ):

                    delete_alert(int(alert.id))

                    st.rerun()

            with col2:

                st.caption(
                    f"Alert #{alert.id} · "
                    f"{'Active' if active else 'Disabled'}"
                )

    else:

        st.info("No alerts have been created yet.")

    st.caption(
        "Alerts are evaluated on page refresh. This public "
        "Streamlit app is not a continuously running alert "
        "service; cloud local storage persistence is not guaranteed."
    )

    # --------------------------------------------------------
    # RESEARCH NOTES
    # --------------------------------------------------------

    st.subheader("Research notes")

    with st.form("research_note"):

        note_symbol = normalize_symbol(
            st.text_input(
                "Note ticker",
                "RELIANCE",
            )
        )

        note_title = st.text_input(
            "Note title"
        )

        note_body = st.text_area(
            "Research note"
        )

        note_save = st.form_submit_button(
            "Save note"
        )

    if note_save:

        if note_symbol and note_title.strip() and note_body.strip():

            save_note(
                note_symbol,
                note_title.strip(),
                note_body.strip(),
            )

            st.success("Note saved.")

        else:
            st.warning(
                "Enter a ticker, note title and note content."
            )

    notes = storage_frame(get_notes())

    if not notes.empty:

        st.dataframe(
            notes,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("No research notes saved yet.")


# ============================================================
# 13. NEWS & SENTIMENT
# ============================================================

elif page == "News & Sentiment":

    header(
        "News & sentiment",
        "Company and market headlines with publisher, publication "
        "timestamp and transparent heuristic classification.",
    )

    query = st.text_input(
        "Company, ticker or market topic",
        "Reliance Industries",
    )

    limit = st.slider(
        "Maximum headlines",
        5,
        40,
        20,
    )

    if st.button(
        "Fetch headlines",
        type="primary",
    ):

        with st.spinner("Fetching RSS headlines…"):

            items = fetch_news(
                query,
                limit,
            )

        if not items:

            st.info(
                "No headlines returned by the RSS provider."
            )

        for item in items:

            with st.container(border=True):

                left, right = st.columns([5, 1])

                with left:

                    st.markdown(
                        f"**{item['title']}**"
                    )

                    st.caption(
                        f"{item['source']} · "
                        f"{item['published']}"
                    )

                    if item.get("link"):

                        st.markdown(
                            f"[Read original article]({item['link']})"
                        )

                with right:

                    st.markdown(
                        f"**{item['label'].upper()}**"
                    )

                st.caption(
                    "Matched positive terms: "
                    f"{', '.join(item['positive_terms']) or 'none'} · "
                    "Negative terms: "
                    f"{', '.join(item['negative_terms']) or 'none'}"
                )

    st.caption(
        "Headline-only keyword heuristic, not an AI reading "
        "of the full article. RSS coverage and publisher "
        "metadata may vary."
    )


# ============================================================
# 14. SETTINGS
# ============================================================

elif page == "Settings":

    header(
        "Settings & data governance",
        "Provider status, limitations, public deployment safety "
        "and data policy.",
    )

    st.subheader("Market data provider")

    st.write(DATA_PROVIDER)

    st.warning(
        "Yahoo Finance access through yfinance is unofficial. "
        "It may be delayed, incomplete, rate-limited or unavailable. "
        "Do not label it live NSE data."
    )

    if st.button("Run provider connectivity check"):

        try:
            st.json(provider_diagnostics())

        except Exception as exc:
            st.error(
                f"Provider diagnostic failed: {exc}"
            )

    st.subheader("Broker integration")

    st.write(
        "Kotak Neo is not enabled in this public build. "
        "It must be separately verified against current official "
        "documentation, account entitlements and secure server-side "
        "credential handling. Never paste brokerage keys, MPIN or "
        "TOTP secrets into a public app or GitHub."
    )

    st.subheader("Persistence")

    st.write(
        "SQLite is used for watchlists, alerts, notes and preferences. "
        "Streamlit Community Cloud local filesystem persistence is not "
        "guaranteed. For durable multi-user public service, configure an "
        "external database only after selecting a genuinely free tier "
        "and reviewing its limits."
    )

    st.subheader("Data integrity")

    st.write(
        "Missing values remain missing. The app does not synthesize "
        "quotes, official exchange breadth, company statements, model "
        "performance or returns."
    )

    st.subheader("Security")

    st.write(
        "No brokerage orders are placed. No user brokerage credentials "
        "are requested. Keep secrets out of source control."
    )

    if st.button("Clear Streamlit market cache"):

        st.cache_data.clear()

        st.success("Cache cleared.")

    st.caption(DISCLAIMER)


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    f"{APP_NAME} {APP_VERSION} · "
    f"{APP_TAGLINE} · "
    f"{DISCLAIMER}"
)
