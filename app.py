from __future__ import annotations

import math
import os
import re
import sqlite3
import warnings
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# STOCKVISION AI | Standalone Indian Equity Research Terminal
# Public data source: Yahoo Finance via yfinance (unofficial; may be delayed).
# This file intentionally contains its own helpers to avoid cross-module name
# collisions and mismatched function signatures in an evolving project.
# =============================================================================

st.set_page_config(
    page_title="STOCKVISION AI | Equity Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_VERSION = "3.2.0"
APP_TAGLINE = "Indian equity research · Quantitative analysis · Market intelligence"
DATA_SOURCE = "Yahoo Finance via yfinance"
DB_PATH = Path(os.getenv("STOCKVISION_DB", "stockvision.db"))

# Self-contained browser autocomplete component. JavaScript filters immediately
# on every keystroke; debounced query events let Python enrich suggestions with
# Yahoo Finance search results without requiring an extra package.
_LIVE_SEARCH_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
:root { color-scheme: dark; font-family: Manrope, Arial, sans-serif; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: transparent; color: #e9eff7; overflow: hidden; }
.wrap { width: 100%; padding: 0 1px 3px; position: relative; }
.label { display:block; color:#e9eff7; font-size:13px; margin:0 0 7px; font-weight:600; }
.line { display:flex; gap:10px; align-items:center; }
.input-wrap { flex:1; min-width:0; }
input { width:100%; height:41px; border-radius:9px; border:1px solid #4a5362; background:#24262a; color:#f3f6fa; padding:0 13px; font-size:14px; outline:none; }
input:focus { border-color:#3ac8a5; box-shadow:0 0 0 1px #3ac8a5; }
button.search { flex:0 0 116px; height:41px; border:0; border-radius:9px; background:#3ac8a5; color:#06140f; font-weight:800; font-size:13px; cursor:pointer; }
button.search:hover { filter:brightness(1.06); }
.hint { color:#91a0b4; font-size:10px; margin-top:5px; }
.suggestions { display:none; position:relative; z-index:20; margin-top:5px; width:100%; max-height:160px; overflow-y:auto; background:#171e29; border:1px solid #344154; border-radius:11px; box-shadow:0 12px 28px rgba(0,0,0,.38); }
.suggestions.open { display:block; }
.option { width:100%; display:flex; align-items:center; justify-content:space-between; gap:12px; padding:9px 12px; background:transparent; border:0; border-bottom:1px solid #263244; color:#e9eff7; text-align:left; cursor:pointer; font:inherit; }
.option:last-child { border-bottom:0; }
.option:hover, .option.active { background:#253346; }
.option-main { min-width:0; }
.option-name { font-size:12px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.option-sub { color:#91a0b4; font-size:10px; margin-top:2px; }
.kind { flex:0 0 auto; color:#3ac8a5; font-size:9px; letter-spacing:.08em; text-transform:uppercase; }
.empty { padding:10px 12px; color:#91a0b4; font-size:11px; }
@media (max-width:520px) { button.search { flex-basis:82px; } }
</style>
</head>
<body>
<div class="wrap">
  <label class="label" for="sv-search-input">Search stocks, companies, indices or market topics</label>
  <div class="line">
    <div class="input-wrap"><input id="sv-search-input" type="text" autocomplete="off" spellcheck="false" placeholder="e.g. Viviana Power, RELIANCE, NIFTY Defence, banking sector…" /></div>
    <button class="search" id="sv-search-button" type="button">Search</button>
  </div>
  <div class="hint">Suggestions update as you type · Select a result to open its research page</div>
  <div class="suggestions" id="sv-suggestions" role="listbox"></div>
</div>
<script>
(function () {
  const input = document.getElementById('sv-search-input');
  const box = document.getElementById('sv-suggestions');
  const button = document.getElementById('sv-search-button');
  let options = [];
  let queryTimer = null;
  let selectedIndex = -1;
  let lastQuerySent = null;
  let currentArgsQuery = '';
  let focused = false;

  function sendValue(value) {
    window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:setComponentValue', value:value, dataType:'json'}, '*');
  }
  function sendQuery() {
    const q = input.value.trim();
    if (q === lastQuerySent) return;
    lastQuerySent = q;
    sendValue({action:'query', query:q});
  }
  function filtered() {
    const q = input.value.trim().toLowerCase();
    if (!q) return [];
    const words = q.split(/\s+/).filter(Boolean);
    return options.map((o, i) => ({...o, _i:i})).map(o => {
      const hay = (o.label + ' ' + (o.subtitle || '') + ' ' + (o.value || '')).toLowerCase();
      let score = 0;
      if (hay.startsWith(q)) score += 100;
      if ((o.label || '').toLowerCase().startsWith(q)) score += 80;
      for (const w of words) if (hay.includes(w)) score += 10;
      return {...o, _score:score};
    }).filter(o => o._score > 0).sort((a,b) => b._score-a._score).slice(0,7);
  }
  function render() {
    const matches = filtered();
    box.innerHTML = '';
    selectedIndex = -1;
    if (!input.value.trim()) { box.classList.remove('open'); return; }
    if (!matches.length) {
      const empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = 'Keep typing to search companies, tickers, indices and topics.';
      box.appendChild(empty);
    } else {
      matches.forEach((item, idx) => {
        const row = document.createElement('button');
        row.type = 'button'; row.className = 'option'; row.setAttribute('role','option');
        const main = document.createElement('div'); main.className = 'option-main';
        const name = document.createElement('div'); name.className = 'option-name'; name.textContent = item.label;
        const sub = document.createElement('div'); sub.className = 'option-sub'; sub.textContent = item.subtitle || item.value || '';
        main.appendChild(name); main.appendChild(sub);
        const kind = document.createElement('span'); kind.className = 'kind'; kind.textContent = item.kind || 'Result';
        row.appendChild(main); row.appendChild(kind);
        row.addEventListener('mousedown', function (e) { e.preventDefault(); choose(item); });
        box.appendChild(row);
      });
    }
    box.classList.add('open');
  }
  function choose(item) {
    input.value = item.label || item.value || '';
    box.classList.remove('open');
    sendValue({action:'select', item:item, query:input.value});
  }
  function submit() {
    const matches = filtered();
    if (matches.length) choose(matches[0]);
    else {
      box.classList.remove('open');
      sendValue({action:'submit', query:input.value.trim()});
    }
  }
  input.addEventListener('input', function () {
    render();
    clearTimeout(queryTimer);
    queryTimer = setTimeout(sendQuery, 300);
  });
  input.addEventListener('focus', function () { focused = true; render(); });
  input.addEventListener('blur', function () { focused = false; setTimeout(() => box.classList.remove('open'), 120); });
  input.addEventListener('keydown', function (e) {
    const rows = Array.from(box.querySelectorAll('.option'));
    if (e.key === 'ArrowDown' && rows.length) { e.preventDefault(); selectedIndex = Math.min(selectedIndex+1, rows.length-1); rows.forEach((r,i)=>r.classList.toggle('active',i===selectedIndex)); }
    else if (e.key === 'ArrowUp' && rows.length) { e.preventDefault(); selectedIndex = Math.max(selectedIndex-1,0); rows.forEach((r,i)=>r.classList.toggle('active',i===selectedIndex)); }
    else if (e.key === 'Enter') { e.preventDefault(); if (selectedIndex >= 0 && rows[selectedIndex]) rows[selectedIndex].dispatchEvent(new MouseEvent('mousedown',{bubbles:true})); else submit(); }
    else if (e.key === 'Escape') box.classList.remove('open');
  });
  button.addEventListener('click', submit);

  window.addEventListener('message', function (event) {
    const data = event.data || {};
    if (data.type !== 'streamlit:render') return;
    const args = data.args || {};
    options = Array.isArray(args.options) ? args.options : [];
    const requestedQuery = args.query || '';
    currentArgsQuery = requestedQuery;
    if (!focused && input.value !== requestedQuery && input.value === '') input.value = requestedQuery;
    render();
  });
  window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:componentReady', apiVersion:1}, '*');
  window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:setFrameHeight', height:104}, '*');
})();
</script>
</body>
</html>"""

_LIVE_SEARCH_DIR = Path(os.getenv("STOCKVISION_SEARCH_COMPONENT_DIR", str(Path(__import__("tempfile").gettempdir()) / "stockvision_live_search_component")))
_LIVE_SEARCH_DIR.mkdir(parents=True, exist_ok=True)
(_LIVE_SEARCH_DIR / "index.html").write_text(_LIVE_SEARCH_HTML, encoding="utf-8")
sv_live_search_component = components.declare_component("stockvision_live_search", path=str(_LIVE_SEARCH_DIR))

DEFAULT_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "ITC.NS", "SBIN.NS", "LT.NS", "BHARTIARTL.NS",
    "AXISBANK.NS", "HINDUNILVR.NS", "BAJFINANCE.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "ASIANPAINT.NS",
    "TATASTEEL.NS", "NTPC.NS", "POWERGRID.NS", "ULTRACEMCO.NS",
]

# Yahoo Finance symbols are used where available. The Nifty India Defence entry
# is explicitly an ETF proxy because the current Yahoo/yfinance adapter does not
# provide a consistently accessible official index-history symbol.
INDEX_CATALOG = {
    "Broad market": {
        "NIFTY 50": "^NSEI",
        "NIFTY NEXT 50": "^NSMIDCP",
        "NIFTY 100": "^CNX100",
        "NIFTY 200": "^CNX200",
        "NIFTY 500": "^CNX500",
        "NIFTY MIDCAP 50": "^NSEMDCP50",
        "NIFTY MIDCAP 100": "^NSEMDCP100",
        "NIFTY SMALLCAP 100": "^NSESML100",
        "SENSEX": "^BSESN",
    },
    "Banking & financial services": {
        "NIFTY BANK": "^NSEBANK",
        "NIFTY FINANCIAL SERVICES": "^CNXFIN",
        "NIFTY PRIVATE BANK": "^CNXPVTBANK",
        "NIFTY PSU BANK": "^CNXPSUBANK",
    },
    "Sectoral": {
        "NIFTY AUTO": "^CNXAUTO",
        "NIFTY IT": "^CNXIT",
        "NIFTY PHARMA": "^CNXPHARMA",
        "NIFTY FMCG": "^CNXFMCG",
        "NIFTY METAL": "^CNXMETAL",
        "NIFTY REALTY": "^CNXREALTY",
        "NIFTY MEDIA": "^CNXMEDIA",
        "NIFTY ENERGY": "^CNXENERGY",
        "NIFTY INFRASTRUCTURE": "^CNXINFRA",
        "NIFTY HEALTHCARE": None,
        "NIFTY OIL & GAS": None,
        "NIFTY CEMENT": None,
        "NIFTY CHEMICALS": None,
        "NIFTY CAPITAL GOODS": None,
        "NIFTY CONSUMER DURABLES": None,
        "NIFTY POWER": None,
        "NIFTY TELECOMMUNICATIONS": None,
    },
    "Thematic & strategy": {
        "NIFTY CPSE": "^CNXCPSE",
        "NIFTY PSE": "^CNXPSE",
        "NIFTY CONSUMPTION": "^CNXCONSUMPTION",
        "NIFTY MNC": "^CNXMNC",
        "NIFTY INDIA DEFENCE · ETF PROXY": "MODEFENCE.NS",
        "NIFTY INDIA DEFENCE · OFFICIAL INDEX": None,
        "NIFTY INDIA INFRASTRUCTURE & LOGISTICS": None,
        "NIFTY INDIA MANUFACTURING": None,
        "NIFTY COMMODITIES": None,
        "NIFTY DIVIDEND OPPORTUNITIES 50": None,
    },
}
INDEXES = {name: symbol for group in INDEX_CATALOG.values() for name, symbol in group.items()}
INDEX_CATEGORIES = {name: category for category, items in INDEX_CATALOG.items() for name in items}

COMPANY_DIRECTORY = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Infosys": "INFY.NS",
    "ITC": "ITC.NS",
    "State Bank of India": "SBIN.NS",
    "Larsen & Toubro": "LT.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Axis Bank": "AXISBANK.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Titan Company": "TITAN.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Tata Steel": "TATASTEEL.NS",
    "NTPC": "NTPC.NS",
    "Power Grid": "POWERGRID.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "Bharat Electronics": "BEL.NS",
    "Hindustan Aeronautics": "HAL.NS",
    "Bharat Dynamics": "BDL.NS",
    "Mazagon Dock Shipbuilders": "MAZDOCK.NS",
    "Cochin Shipyard": "COCHINSHIP.NS",
    "Garden Reach Shipbuilders": "GRSE.NS",
    "Paras Defence": "PARAS.NS",
    "Astra Microwave Products": "ASTRAMICRO.NS",
    "Data Patterns": "DATAPATTNS.NS",
    "BEML": "BEML.NS",
}

PAGES = [
    "Market Dashboard", "Explore Stocks", "Technical Analysis",
    "Fundamental Analysis", "Company Comparison", "AI Forecasting",
    "Valuation Centre", "Risk Analysis", "Trading Planner",
    "AI Stock Scanner", "Watchlist & Alerts", "News & Sentiment", "Settings",
]

NAV_GROUPS = {
    "MARKET": ["Market Dashboard", "Explore Stocks"],
    "ANALYSIS": ["Technical Analysis", "Fundamental Analysis", "Company Comparison"],
    "QUANT & DECISIONS": ["AI Forecasting", "Valuation Centre", "Risk Analysis", "Trading Planner", "AI Stock Scanner"],
    "WORKSPACE": ["Watchlist & Alerts", "News & Sentiment", "Settings"],
}

# ------------------------------- THEME ---------------------------------------
# Dark mode is the sole application theme; the appearance selector is removed.
st.session_state.sv_theme = "Dark"
st.session_state.pop("sv_theme_radio", None)
st.session_state.sv_theme_version = APP_VERSION
if "sv_page" not in st.session_state:
    st.session_state.sv_page = "Market Dashboard"
if "sv_global_symbol" not in st.session_state:
    st.session_state.sv_global_symbol = "RELIANCE"

DARK = st.session_state.sv_theme == "Dark"
C = {
    "bg": "#090D14" if DARK else "#F3F6FA",
    "sidebar": "#0E141E" if DARK else "#FFFFFF",
    "surface": "#141C28" if DARK else "#FFFFFF",
    "surface2": "#1B2736" if DARK else "#EDF2F7",
    "surface3": "#243244" if DARK else "#E5EBF2",
    "border": "#2C394B" if DARK else "#DCE4ED",
    "text": "#E9EFF7" if DARK else "#172438",
    "muted": "#91A0B4" if DARK else "#6B7A8D",
    "accent": "#3AC8A5" if DARK else "#07866F",
    "blue": "#76AEFF" if DARK else "#246FC0",
    "purple": "#B49AFF",
    "green": "#43C99C",
    "red": "#EF777D",
    "gold": "#E6B85F",
    "grid": "#283548" if DARK else "#E1E8F0",
}
PLOT_TEMPLATE = "plotly_dark" if DARK else "plotly_white"

st.markdown(
f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {{
 --sv-bg:{C['bg']}; --sv-sidebar:{C['sidebar']}; --sv-surface:{C['surface']};
 --sv-surface2:{C['surface2']}; --sv-border:{C['border']}; --sv-text:{C['text']};
 --sv-muted:{C['muted']}; --sv-accent:{C['accent']};
}}
html,body,[class*="css"] {{ font-family:'Manrope',sans-serif; }}
.stApp {{ background:var(--sv-bg); color:var(--sv-text); }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stSidebar"] {{ background:var(--sv-sidebar); border-right:1px solid var(--sv-border); }}
[data-testid="stSidebar"] > div:first-child {{ padding-top:1.1rem; }}
.block-container {{ max-width:1640px; padding-top:1.35rem; padding-bottom:3.3rem; }}
h1,h2,h3,h4 {{ color:var(--sv-text)!important; font-family:'Manrope',sans-serif!important; letter-spacing:-.035em; }}
h1 {{ font-size:1.95rem!important; font-weight:800!important; }}
h2 {{ font-size:1.25rem!important; font-weight:800!important; }}
h3 {{ font-size:1.02rem!important; font-weight:750!important; }}
p,label {{ color:var(--sv-text); }}
[data-testid="stMetric"] {{ background:var(--sv-surface); border:1px solid var(--sv-border); border-radius:12px; padding:15px 17px; min-height:106px; }}
[data-testid="stMetricLabel"] p {{ color:var(--sv-muted)!important; font-size:.68rem!important; font-weight:800!important; letter-spacing:.08em; text-transform:uppercase; }}
[data-testid="stMetricValue"] {{ font-family:'DM Mono',monospace; font-size:1.45rem!important; font-weight:500; letter-spacing:-.035em; }}
[data-testid="stMetricDelta"] {{ font-family:'DM Mono',monospace; font-size:.76rem!important; }}
.stButton>button,.stDownloadButton>button {{ border:1px solid var(--sv-border); border-radius:9px; min-height:2.45rem; font-weight:750; transition:all .15s ease; }}
.stButton>button:hover,.stDownloadButton>button:hover {{ border-color:var(--sv-accent); transform:translateY(-1px); }}
.stButton>button[kind="primary"] {{ background:var(--sv-accent); border-color:var(--sv-accent); color:#06140F; }}
.stTextInput input,.stNumberInput input,.stTextArea textarea {{ border-radius:9px!important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--sv-border); border-radius:10px; overflow:hidden; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:var(--sv-border); border-radius:12px; }}
[data-testid="stExpander"] {{ border:1px solid var(--sv-border); border-radius:10px; background:var(--sv-surface); }}
[data-testid="stCaptionContainer"] p {{ color:var(--sv-muted); font-size:.72rem; }}
hr {{ border-color:var(--sv-border); opacity:.85; }}
.sv-brand {{ color:var(--sv-text); font-size:1.25rem; font-weight:850; letter-spacing:.055em; }}
.sv-brand span {{ color:var(--sv-accent); }}
.sv-tagline {{ color:var(--sv-muted); font-size:.62rem; line-height:1.7; letter-spacing:.1em; text-transform:uppercase; margin-top:5px; }}
.sv-eyebrow {{ color:var(--sv-accent); font-size:.66rem; font-weight:850; letter-spacing:.17em; text-transform:uppercase; margin-bottom:7px; }}
.sv-page-title {{ color:var(--sv-text); font-size:2rem; font-weight:850; letter-spacing:-.055em; line-height:1.15; margin:.1rem 0 .4rem; }}
.sv-subtitle {{ color:var(--sv-muted); font-size:.84rem; margin-bottom:1.15rem; }}
.sv-pill {{ display:inline-block; border:1px solid var(--sv-border); border-radius:30px; padding:4px 9px; color:var(--sv-muted); background:var(--sv-surface2); font-size:.65rem; font-weight:800; letter-spacing:.05em; }}
.sv-panel {{ background:var(--sv-surface); border:1px solid var(--sv-border); border-radius:12px; padding:16px 18px; }}
.sv-panel-title {{ color:var(--sv-text); font-size:.94rem; font-weight:800; }}
.sv-panel-note {{ color:var(--sv-muted); font-size:.7rem; margin-top:3px; }}
.sv-kpi-label {{ color:var(--sv-muted); font-size:.65rem; font-weight:850; letter-spacing:.1em; text-transform:uppercase; }}
.sv-kpi-value {{ color:var(--sv-text); font-family:'DM Mono',monospace; font-size:1.45rem; font-weight:600; margin-top:9px; }}
.sv-kpi-note {{ color:var(--sv-muted); font-size:.68rem; margin-top:5px; }}
.sv-active {{ border-left:3px solid var(--sv-accent); padding-left:9px; }}
.sv-mono {{ font-family:'DM Mono',monospace; }}

.sv-nav-caption {{ color:var(--sv-muted); font-size:.63rem; font-weight:850; letter-spacing:.15em; margin:13px 0 8px; }}
div[class*="st-key-sv_group_tab_"] button {{ min-height:3.1rem; border-radius:10px; font-size:.82rem; letter-spacing:.035em; background:var(--sv-surface); color:var(--sv-text); border:1px solid var(--sv-border); }}
div[class*="st-key-sv_group_tab_"] button[kind="primary"] {{ background:var(--sv-accent); color:#06140F; border-color:var(--sv-accent); }}
div[class*="st-key-sv_page_tab_"] button {{ min-height:2.65rem; border-radius:9px; font-size:.75rem; white-space:normal; background:var(--sv-surface2); color:var(--sv-text); border:1px solid var(--sv-border); }}
div[class*="st-key-sv_page_tab_"] button[kind="primary"] {{ background:var(--sv-accent); color:#06140F; border-color:var(--sv-accent); }}

footer {{ visibility:hidden; }}
#MainMenu {{ visibility:hidden; }}
</style>
""",
    unsafe_allow_html=True,
)

# The product has no sidebar: hide the sidebar rail and its expand/collapse
# controls as well as removing all sidebar widgets from the Python layout.
st.markdown(
    """<style>
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: none !important;
        width: 0 !important;
        min-width: 0 !important;
    }
    [data-testid="stAppViewContainer"] > .main {
        margin-left: 0 !important;
    }
    </style>""",
    unsafe_allow_html=True,
)


# ------------------------------- DATABASE ------------------------------------
@contextmanager
def db_connection():
    """Open, commit/rollback and always close one SQLite connection."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), timeout=20, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA foreign_keys=ON")
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def db_init() -> None:
    with db_connection() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS watchlist (
                symbol TEXT PRIMARY KEY,
                label TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                operator TEXT NOT NULL,
                threshold REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS research_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def db_add_watch(symbol: str, label: str = "") -> None:
    with db_connection() as con:
        con.execute(
            "INSERT INTO watchlist(symbol,label,added_at) VALUES(?,?,?) "
            "ON CONFLICT(symbol) DO UPDATE SET label=excluded.label",
            (symbol, label, datetime.now(timezone.utc).isoformat()),
        )


def db_remove_watch(symbol: str) -> None:
    with db_connection() as con:
        con.execute("DELETE FROM watchlist WHERE symbol=?", (symbol,))


def db_get_watchlist() -> pd.DataFrame:
    with db_connection() as con:
        return pd.read_sql_query("SELECT * FROM watchlist ORDER BY added_at DESC", con)


def db_create_alert(symbol: str, alert_type: str, operator: str, threshold: float) -> None:
    with db_connection() as con:
        con.execute(
            "INSERT INTO alerts(symbol,alert_type,operator,threshold,created_at) VALUES(?,?,?,?,?)",
            (symbol, alert_type, operator, float(threshold), datetime.now(timezone.utc).isoformat()),
        )


def db_get_alerts() -> pd.DataFrame:
    with db_connection() as con:
        return pd.read_sql_query("SELECT * FROM alerts ORDER BY created_at DESC", con)


def db_set_alert_active(alert_id: int, active: bool) -> None:
    with db_connection() as con:
        con.execute("UPDATE alerts SET active=? WHERE id=?", (int(active), int(alert_id)))


def db_delete_alert(alert_id: int) -> None:
    with db_connection() as con:
        con.execute("DELETE FROM alerts WHERE id=?", (int(alert_id),))


def db_save_note(symbol: str, title: str, body: str) -> None:
    with db_connection() as con:
        con.execute(
            "INSERT INTO research_notes(symbol,title,body,created_at) VALUES(?,?,?,?)",
            (symbol, title, body, datetime.now(timezone.utc).isoformat()),
        )


def db_get_notes(symbol: str | None = None) -> pd.DataFrame:
    query = "SELECT * FROM research_notes"
    params: tuple[Any, ...] = ()
    if symbol:
        query += " WHERE symbol=?"
        params = (symbol,)
    query += " ORDER BY created_at DESC"
    with db_connection() as con:
        return pd.read_sql_query(query, con, params=params)


db_init()


# ------------------------------- DATA LAYER ----------------------------------
def normalize_symbol(raw: Any) -> str:
    value = str(raw or "").strip().upper().replace(" ", "")
    if not value:
        raise ValueError("Enter a ticker symbol, for example RELIANCE or TCS.")
    if not re.fullmatch(r"[A-Z0-9&_.^=-]{1,32}", value):
        raise ValueError("Ticker contains unsupported characters.")
    if value.startswith("^") or value.endswith(".NS") or "." in value:
        return value
    return f"{value}.NS"


@st.cache_data(ttl=300, show_spinner=False)
def get_history(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    if not symbol or not str(symbol).strip():
        return pd.DataFrame()
    try:
        frame = yf.Ticker(symbol).history(
            period=period,
            interval=interval,
            auto_adjust=True,
            actions=False,
        )
        if frame is None or frame.empty:
            return pd.DataFrame()
        frame = frame.rename(columns={column: str(column).title() for column in frame.columns})
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_localize(None)
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(frame.columns):
            return pd.DataFrame()
        frame = frame[list(["Open", "High", "Low", "Close", "Volume"])].copy()
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame.dropna(subset=["Close"]).sort_index()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def get_company_info(symbol: str) -> dict[str, Any]:
    try:
        result = yf.Ticker(symbol).info
        return result if isinstance(result, dict) else {}
    except Exception:
        return {}


def get_statements(symbol: str, frequency: str = "annual") -> dict[str, pd.DataFrame]:
    """Fetch the statement frequency exposed by Yahoo Finance/yfinance.

    Yahoo's public adapter does not provide a dependable standalone/consolidated
    selector; callers must label the returned view as provider-reported.
    """
    ticker = yf.Ticker(symbol)
    quarterly = str(frequency).lower().startswith("q")
    fields = [
        ("Income statement", "quarterly_income_stmt" if quarterly else "income_stmt"),
        ("Balance sheet", "quarterly_balance_sheet" if quarterly else "balance_sheet"),
        ("Cash flow", "quarterly_cashflow" if quarterly else "cashflow"),
    ]
    output: dict[str, pd.DataFrame] = {}
    for label, attr in fields:
        try:
            result = getattr(ticker, attr)
            output[label] = result if isinstance(result, pd.DataFrame) else pd.DataFrame()
        except Exception:
            output[label] = pd.DataFrame()
    return output


def statement_row(frame: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    """Find a provider statement row using exact and relaxed row-name matching."""
    if frame is None or frame.empty:
        return None
    labels = [str(x) for x in frame.index]
    for candidate in candidates:
        exact = next((label for label in labels if label.lower() == candidate.lower()), None)
        if exact is not None:
            return pd.to_numeric(frame.loc[exact], errors="coerce")
    for candidate in candidates:
        tokens = candidate.lower().split()
        match = next((label for label in labels if all(token in label.lower() for token in tokens)), None)
        if match is not None:
            return pd.to_numeric(frame.loc[match], errors="coerce")
    return None


def statement_period_frame(frame: pd.DataFrame, names: dict[str, list[str]]) -> pd.DataFrame:
    """Build a readable period-by-metric statement table in ₹ crore."""
    series_map: dict[str, pd.Series] = {}
    for label, candidates in names.items():
        found = statement_row(frame, candidates)
        if found is not None:
            series_map[label] = found
    if not series_map:
        return pd.DataFrame()
    result = pd.DataFrame(series_map)
    result.index = pd.to_datetime(result.index, errors="coerce")
    result = result.loc[~result.index.isna()].sort_index(ascending=False)
    return result / 10_000_000  # Yahoo statement values are typically INR; display in ₹ crore.


def statement_bar_chart(frame: pd.DataFrame, metric: str, title: str) -> go.Figure | None:
    series = statement_row(frame, [metric])
    if series is None or series.dropna().empty:
        return None
    values = series.dropna().sort_index()
    x_labels = [pd.Timestamp(x).strftime("%b %y") for x in values.index]
    fig = go.Figure(go.Bar(x=x_labels, y=values.values / 10_000_000, text=[f"{v/10_000_000:,.0f}" for v in values.values], textposition="outside"))
    fig.update_layout(title=title, yaxis_title="₹ crore", showlegend=False)
    return chart_layout(fig, 300, legend=False)



def fetch_or_warn(symbol: str, period: str = "2y") -> pd.DataFrame | None:
    if not symbol:
        st.warning("Enter a ticker to load market data.")
        return None
    with st.spinner(f"Retrieving historical data for {symbol}…"):
        frame = get_history(symbol, period)
    if frame.empty:
        st.warning(
            f"No historical observations were returned for {symbol}. "
            "Check the ticker or retry later."
        )
        return None
    return frame


def nfmt(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
        return f"{number:,.{digits}f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def inr(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
        return f"₹{number:,.{digits}f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def pct(value: Any, signed: bool = True) -> str:
    try:
        number = float(value)
        if not np.isfinite(number):
            return "—"
        return f"{number:+.2%}" if signed else f"{number:.2%}"
    except (TypeError, ValueError):
        return "—"


def fetch_rss_entries(feed_url: str, limit: int = 20) -> list[dict[str, str]]:
    """Fetch and parse a standard RSS 2.0 feed using Python's standard library.

    This uses Python standard-library XML parsing, keeping the news page
    independent of an additional RSS package. Only the feed URL constructed by this application is used.
    """
    request = Request(
        feed_url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; STOCKVISION-AI/2.0; +https://streamlit.io)"
        },
    )
    with urlopen(request, timeout=15) as response:
        payload = response.read(3_000_000)

    root = ET.fromstring(payload)
    channel = root.find("channel")
    if channel is None:
        return []

    entries: list[dict[str, str]] = []
    for item in channel.findall("item")[: max(0, int(limit))]:
        source_node = item.find("source")
        entries.append({
            "title": (item.findtext("title") or "Untitled headline").strip(),
            "link": (item.findtext("link") or "").strip(),
            "published": (item.findtext("pubDate") or "Publication date unavailable").strip(),
            "source": (source_node.text or "Publisher unavailable").strip()
                if source_node is not None else "Publisher unavailable",
        })
    return entries


def short_num(value: Any) -> str:
    try:
        number = float(value)
        if not np.isfinite(number):
            return "—"
        for suffix, scale in [("T", 1e12), ("B", 1e9), ("Cr", 1e7), ("L", 1e5), ("K", 1e3)]:
            if abs(number) >= scale:
                return f"{number / scale:,.2f}{suffix}"
        return f"{number:,.0f}"
    except (TypeError, ValueError):
        return "—"


# ------------------------------- UI HELPERS ----------------------------------
def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='sv-eyebrow'>{kicker}</div>"
        f"<div class='sv-page-title'>{title}</div>"
        f"<div class='sv-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    st.markdown(f"### {title}")
    if note:
        st.caption(note)


def panel(title: str, note: str = "") -> None:
    st.markdown(
        f"<div class='sv-panel-title'>{title}</div>"
        + (f"<div class='sv-panel-note'>{note}</div>" if note else ""),
        unsafe_allow_html=True,
    )


def empty_state(message: str) -> None:
    st.info(message)


def data_note(frame: pd.DataFrame | None = None) -> None:
    stamp = "timestamp unavailable"
    if frame is not None and not frame.empty:
        try:
            stamp = pd.Timestamp(frame.index[-1]).strftime("%d %b %Y")
        except Exception:
            pass
    st.caption(
        f"Source: {DATA_SOURCE} · Latest observation: {stamp} · "
        "Historical/provider data; not guaranteed real-time."
    )


def symbol_input(key: str, default: str = "RELIANCE") -> str:
    raw = st.text_input(
        "NSE ticker",
        value=default,
        key=key,
        placeholder="RELIANCE, TCS, INFY, HDFCBANK",
        help="Enter a ticker such as RELIANCE or RELIANCE.NS.",
    )
    try:
        return normalize_symbol(raw)
    except ValueError:
        st.warning("Enter a valid ticker symbol. The page will wait for a valid ticker.")
        return ""


def resolve_company_or_index(query: str) -> tuple[str, str] | None:
    """Resolve a known company or index name/ticker without guessing unknown topics."""
    cleaned = re.sub(r"\s+", " ", str(query or "").strip()).lower()
    if not cleaned:
        return None
    for company, symbol in COMPANY_DIRECTORY.items():
        if cleaned == company.lower() or cleaned == symbol.lower() or cleaned == symbol.replace(".NS", "").lower():
            return "company", symbol
    for name, symbol in INDEXES.items():
        if cleaned == name.lower() or cleaned == name.replace(" · ETF PROXY", "").lower():
            return "index", name
    # Common aliases for names typed without their full official label.
    aliases = {
        "reliance": ("company", "RELIANCE.NS"), "tcs": ("company", "TCS.NS"),
        "hdfc": ("company", "HDFCBANK.NS"), "hdfc bank": ("company", "HDFCBANK.NS"),
        "icici": ("company", "ICICIBANK.NS"), "infosys": ("company", "INFY.NS"),
        "nifty": ("index", "NIFTY 50"), "nifty 50": ("index", "NIFTY 50"),
        "bank nifty": ("index", "NIFTY BANK"), "sensex": ("index", "SENSEX"),
        "defence index": ("index", "NIFTY INDIA DEFENCE · ETF PROXY"),
        "nifty india defence": ("index", "NIFTY INDIA DEFENCE · ETF PROXY"),
    }
    return aliases.get(cleaned)


@st.cache_data(ttl=600, show_spinner=False)
def find_yahoo_equity_symbols(query: str) -> list[tuple[str, str]]:
    """Best-effort Yahoo symbol search. Failure falls back to the topic/news route."""
    try:
        search_class = getattr(yf, "Search", None)
        if search_class is None:
            return []
        response = search_class(query, max_results=10)
        quotes = getattr(response, "quotes", []) or []
        matches = []
        for quote in quotes:
            symbol = str(quote.get("symbol", ""))
            qtype = str(quote.get("quoteType", "")).upper()
            if symbol.endswith((".NS", ".BO")) and qtype in {"EQUITY", "ETF"}:
                name = str(quote.get("shortname") or quote.get("longname") or symbol)
                matches.append((name, symbol))
        return matches[:8]
    except Exception:
        return []


def chart_layout(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        template=PLOT_TEMPLATE,
        paper_bgcolor=C["surface"],
        plot_bgcolor=C["surface"],
        font=dict(family="Manrope", color=C["text"], size=11),
        margin=dict(l=18, r=18, t=64, b=32),
        xaxis=dict(showgrid=False, zeroline=False, linecolor=C["border"]),
        yaxis=dict(gridcolor=C["grid"], zeroline=False),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", bgcolor="rgba(0,0,0,0)", visible=legend),
        hovermode="x unified",
    )
    return fig


def candle_chart(frame: pd.DataFrame, title: str = "Price action", overlays: bool = True) -> go.Figure:
    data = add_indicators(frame)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data.Open,
            high=data.High,
            low=data.Low,
            close=data.Close,
            name="OHLC",
            increasing_line_color=C["green"],
            decreasing_line_color=C["red"],
        )
    )
    if overlays:
        for column, label, color in [
            ("SMA20", "SMA 20", C["gold"]),
            ("SMA50", "SMA 50", C["blue"]),
            ("SMA200", "SMA 200", C["accent"]),
        ]:
            if column in data and data[column].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=data.index,
                        y=data[column],
                        name=label,
                        mode="lines",
                        line=dict(width=1.35, color=color),
                    )
                )
    fig.update_layout(title=title, xaxis_rangeslider_visible=False)
    return chart_layout(fig, 480)


def technical_chart(
    frame: pd.DataFrame,
    title: str,
    overlays: list[str] | None = None,
    show_volume: bool = True,
) -> go.Figure:
    """Clean candlestick chart with optional moving averages and a volume pane."""
    data = add_indicators(frame)
    rows = 2 if show_volume else 1
    heights = [0.78, 0.22] if show_volume else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=heights)
    fig.add_trace(go.Candlestick(
        x=data.index, open=data.Open, high=data.High, low=data.Low, close=data.Close,
        name="OHLC", increasing_line_color=C["green"], decreasing_line_color=C["red"],
        increasing_fillcolor=C["green"], decreasing_fillcolor=C["red"],
    ), row=1, col=1)
    styles = {
        "SMA20": ("SMA 20", C["gold"]),
        "SMA50": ("SMA 50", C["blue"]),
        "SMA200": ("SMA 200", C["accent"]),
    }
    for column in overlays or []:
        if column in styles and data[column].notna().any():
            label, color = styles[column]
            fig.add_trace(go.Scatter(
                x=data.index, y=data[column], name=label, mode="lines",
                line=dict(width=1.45, color=color), connectgaps=False,
            ), row=1, col=1)
    if show_volume:
        volume_colors = [C["green"] if c >= o else C["red"] for o, c in zip(data.Open, data.Close)]
        fig.add_trace(go.Bar(x=data.index, y=data.Volume, name="Volume", marker_color=volume_colors, opacity=0.72), row=2, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1, showgrid=False)
    fig.update_layout(
        title=title, height=650 if show_volume else 540,
        xaxis_rangeslider_visible=False, hovermode="x unified",
        legend=dict(orientation="h", y=1.04, x=0, yanchor="bottom"),
        margin=dict(l=20, r=20, t=72, b=28),
    )
    fig.update_xaxes(showgrid=False, showspikes=True, spikemode="across", spikesnap="cursor")
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, row=1, col=1)
    return chart_layout(fig, 650 if show_volume else 540)


def line_chart(series_map: dict[str, pd.Series], title: str, ytitle: str | None = None) -> go.Figure:
    fig = go.Figure()
    for name, series in series_map.items():
        if series is None or series.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=name,
                mode="lines",
                line=dict(width=2),
            )
        )
    fig.update_layout(title=title, yaxis_title=ytitle)
    return chart_layout(fig)


def export_csv(frame: pd.DataFrame, filename: str, label: str = "Export CSV") -> None:
    if frame is None or frame.empty:
        return
    st.download_button(
        label,
        data=frame.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# ------------------------------- QUANT LAYER ---------------------------------
def add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    data["SMA20"] = close.rolling(20, min_periods=20).mean()
    data["SMA50"] = close.rolling(50, min_periods=50).mean()
    data["SMA200"] = close.rolling(200, min_periods=200).mean()
    data["EMA20"] = close.ewm(span=20, adjust=False).mean()
    data["EMA50"] = close.ewm(span=50, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACDSignal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACDHist"] = data["MACD"] - data["MACDSignal"]

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - 100 / (1 + relative_strength)
    data.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    data.loc[(gain == 0) & (loss > 0), "RSI"] = 0

    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std()
    data["BBMiddle"] = middle
    data["BBUpper"] = middle + 2 * deviation
    data["BBLower"] = middle - 2 * deviation

    true_range = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR"] = true_range.rolling(14, min_periods=14).mean()

    typical = (high + low + close) / 3
    volume_sum = volume.rolling(20, min_periods=1).sum().replace(0, np.nan)
    data["VWAP20"] = (typical * volume).rolling(20, min_periods=1).sum() / volume_sum
    data["Return"] = close.pct_change()
    data["VolumeSMA20"] = volume.rolling(20, min_periods=1).mean()
    return data


def compute_risk(frame: pd.DataFrame, benchmark: pd.DataFrame | None = None) -> dict[str, float]:
    returns = frame["Close"].pct_change().dropna()
    if len(returns) < 10:
        return {}
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    downside = returns[returns < 0]
    vol = returns.std()
    stats = {
        "Annualized return": float(wealth.iloc[-1] ** (252 / len(returns)) - 1) if wealth.iloc[-1] > 0 else np.nan,
        "Annualized volatility": float(vol * np.sqrt(252)),
        "Maximum drawdown": float(drawdown.min()),
        "Sharpe ratio · 0% rf": float(returns.mean() / vol * np.sqrt(252)) if vol and np.isfinite(vol) else np.nan,
        "Sortino ratio · 0% rf": float(returns.mean() * 252 / (downside.std() * np.sqrt(252))) if len(downside) > 1 and downside.std() else np.nan,
        "Historical VaR · 95%": float(returns.quantile(0.05)),
        "Historical CVaR · 95%": float(returns[returns <= returns.quantile(0.05)].mean()),
    }
    if benchmark is not None and not benchmark.empty:
        benchmark_returns = benchmark["Close"].pct_change().dropna()
        aligned = pd.concat([returns.rename("asset"), benchmark_returns.rename("benchmark")], axis=1).dropna()
        if len(aligned) > 20 and aligned["benchmark"].var() > 0:
            stats["Beta vs benchmark"] = float(aligned["asset"].cov(aligned["benchmark"]) / aligned["benchmark"].var())
            stats["Correlation vs benchmark"] = float(aligned["asset"].corr(aligned["benchmark"]))
    return stats


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = add_indicators(frame)
    close = data.Close
    for lag in [1, 2, 3, 5, 10, 20]:
        data[f"ret_{lag}"] = close.pct_change(lag)
    data["volatility_20"] = data.Return.rolling(20).std()
    data["volume_change"] = data.Volume.pct_change().replace([np.inf, -np.inf], np.nan)
    data["sma20_gap"] = close / data.SMA20 - 1
    data["sma50_gap"] = close / data.SMA50 - 1
    data["rsi_scaled"] = data.RSI / 100
    data["macd_scaled"] = data.MACD / close.replace(0, np.nan)
    data["atr_scaled"] = data.ATR / close.replace(0, np.nan)
    return data.replace([np.inf, -np.inf], np.nan)


def run_forecast(frame: pd.DataFrame, horizon: int, model_name: str) -> dict[str, Any]:
    data = build_features(frame)
    features = [
        "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
        "volatility_20", "volume_change", "sma20_gap", "sma50_gap",
        "rsi_scaled", "macd_scaled", "atr_scaled",
    ]
    data["target"] = data.Close.shift(-horizon) / data.Close - 1
    clean = data.dropna(subset=features + ["target"]).copy()
    if len(clean) < max(200, horizon + 180):
        raise ValueError(
            f"Not enough clean observations for a {horizon}-bar forecast. "
            "Select a longer history window or a shorter horizon."
        )

    split = int(len(clean) * 0.8)
    train_end = split - horizon
    if train_end < 120 or len(clean) - split < 25:
        raise ValueError("Not enough observations after the chronological purge gap.")

    x_train = clean[features].iloc[:train_end]
    y_train = clean.target.iloc[:train_end]
    x_test = clean[features].iloc[split:]
    y_test = clean.target.iloc[split:]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=240, max_depth=6, min_samples_leaf=4,
            n_jobs=-1, random_state=17,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=240, max_depth=6, min_samples_leaf=4,
            n_jobs=-1, random_state=17,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=15, l2_regularization=2.0,
            random_state=17,
        ),
        "Ridge Regression": make_pipeline(
            SimpleImputer(), StandardScaler(), Ridge(alpha=8.0),
        ),
    }
    if model_name not in models:
        raise ValueError("Unknown model selection.")
    model = models[model_name]
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)

    latest_rows = data.dropna(subset=features)
    if latest_rows.empty:
        raise ValueError("Latest feature row is incomplete.")
    latest_features = latest_rows[features].iloc[[-1]]
    estimated_return = float(model.predict(latest_features)[0])
    residual = y_test.to_numpy() - prediction
    low_residual, high_residual = np.quantile(residual, [0.10, 0.90]) if len(residual) >= 10 else (np.nan, np.nan)
    spot = float(frame.Close.iloc[-1])

    importance = getattr(model, "feature_importances_", None)
    if importance is None and model_name == "Ridge Regression":
        try:
            importance = np.abs(model[-1].coef_)
        except Exception:
            importance = None

    return {
        "spot": spot,
        "estimate": spot * (1 + estimated_return),
        "return": estimated_return,
        "empirical_low": spot * (1 + estimated_return + low_residual) if np.isfinite(low_residual) else np.nan,
        "empirical_high": spot * (1 + estimated_return + high_residual) if np.isfinite(high_residual) else np.nan,
        "mae": float(mean_absolute_error(y_test, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "baseline_mae": float(mean_absolute_error(y_test, np.zeros(len(y_test)))),
        "directional_accuracy": float(np.mean(np.sign(y_test) == np.sign(prediction))),
        "test_index": y_test.index,
        "actual": y_test.to_numpy(),
        "predicted": prediction,
        "test_count": int(len(y_test)),
        "importance": importance,
        "features": features,
    }


def forecast_verdict(result: dict[str, Any], neutral_band: float) -> dict[str, Any]:
    """Turn a model return estimate into a cautious, validation-aware verdict."""
    expected_return = float(result.get("return", np.nan))
    mae = float(result.get("mae", np.nan))
    baseline_mae = float(result.get("baseline_mae", np.nan))
    directional_accuracy = float(result.get("directional_accuracy", np.nan))

    if not np.isfinite(expected_return):
        raw_tilt = "UNAVAILABLE"
    elif expected_return > neutral_band:
        raw_tilt = "BULLISH"
    elif expected_return < -neutral_band:
        raw_tilt = "BEARISH"
    else:
        raw_tilt = "NEUTRAL"

    beats_baseline = (
        np.isfinite(mae)
        and np.isfinite(baseline_mae)
        and mae < baseline_mae
    )
    directional_edge = np.isfinite(directional_accuracy) and directional_accuracy > 0.50
    validation_passed = beats_baseline and directional_edge
    verdict = raw_tilt if validation_passed else "INCONCLUSIVE"

    if validation_passed:
        validation_note = "Holdout MAE beat the zero-return baseline and directional accuracy exceeded 50%."
    elif not beats_baseline and not directional_edge:
        validation_note = "The model did not beat the zero-return baseline and directional accuracy did not exceed 50%."
    elif not beats_baseline:
        validation_note = "The model did not beat the zero-return baseline on holdout MAE."
    else:
        validation_note = "Directional accuracy did not exceed 50% on the holdout sample."

    return {
        "verdict": verdict,
        "raw_tilt": raw_tilt,
        "validation_passed": validation_passed,
        "validation_note": validation_note,
    }


def combined_forecast_verdict(short_view: dict[str, Any], long_view: dict[str, Any]) -> str:
    """Summarize agreement between independently validated short/long views."""
    short_label = short_view["verdict"]
    long_label = long_view["verdict"]
    if short_label == "INCONCLUSIVE" and long_label == "INCONCLUSIVE":
        return "INCONCLUSIVE · neither horizon passed model validation"
    if short_label == long_label and short_label in {"BULLISH", "BEARISH"}:
        return f"{short_label} · both horizons agree"
    if short_label == long_label == "NEUTRAL":
        return "NEUTRAL · both horizons agree"
    if short_label != "INCONCLUSIVE" and long_label != "INCONCLUSIVE":
        return "MIXED · short- and long-term signals differ"
    return "PARTIAL CONFIRMATION · only one horizon passed model validation"


def evaluate_alert(alert: pd.Series, price: float, rsi_value: float | None) -> bool:
    if not bool(alert.get("active", 1)):
        return False
    alert_type = str(alert.get("alert_type", "price")).lower()
    operator = str(alert.get("operator", "above")).lower()
    threshold = float(alert.get("threshold", np.nan))
    value = price if alert_type == "price" else rsi_value
    if value is None or not np.isfinite(value) or not np.isfinite(threshold):
        return False
    return value >= threshold if operator == "above" else value <= threshold


def position_size(capital: float, risk_percent: float, entry: float, stop: float) -> dict[str, float | int]:
    risk_budget = capital * risk_percent / 100
    per_share_risk = abs(entry - stop)
    if per_share_risk <= 0 or entry <= 0:
        raise ValueError("Entry and stop must be positive and different.")
    quantity = max(0, math.floor(risk_budget / per_share_risk))
    return {
        "risk_budget": risk_budget,
        "quantity": quantity,
        "notional": quantity * entry,
        "planned_loss": quantity * per_share_risk,
    }


# ------------------------- MAIN-PAGE NAVIGATION ------------------------------
# Navigation is deliberately rendered in the main page, not in the sidebar.
# Workspace buttons act as top-level tabs; page buttons act as the second row.
# No dropdowns are used for navigation.

def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


if "sv_nav_group" not in st.session_state:
    st.session_state.sv_nav_group = next(
        (group for group, pages in NAV_GROUPS.items()
         if st.session_state.sv_page in pages),
        "MARKET",
    )

if st.session_state.sv_nav_group not in NAV_GROUPS:
    st.session_state.sv_nav_group = "MARKET"

# Remember the most recently opened page in each workspace.
for _group_name, _group_pages in NAV_GROUPS.items():
    _memory_key = "sv_last_page_" + _slug(_group_name)
    if st.session_state.get(_memory_key) not in _group_pages:
        st.session_state[_memory_key] = (
            st.session_state.sv_page
            if st.session_state.sv_page in _group_pages
            else _group_pages[0]
        )

# Main-page product masthead.
st.markdown(
    "<div style='display:flex;align-items:flex-end;justify-content:space-between;gap:18px;flex-wrap:wrap;margin-bottom:18px'>"
    "<div><div class='sv-brand'>STOCK<span>VISION</span> AI</div>"
    f"<div class='sv-tagline'>{APP_TAGLINE}</div></div>"
    "<div style='text-align:right'><span class='sv-pill'>PUBLIC DATA MODE</span> "
    f"<div class='sv-tagline'>{DATA_SOURCE} · v{APP_VERSION}</div></div></div>",
    unsafe_allow_html=True,
)

# Workspace tabs: large clickable buttons across the top of the main page.
workspace_names = list(NAV_GROUPS.keys())
workspace_columns = st.columns(len(workspace_names), gap="small")
for _column, _workspace in zip(workspace_columns, workspace_names):
    with _column:
        _is_active = st.session_state.sv_nav_group == _workspace
        if st.button(
            _workspace,
            key="sv_group_tab_" + _slug(_workspace),
            type="primary" if _is_active else "secondary",
            width="stretch",
        ):
            st.session_state.sv_nav_group = _workspace
            st.session_state.sv_page = st.session_state[
                "sv_last_page_" + _slug(_workspace)
            ]
            st.rerun()

selected_group = st.session_state.sv_nav_group
selected_pages = NAV_GROUPS[selected_group]
page_memory_key = "sv_last_page_" + _slug(selected_group)

if st.session_state.sv_page not in selected_pages:
    remembered_page = st.session_state.get(page_memory_key)
    st.session_state.sv_page = remembered_page if remembered_page in selected_pages else selected_pages[0]
    st.session_state[page_memory_key] = st.session_state.sv_page

# Individual pages appear as a second horizontal tab strip.
st.markdown(
    "<div class='sv-nav-caption'>" + selected_group + " / SELECT A PAGE</div>",
    unsafe_allow_html=True,
)

# Use up to four page tabs per row so labels remain readable on smaller screens.
for _start in range(0, len(selected_pages), 4):
    _page_chunk = selected_pages[_start:_start + 4]
    _page_columns = st.columns(len(_page_chunk), gap="small")
    for _column, _page_name in zip(_page_columns, _page_chunk):
        with _column:
            _page_active = st.session_state.sv_page == _page_name
            if st.button(
                _page_name,
                key="sv_page_tab_" + _slug(_page_name),
                type="primary" if _page_active else "secondary",
                width="stretch",
            ):
                st.session_state.sv_page = _page_name
                st.session_state[page_memory_key] = _page_name
                st.rerun()

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
st.markdown("---")

# Google-style global search with instant client filtering and debounced Yahoo enrichment.
def build_live_search_options(query: str) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for name, symbol in COMPANY_DIRECTORY.items():
        key = ("company", symbol)
        if key in seen:
            continue
        seen.add(key)
        options.append({
            "label": name,
            "subtitle": f"NSE · {symbol.replace('.NS', '')}",
            "value": symbol,
            "symbol": symbol,
            "kind": "Company",
            "type": "company",
        })

    for category, category_items in INDEX_CATALOG.items():
        for name, symbol in category_items.items():
            key = ("index", name)
            if key in seen:
                continue
            seen.add(key)
            options.append({
                "label": name.replace(" · ETF PROXY", " (ETF proxy)"),
                "subtitle": category + (f" · {symbol}" if symbol else " · Official symbol unavailable from current provider"),
                "value": name,
                "symbol": symbol,
                "kind": "Index",
                "type": "index",
            })

    topics = [
        ("Banking sector", "Sector research"), ("IT sector", "Sector research"),
        ("Defence sector", "Sector research"), ("Pharma sector", "Sector research"),
        ("Auto sector", "Sector research"), ("FMCG sector", "Sector research"),
        ("Metal sector", "Sector research"), ("Energy sector", "Sector research"),
        ("Infrastructure sector", "Sector research"), ("Market outlook", "Market research"),
        ("Indian economy", "Market research"), ("Results and earnings", "Company research"),
    ]
    for label, subtitle in topics:
        options.append({"label": label, "subtitle": subtitle, "value": label, "kind": "Topic", "type": "topic"})

    q = str(query or "").strip()
    if len(q) >= 2:
        # Remote search is cached for ten minutes; suggestions still filter locally
        # on every keystroke, while Yahoo results are refreshed after a short debounce.
        lowered = q.lower()
        known_names = [o["label"].lower() for o in options]
        if not any(name.startswith(lowered) for name in known_names):
            try:
                for name, symbol in find_yahoo_equity_symbols(q):
                    key = ("company", symbol)
                    if key in seen:
                        continue
                    seen.add(key)
                    options.insert(0, {
                        "label": name,
                        "subtitle": f"Yahoo Finance match · {symbol}",
                        "value": symbol,
                        "symbol": symbol,
                        "kind": "Company",
                        "type": "company",
                    })
            except Exception:
                pass
    return options


def route_live_search_selection(item: dict[str, Any]) -> None:
    item_type = str(item.get("type", ""))
    if item_type == "company":
        symbol = str(item.get("symbol") or item.get("value") or "")
        if symbol:
            st.session_state.sv_global_symbol = symbol.replace(".NS", "").replace(".BO", "")
            st.session_state.sv_nav_group = "MARKET"
            st.session_state.sv_page = "Explore Stocks"
            st.session_state["sv_last_page_market"] = "Explore Stocks"
    elif item_type == "index":
        index_name = str(item.get("value") or item.get("label") or "")
        st.session_state["sv_dashboard_index_pick"] = [index_name]
        st.session_state["sv_dashboard_index_search_name"] = index_name
        st.session_state.sv_nav_group = "MARKET"
        st.session_state.sv_page = "Market Dashboard"
        st.session_state["sv_last_page_market"] = "Market Dashboard"
    else:
        query = str(item.get("value") or item.get("label") or "")
        st.session_state["sv_news_search_query"] = query
        st.session_state["news_query_input"] = query
        st.session_state.sv_nav_group = "WORKSPACE"
        st.session_state.sv_page = "News & Sentiment"
        st.session_state["sv_last_page_workspace"] = "News & Sentiment"


control_cols = st.columns([3.2, 1.0], gap="medium")
with control_cols[0]:
    search_query = st.session_state.get("sv_live_search_query", "")
    search_options = build_live_search_options(search_query)
    live_search_event = sv_live_search_component(
        options=search_options,
        query=search_query,
        key="sv_live_search_component",
        default=None,
    )

    if isinstance(live_search_event, dict):
        action = live_search_event.get("action")
        event_query = str(live_search_event.get("query", "")).strip()
        if action == "query" and event_query != st.session_state.get("sv_live_search_query", ""):
            st.session_state["sv_live_search_query"] = event_query
            st.rerun()
        elif action in {"select", "submit"}:
            event_key = (action, event_query, str((live_search_event.get("item") or {}).get("value", "")))
            if st.session_state.get("sv_live_search_processed") != event_key:
                st.session_state["sv_live_search_processed"] = event_key
                if action == "select" and isinstance(live_search_event.get("item"), dict):
                    item = live_search_event["item"]
                    st.session_state["sv_live_search_query"] = str(item.get("label") or event_query)
                    route_live_search_selection(item)
                    st.rerun()
                elif event_query:
                    resolved = resolve_company_or_index(event_query)
                    if resolved and resolved[0] == "company":
                        route_live_search_selection({"type": "company", "symbol": resolved[1], "value": resolved[1], "label": event_query})
                        st.session_state["sv_live_search_query"] = event_query
                        st.rerun()
                    elif resolved and resolved[0] == "index":
                        route_live_search_selection({"type": "index", "value": resolved[1], "label": event_query})
                        st.session_state["sv_live_search_query"] = event_query
                        st.rerun()
                    else:
                        compact = event_query.upper().replace(" ", "")
                        topical_terms = {
                            "sector", "outlook", "performance", "news", "market", "banking", "bank",
                            "pharma", "defence", "defense", "forecast", "economy", "inflation", "policy",
                            "results", "stocks", "finance", "financial", "auto", "it", "fmcg", "metal",
                            "energy", "realty", "infrastructure", "consumption", "manufacturing", "share", "price",
                        }
                        is_topic = bool(set(re.findall(r"[a-z]+", event_query.lower())) & topical_terms)
                        if not is_topic and re.fullmatch(r"[A-Z0-9&_.^=-]{1,32}", compact):
                            try:
                                route_live_search_selection({"type": "company", "symbol": normalize_symbol(compact), "value": normalize_symbol(compact), "label": event_query})
                                st.session_state["sv_live_search_query"] = event_query
                                st.rerun()
                            except ValueError:
                                pass
                        st.session_state["sv_news_search_query"] = event_query
                        st.session_state["news_query_input"] = event_query
                        st.session_state.sv_nav_group = "WORKSPACE"
                        st.session_state.sv_page = "News & Sentiment"
                        st.session_state["sv_last_page_workspace"] = "News & Sentiment"
                        st.session_state["sv_live_search_query"] = event_query
                        st.rerun()

with control_cols[1]:
    st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
    st.markdown("<span class='sv-pill'>READ-ONLY RESEARCH</span>", unsafe_allow_html=True)


page = st.session_state.sv_page
DEFAULT_SYMBOL = st.session_state.sv_global_symbol


# =============================================================================
# 1. MARKET DASHBOARD
# =============================================================================
if page == "Market Dashboard":
    page_header(
        "MARKET INTELLIGENCE / INDIA",
        "Market overview",
        "Indian benchmarks, saved equities and sector/thematic index performance.",
    )
    st.markdown(
        f"<span class='sv-pill'>DATA SOURCE · {DATA_SOURCE.upper()}</span> "
        f"<span class='sv-pill'>RETRIEVED · {datetime.now().strftime('%d %b %Y · %H:%M')}</span>",
        unsafe_allow_html=True,
    )

    snapshot_names = ["NIFTY 50", "NIFTY BANK", "NIFTY IT", "SENSEX"]
    index_results: list[tuple[str, pd.DataFrame]] = []
    for index_name in snapshot_names:
        ticker = INDEXES.get(index_name)
        frame = get_history(ticker, "5d") if ticker else pd.DataFrame()
        if not frame.empty:
            index_results.append((index_name, frame))

    section("Benchmark snapshot", "Latest available provider observations; timestamps can differ by instrument.")
    if index_results:
        columns = st.columns(min(4, len(index_results)))
        for column, (name, frame) in zip(columns, index_results):
            last = float(frame.Close.iloc[-1])
            prior = float(frame.Close.iloc[-2]) if len(frame) > 1 else np.nan
            change = last / prior - 1 if prior else np.nan
            with column:
                column.metric(name, nfmt(last), pct(change))
    else:
        empty_state("Benchmark observations are unavailable from the current provider.")

    tab_overview, tab_performance = st.tabs(["Overview", "Index performance"])
    with tab_overview:
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            panel("Tracked market", "Daily close and percentage change for your saved watchlist or default sample universe.")
            saved = db_get_watchlist()
            symbols = saved.symbol.tolist() if not saved.empty else DEFAULT_UNIVERSE
            market_rows = []
            for symbol in symbols[:25]:
                history = get_history(symbol, "5d")
                if len(history) > 1:
                    last = float(history.Close.iloc[-1])
                    previous = float(history.Close.iloc[-2])
                    market_rows.append({
                        "Ticker": symbol.replace(".NS", ""),
                        "Last close": last,
                        "Daily change": last / previous - 1 if previous else np.nan,
                        "Volume": float(history.Volume.iloc[-1]),
                    })
            if market_rows:
                market_table = pd.DataFrame(market_rows).sort_values("Daily change", ascending=False)
                st.dataframe(
                    market_table, width="stretch", hide_index=True,
                    column_config={
                        "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                        "Daily change": st.column_config.NumberColumn(format="%.2%"),
                        "Volume": st.column_config.NumberColumn(format="localized"),
                    },
                )
            else:
                empty_state("No stock quotes were returned for the selected universe.")
        with right:
            panel("Market performance", "Six-month normalized close series. Each instrument starts at 100.")
            relative: dict[str, pd.Series] = {}
            for name in snapshot_names:
                frame = get_history(INDEXES[name], "6mo")
                if not frame.empty:
                    relative[name] = frame.Close / frame.Close.iloc[0] * 100
            if relative:
                st.plotly_chart(line_chart(relative, "Benchmark comparison · indexed to 100"), width="stretch")
            else:
                empty_state("Benchmark history is currently unavailable.")
        st.markdown("---")
        panel("Market breadth", "Exchange-wide advances/declines and official breadth are not inferred from a sample universe.")
        st.info("An official NSE market-breadth feed is not configured. No synthetic advances, declines or gainers/losers are generated.")

    with tab_performance:
        panel("Index performance explorer", "Search across broad-market, banking, sectoral and thematic indices.")
        category_options_list = ["All categories"] + list(INDEX_CATALOG.keys())
        category = st.selectbox("Index category", category_options_list, key="dashboard_index_category")
        if category == "All categories":
            category_options = [name for group in INDEX_CATALOG.values() for name in group]
        else:
            category_options = list(INDEX_CATALOG[category].keys())
        saved_pick = st.session_state.get("sv_dashboard_index_pick", [])
        defaults = [name for name in saved_pick if name in category_options]
        if not defaults:
            defaults = [name for name in ["NIFTY 50", "NIFTY BANK", "NIFTY IT"] if name in category_options] or category_options[:2]
        selected_indexes = st.multiselect(
            "Search and select indices", options=category_options, default=defaults,
            key="dashboard_indexes_" + _slug(category),
        )
        period_choice = st.radio(
            "History range", ["1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom"],
            index=3, horizontal=True, key="dashboard_index_period_preset",
        )
        period_map = {"1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y", "3Y": "3y", "5Y": "5y", "All": "max", "Custom": "max"}
        custom_range = None
        if period_choice == "Custom":
            custom_range = st.date_input(
                "Custom date range", value=(datetime.now().date().replace(year=datetime.now().year - 1), datetime.now().date()),
                key="dashboard_index_custom_dates",
            )
        series: dict[str, pd.Series] = {}
        rows = []
        for name in selected_indexes:
            ticker = next((items[name] for items in INDEX_CATALOG.values() if name in items), None)
            frame = get_history(ticker, period_map[period_choice]) if ticker else pd.DataFrame()
            if period_choice == "Custom" and isinstance(custom_range, tuple) and len(custom_range) == 2:
                start_date, end_date = custom_range
                idx_dates = pd.to_datetime(frame.index).date if not frame.empty else []
                if not frame.empty:
                    frame = frame.loc[(idx_dates >= start_date) & (idx_dates <= end_date)]
            if not frame.empty:
                series[name] = frame.Close / frame.Close.iloc[0] * 100
                rows.append({
                    "Index": name,
                    "Latest value": float(frame.Close.iloc[-1]),
                    "Period return": float(frame.Close.iloc[-1] / frame.Close.iloc[0] - 1),
                    "Latest observation": pd.Timestamp(frame.index[-1]).strftime("%d %b %Y"),
                    "Data symbol": ticker,
                })
        if series:
            st.plotly_chart(line_chart(series, f"Normalized index performance · {period_choice} · first observation = 100", "Index"), width="stretch")
            summary = pd.DataFrame(rows).sort_values("Period return", ascending=False)
            st.dataframe(summary, width="stretch", hide_index=True, column_config={
                "Latest value": st.column_config.NumberColumn(format="localized"),
                "Period return": st.column_config.NumberColumn(format="%.2%"),
            })
            export_csv(summary, "stockvision_index_comparison.csv", "Export index comparison")
        else:
            st.warning("No observations were returned for the selected indices and period. Some index codes may not be available from Yahoo Finance.")
        st.caption(
            "Yahoo Finance index symbols are not a complete NSE index feed. NIFTY INDIA DEFENCE is shown as the MODEFENCE.NS ETF proxy, "
            "not the official index level. Check the source symbol before interpreting proxy performance."
        )

# =============================================================================
# 2. EXPLORE STOCKS
# =============================================================================
elif page == "Explore Stocks":
    page_header(
        "COMPANY INTELLIGENCE / SINGLE STOCK",
        "Explore stocks",
        "Company profile, market snapshot, price structure and provider-reported fundamentals.",
    )
    col_symbol, col_period = st.columns([1, 2])
    with col_symbol:
        symbol = symbol_input("explore_symbol", DEFAULT_SYMBOL)
    with col_period:
        period = st.selectbox("History window", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"], index=4, key="explore_period")

    frame = fetch_or_warn(symbol, period) if symbol else None
    if frame is not None:
        info = get_company_info(symbol)
        last = float(frame.Close.iloc[-1])
        previous = float(frame.Close.iloc[-2]) if len(frame) > 1 else np.nan
        daily_change = last / previous - 1 if previous else np.nan
        one_year = get_history(symbol, "1y")
        intraday = get_history(symbol, "1d", "5m")
        day_frame = intraday if not intraday.empty else frame.tail(1)
        today_high = float(day_frame.High.max()) if not day_frame.empty else np.nan
        today_low = float(day_frame.Low.min()) if not day_frame.empty else np.nan
        open_price = float(day_frame.Open.iloc[0]) if not day_frame.empty else info.get("regularMarketOpen")
        prev_close = info.get("regularMarketPreviousClose")
        if prev_close is None and len(frame) > 1:
            prev_close = float(frame.Close.iloc[-2])
        total_volume = float(day_frame.Volume.sum()) if not day_frame.empty else np.nan
        if not intraday.empty and intraday.Volume.sum() > 0:
            typical = (intraday.High + intraday.Low + intraday.Close) / 3
            average_traded_price = float((typical * intraday.Volume).sum() / intraday.Volume.sum())
            last_bar_volume = float(intraday.Volume.iloc[-1])
            last_time = pd.Timestamp(intraday.index[-1]).strftime("%d %b %Y · %H:%M")
        else:
            average_traded_price = np.nan
            last_bar_volume = np.nan
            last_time = pd.Timestamp(frame.index[-1]).strftime("%d %b %Y")
        traded_value = average_traded_price * total_volume if np.isfinite(average_traded_price) and np.isfinite(total_volume) else np.nan
        week_high = info.get("fiftyTwoWeekHigh")
        week_low = info.get("fiftyTwoWeekLow")
        if not np.isfinite(float(week_high)) if week_high is not None else True:
            week_high = float(one_year.High.max()) if not one_year.empty else np.nan
        if not np.isfinite(float(week_low)) if week_low is not None else True:
            week_low = float(one_year.Low.min()) if not one_year.empty else np.nan

        head_cols = st.columns(3)
        head_cols[0].metric("Latest close", inr(last), pct(daily_change))
        head_cols[1].metric("Market capitalization", short_num(info.get("marketCap")))
        head_cols[2].metric("Trailing P/E", nfmt(info.get("trailingPE")))

        st.markdown("---")
        market_col, fundamentals_col = st.columns([1.15, 1], gap="large")
        with market_col:
            st.markdown("### Live market snapshot")
            a, b = st.columns(2)
            a.metric("Today's low", inr(today_low))
            b.metric("Today's high", inr(today_high))
            if week_low is not None and week_high is not None and np.isfinite(float(week_low)) and np.isfinite(float(week_high)) and float(week_high) > float(week_low):
                position = max(0.0, min(1.0, (last - float(week_low)) / (float(week_high) - float(week_low))))
                st.caption(f"52-week range · {inr(week_low)} to {inr(week_high)}")
                st.progress(position, text=f"Last close within 52-week range · {position:.0%}")
            a, b = st.columns(2)
            a.metric("52-week low", inr(week_low))
            b.metric("52-week high", inr(week_high))
            a, b = st.columns(2)
            a.metric("Open", inr(open_price))
            b.metric("Previous close", inr(prev_close))
            a, b = st.columns(2)
            a.metric("Avg. traded price*", inr(average_traded_price))
            b.metric("Volume (shares)", short_num(total_volume))
            a, b = st.columns(2)
            a.metric("Intraday price range", f"{inr(today_low)} – {inr(today_high)}")
            b.metric("Approx. traded value*", short_num(traded_value))
            a, b = st.columns(2)
            a.metric("Last bar volume", short_num(last_bar_volume))
            b.metric("Last observation", last_time)
        with fundamentals_col:
            st.markdown("### Fundamentals")
            fundamental_fields = [
                ("Market cap", short_num(info.get("marketCap"))),
                ("ROE", pct(info.get("returnOnEquity"), signed=False)),
                ("P/E ratio", nfmt(info.get("trailingPE"))),
                ("P/B ratio", nfmt(info.get("priceToBook"))),
                ("Industry P/E", nfmt(info.get("industryPE"))),
                ("Dividend yield", pct(info.get("dividendYield"), signed=False)),
                ("ROA", pct(info.get("returnOnAssets"), signed=False)),
                ("Net margin", pct(info.get("profitMargins"), signed=False)),
            ]
            for idx in range(0, len(fundamental_fields), 2):
                a, b = st.columns(2)
                a.metric(fundamental_fields[idx][0], fundamental_fields[idx][1])
                b.metric(fundamental_fields[idx + 1][0], fundamental_fields[idx + 1][1])
        st.caption("*Average traded price is an approximate 5-minute-bar volume-weighted typical price; traded value is approximate. Yahoo data may be delayed. Last bar volume is not an exchange-reported last-trade quantity.")

        st.markdown("---")
        overlay_cols = ["SMA20", "SMA50", "SMA200"]
        st.plotly_chart(technical_chart(frame, f"{symbol} · price structure", overlay_cols, show_volume=True), width="stretch")
        data_note(frame)

        left, right = st.columns([1.45, 1], gap="large")
        with left:
            panel("Company profile")
            st.markdown(f"**{info.get('longName') or symbol}**")
            st.write(info.get("longBusinessSummary") or "A company description is unavailable from the current provider.")
        with right:
            panel("Company classification")
            st.write(f"**Sector:** {info.get('sector') or '—'}")
            st.write(f"**Industry:** {info.get('industry') or '—'}")
            st.write(f"**Exchange:** {info.get('exchange') or '—'}")
            website = info.get("website")
            if website:
                st.markdown(f"**Website:** [{website}]({website})")
            else:
                st.write("**Website:** —")
        with st.form("explore_add_watch"):
            label = st.text_input("Watchlist label (optional)", value=info.get("longName") or "")
            add = st.form_submit_button("＋ Add to watchlist", type="primary")
            if add:
                db_add_watch(symbol, label)
                st.success(f"{symbol} added to your watchlist.")

# =============================================================================
# 3. TECHNICAL ANALYSIS
# =============================================================================
elif page == "Technical Analysis":
    page_header(
        "QUANT RESEARCH / PRICE STRUCTURE",
        "Technical analysis",
        "Trend, momentum, volatility and volume indicators with a cleaner, configurable chart.",
    )
    symbol = symbol_input("technical_symbol", DEFAULT_SYMBOL)
    frame = fetch_or_warn(symbol, "3y") if symbol else None
    if frame is not None:
        data = add_indicators(frame)
        last = data.iloc[-1]
        control_cols = st.columns(4)
        show_sma20 = control_cols[0].checkbox("SMA 20", value=True, key="ta_sma20")
        show_sma50 = control_cols[1].checkbox("SMA 50", value=True, key="ta_sma50")
        show_sma200 = control_cols[2].checkbox("SMA 200", value=False, key="ta_sma200")
        show_volume = control_cols[3].checkbox("Volume pane", value=True, key="ta_volume")
        overlays = [name for name, enabled in [("SMA20", show_sma20), ("SMA50", show_sma50), ("SMA200", show_sma200)] if enabled]
        st.plotly_chart(technical_chart(frame, f"{symbol} · candlestick and selected moving averages", overlays, show_volume), width="stretch")

        section("Indicator snapshot", "Latest available observation")
        metrics = st.columns(6)
        metrics[0].metric("RSI · 14", nfmt(last.RSI))
        metrics[1].metric("MACD", nfmt(last.MACD))
        metrics[2].metric("ATR · 14", inr(last.ATR))
        metrics[3].metric("ADX", "Unavailable")
        metrics[4].metric("SMA · 50", inr(last.SMA50))
        metrics[5].metric("SMA · 200", inr(last.SMA200))

        st.markdown("---")
        section("Momentum and volatility", "Separate panels keep RSI and MACD readable.")
        figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08, row_heights=[.5, .5])
        figure.add_trace(go.Scatter(x=data.index, y=data.RSI, name="RSI 14", line=dict(color=C["purple"], width=1.8)), row=1, col=1)
        figure.add_hline(y=70, line_dash="dot", line_color=C["red"], row=1, col=1)
        figure.add_hline(y=30, line_dash="dot", line_color=C["green"], row=1, col=1)
        figure.add_trace(go.Scatter(x=data.index, y=data.MACD, name="MACD", line=dict(color=C["accent"], width=1.8)), row=2, col=1)
        figure.add_trace(go.Scatter(x=data.index, y=data.MACDSignal, name="Signal", line=dict(color=C["gold"], width=1.4)), row=2, col=1)
        figure.add_trace(go.Bar(x=data.index, y=data.MACDHist, name="Histogram", opacity=.35), row=2, col=1)
        figure.update_yaxes(title_text="RSI", range=[0, 100], row=1, col=1)
        figure.update_yaxes(title_text="MACD", row=2, col=1)
        st.plotly_chart(chart_layout(figure, 560), width="stretch")

        section("Technical observations", "Descriptive conditions; not trade instructions")
        observations = [
            ("Trend vs SMA 50", "Above" if pd.notna(last.SMA50) and last.Close > last.SMA50 else "Below / unavailable"),
            ("Trend vs SMA 200", "Above" if pd.notna(last.SMA200) and last.Close > last.SMA200 else "Below / unavailable"),
            ("RSI condition", "Overbought zone" if last.RSI >= 70 else "Oversold zone" if last.RSI <= 30 else "Neutral zone"),
            ("MACD condition", "Above signal" if last.MACD > last.MACDSignal else "Below signal"),
            ("Bollinger position", "Above upper band" if last.Close > last.BBUpper else "Below lower band" if last.Close < last.BBLower else "Within bands"),
            ("Volume vs 20-day average", "Above average" if last.Volume > last.VolumeSMA20 else "Below average"),
        ]
        st.dataframe(pd.DataFrame(observations, columns=["Dimension", "Latest observation"]), width="stretch", hide_index=True)
        with st.expander("Indicator definitions"):
            st.write("**SMA / EMA:** rolling and exponentially weighted average prices.")
            st.write("**RSI:** momentum oscillator scaled from 0 to 100.")
            st.write("**MACD:** difference between 12- and 26-period exponential averages, with a 9-period signal line.")
            st.write("**Bollinger Bands:** 20-period mean with bands two standard deviations away.")
            st.write("**ATR:** 14-period average true range, a measure of historical price movement.")
            st.write("**VWAP20:** rolling 20-observation volume-weighted typical-price approximation, not exchange tick VWAP.")
        data_note(frame)

# =============================================================================
# 4. FUNDAMENTAL ANALYSIS
# =============================================================================
elif page == "Fundamental Analysis":
    page_header(
        "COMPANY INTELLIGENCE / FINANCIAL STATEMENTS",
        "Fundamental analysis",
        "Visual statement trends, key ratios and company fundamentals.",
    )
    symbol = symbol_input("fund_symbol", DEFAULT_SYMBOL)
    info = get_company_info(symbol) if symbol else {}
    if not info:
        empty_state("Fundamental information was not returned for this ticker. Verify the symbol or retry later.")
    else:
        st.markdown(f"### {info.get('longName') or symbol}")
        overview_fields = [
            ("Market cap", short_num(info.get("marketCap"))),
            ("Trailing P/E", nfmt(info.get("trailingPE"))),
            ("Forward P/E", nfmt(info.get("forwardPE"))),
            ("P/B", nfmt(info.get("priceToBook"))),
            ("EPS · trailing", inr(info.get("trailingEps"))),
            ("ROE", pct(info.get("returnOnEquity"), signed=False)),
            ("ROA", pct(info.get("returnOnAssets"), signed=False)),
            ("Operating margin", pct(info.get("operatingMargins"), signed=False)),
            ("Net margin", pct(info.get("profitMargins"), signed=False)),
            ("Gross margin", pct(info.get("grossMargins"), signed=False)),
            ("Debt / equity", nfmt(info.get("debtToEquity"))),
            ("Current ratio", nfmt(info.get("currentRatio"))),
            ("Revenue growth", pct(info.get("revenueGrowth"), signed=False)),
            ("Earnings growth", pct(info.get("earningsGrowth"), signed=False)),
            ("Dividend yield", pct(info.get("dividendYield"), signed=False)),
            ("Free cash flow", short_num(info.get("freeCashflow"))),
        ]
        for start in range(0, len(overview_fields), 4):
            cols = st.columns(4)
            for col, (label, value) in zip(cols, overview_fields[start:start + 4]):
                col.metric(label, value)

        st.markdown("---")
        period_choice = st.radio("Financial statement period", ["Quarterly P&L", "Annual P&L", "Cash Flow", "Balance Sheet", "Ratios"], horizontal=True, key="fund_statement_period")
        frequency = "quarterly" if period_choice == "Quarterly P&L" else "annual"
        if period_choice != "Ratios":
            with st.spinner("Retrieving provider-reported financial statements…"):
                statements = get_statements(symbol, frequency)
            if period_choice in {"Quarterly P&L", "Annual P&L"}:
                statement = statements.get("Income statement", pd.DataFrame())
                metric_definitions = {
                    "Revenue": ["Total Revenue", "Operating Revenue", "Total Operating Revenue"],
                    "Operating expenses": ["Operating Expense", "Total Expenses"],
                    "Operating profit": ["Operating Income", "EBIT"],
                    "Depreciation": ["Reconciled Depreciation", "Depreciation And Amortization"],
                    "Interest": ["Interest Expense", "Interest Expense Non Operating"],
                    "Tax": ["Tax Provision"],
                    "Net profit": ["Net Income", "Net Income Common Stockholders"],
                }
                display_frame = statement_period_frame(statement, metric_definitions)
                if display_frame.empty:
                    st.info("Income statement rows are unavailable from the current provider.")
                else:
                    table = display_frame.copy()
                    table.index = [pd.Timestamp(x).strftime("%b %Y") for x in table.index]
                    st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns})
                    chart_specs = [
                        ("Total Revenue", "Revenue trend"),
                        ("Operating Income", "Operating profit trend"),
                        ("Net Income", "Net profit trend"),
                        ("Operating Expense", "Operating expense trend"),
                    ]
                    for start in range(0, len(chart_specs), 2):
                        cols = st.columns(2)
                        for col, (metric_name, title) in zip(cols, chart_specs[start:start + 2]):
                            fig = statement_bar_chart(statement, metric_name, title)
                            if fig is not None:
                                col.plotly_chart(fig, width="stretch")
            elif period_choice == "Cash Flow":
                statement = statements.get("Cash flow", pd.DataFrame())
                metric_definitions = {
                    "Operating cash flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
                    "Investing cash flow": ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"],
                    "Financing cash flow": ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"],
                    "Free cash flow": ["Free Cash Flow"],
                }
                display_frame = statement_period_frame(statement, metric_definitions)
                if display_frame.empty:
                    st.info("Cash-flow statement rows are unavailable from the current provider.")
                else:
                    table = display_frame.copy(); table.index = [pd.Timestamp(x).strftime("%b %Y") for x in table.index]
                    st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns})
                    for label, candidates in metric_definitions.items():
                        metric_name = candidates[0]
                        fig = statement_bar_chart(statement, metric_name, label)
                        if fig is not None:
                            st.plotly_chart(fig, width="stretch")
            else:
                statement = statements.get("Balance sheet", pd.DataFrame())
                metric_definitions = {
                    "Total assets": ["Total Assets"],
                    "Total debt": ["Total Debt"],
                    "Net debt": ["Net Debt"],
                    "Shareholders' equity": ["Stockholders Equity", "Total Equity Gross Minority Interest"],
                    "Working capital": ["Working Capital"],
                }
                display_frame = statement_period_frame(statement, metric_definitions)
                if display_frame.empty:
                    st.info("Balance-sheet rows are unavailable from the current provider.")
                else:
                    table = display_frame.copy(); table.index = [pd.Timestamp(x).strftime("%b %Y") for x in table.index]
                    st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns})
                    chart_specs = [("Total Assets", "Total assets"), ("Total Debt", "Total debt"), ("Net Debt", "Net debt"), ("Working Capital", "Working capital")]
                    cols = st.columns(2)
                    for idx, (metric_name, title) in enumerate(chart_specs):
                        fig = statement_bar_chart(statement, metric_name, title)
                        if fig is not None:
                            cols[idx % 2].plotly_chart(fig, width="stretch")
            with st.expander("Raw provider statement"):
                selected_key = "Income statement" if period_choice in {"Quarterly P&L", "Annual P&L"} else "Cash flow" if period_choice == "Cash Flow" else "Balance sheet"
                raw_statement = statements.get(selected_key, pd.DataFrame())
                if raw_statement.empty:
                    st.info("No raw statement is available.")
                else:
                    st.dataframe(raw_statement, width="stretch")
        else:
            st.markdown("### Profitability, valuation and balance-sheet ratios")
            ratio_fields = [
                ("ROE", "returnOnEquity", "percent"), ("ROA", "returnOnAssets", "percent"),
                ("Operating margin", "operatingMargins", "percent"), ("Net margin", "profitMargins", "percent"),
                ("Gross margin", "grossMargins", "percent"), ("Debt / equity", "debtToEquity", "number"),
                ("Current ratio", "currentRatio", "number"), ("P/E", "trailingPE", "number"),
                ("Forward P/E", "forwardPE", "number"), ("P/B", "priceToBook", "number"),
                ("Revenue growth", "revenueGrowth", "percent"), ("Earnings growth", "earningsGrowth", "percent"),
                ("Dividend yield", "dividendYield", "percent"),
            ]
            rows = []
            for label, key, kind in ratio_fields:
                value = info.get(key)
                rows.append({"Ratio": label, "Value": pct(value, signed=False) if kind == "percent" else nfmt(value)})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown("---")
        section("Company profile")
        left, right = st.columns([1.4, 1])
        with left:
            st.write(info.get("longBusinessSummary") or "No company description is available from the provider.")
        with right:
            st.write(f"**Sector:** {info.get('sector') or '—'}")
            st.write(f"**Industry:** {info.get('industry') or '—'}")
            st.write(f"**Employees:** {short_num(info.get('fullTimeEmployees'))}")
            st.write(f"**Website:** {info.get('website') or '—'}")
        st.caption("Statement basis: provider-reported. Yahoo Finance through yfinance does not reliably expose a Standalone/Consolidated selector; verify the entity basis against exchange filings. INR statement amounts are displayed in ₹ crore (divide by 10 million).")

# =============================================================================
# 5. COMPANY COMPARISON
# =============================================================================
elif page == "Company Comparison":
    page_header(
        "RELATIVE ANALYSIS / MULTI-COMPANY",
        "Company comparison",
        "Compare company returns, valuation, growth, profitability and balance-sheet strength.",
    )
    default_names = ["Reliance Industries", "Tata Consultancy Services", "HDFC Bank", "ICICI Bank"]
    selected_names = st.multiselect(
        "Search and select companies", options=list(COMPANY_DIRECTORY.keys()),
        default=default_names, max_selections=10, key="company_comparison_names",
    )
    extra_tickers = st.text_input("Add NSE tickers not listed above (comma-separated)", placeholder="e.g. ZOMATO, TRENT, BEL")
    symbols = [COMPANY_DIRECTORY[name] for name in selected_names]
    for token in extra_tickers.split(","):
        if token.strip():
            try:
                symbols.append(normalize_symbol(token))
            except ValueError:
                st.warning(f"Skipped invalid symbol: {token.strip()}")
    symbols = list(dict.fromkeys(symbols))[:10]
    if len(symbols) < 2:
        st.info("Select at least two companies to compare.")
    else:
        period_choice = st.radio("Price performance period", ["1M", "3M", "6M", "1Y", "3Y", "5Y"], index=3, horizontal=True, key="company_comparison_period")
        months = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "5Y": 60}[period_choice]
        rows, relative = [], {}
        with st.spinner("Retrieving company market and financial data…"):
            for symbol in symbols:
                info = get_company_info(symbol)
                history = get_history(symbol, "5y")
                last = float(history.Close.iloc[-1]) if not history.empty else np.nan
                returns = {}
                if not history.empty:
                    cutoff = pd.Timestamp(history.index[-1]) - pd.DateOffset(months=months)
                    eligible = history.loc[history.index <= cutoff]
                    if not eligible.empty:
                        returns[period_choice] = last / float(eligible.Close.iloc[-1]) - 1
                    else:
                        returns[period_choice] = np.nan
                    # Additional standard returns for the comparison table.
                    for label, month_count in [("1M return", 1), ("3M return", 3), ("6M return", 6), ("1Y return", 12), ("3Y return", 36), ("5Y return", 60)]:
                        cutoff_i = pd.Timestamp(history.index[-1]) - pd.DateOffset(months=month_count)
                        eligible_i = history.loc[history.index <= cutoff_i]
                        returns[label] = last / float(eligible_i.Close.iloc[-1]) - 1 if not eligible_i.empty else np.nan
                    base = history.loc[history.index >= cutoff]
                    if base.empty:
                        base = history.tail(1)
                    relative[symbol.replace(".NS", "").replace(".BO", "")] = base.Close / base.Close.iloc[0] * 100
                else:
                    returns = {k: np.nan for k in ["1M return", "3M return", "6M return", "1Y return", "3Y return", "5Y return"]}
                rows.append({
                    "Company": info.get("shortName") or info.get("longName") or symbol.replace(".NS", ""),
                    "Ticker": symbol.replace(".NS", "").replace(".BO", ""),
                    "Last close": last,
                    **returns,
                    "Market cap": info.get("marketCap"),
                    "Trailing P/E": info.get("trailingPE"),
                    "P/B": info.get("priceToBook"),
                    "ROE": info.get("returnOnEquity"),
                    "ROCE": info.get("returnOnCapitalEmployed"),
                    "Revenue growth": info.get("revenueGrowth"),
                    "Earnings growth": info.get("earningsGrowth"),
                    "Net margin": info.get("profitMargins"),
                    "Debt / equity": info.get("debtToEquity"),
                    "Dividend yield": info.get("dividendYield"),
                })
        comparison = pd.DataFrame(rows)
        st.markdown("### Relative performance snapshot")
        best_return = comparison.loc[comparison["1Y return"].idxmax()] if comparison["1Y return"].notna().any() else None
        best_roe = comparison.loc[comparison["ROE"].idxmax()] if comparison["ROE"].notna().any() else None
        metric_cols = st.columns(3)
        metric_cols[0].metric("Companies compared", str(len(comparison)))
        metric_cols[1].metric("Best 1Y return", f"{best_return['Ticker']} · {pct(best_return['1Y return'])}" if best_return is not None else "—")
        metric_cols[2].metric("Highest reported ROE", f"{best_roe['Ticker']} · {pct(best_roe['ROE'], signed=False)}" if best_roe is not None else "—")

        pct_cols = ["1M return", "3M return", "6M return", "1Y return", "3Y return", "5Y return", "ROE", "ROCE", "Revenue growth", "Earnings growth", "Net margin", "Dividend yield"]
        table_config = {
            "Last close": st.column_config.NumberColumn(format="₹%.2f"),
            "Market cap": st.column_config.NumberColumn(format="localized"),
            "Trailing P/E": st.column_config.NumberColumn(format="%.2f"),
            "P/B": st.column_config.NumberColumn(format="%.2f"),
            "Debt / equity": st.column_config.NumberColumn(format="%.2f"),
        }
        for col in pct_cols:
            table_config[col] = st.column_config.NumberColumn(format="%.2%")
        st.dataframe(comparison, width="stretch", hide_index=True, column_config=table_config)
        if relative:
            st.plotly_chart(line_chart(relative, f"Relative price performance · {period_choice} · first observation = 100"), width="stretch")
        # Peer comparison charts for selected financial dimensions.
        chart_metric = st.selectbox("Compare financial metric", ["ROE", "Net margin", "Revenue growth", "Earnings growth", "Trailing P/E", "Debt / equity", "Market cap"], key="comparison_chart_metric")
        metric_frame = comparison[["Ticker", chart_metric]].dropna().sort_values(chart_metric, ascending=False)
        if not metric_frame.empty:
            bar = go.Figure(go.Bar(x=metric_frame.Ticker, y=metric_frame[chart_metric], text=metric_frame[chart_metric], textposition="outside"))
            bar.update_layout(title=f"Peer comparison · {chart_metric}", showlegend=False)
            if chart_metric in pct_cols:
                bar.update_yaxes(tickformat=".0%")
            st.plotly_chart(chart_layout(bar, 360, legend=False), width="stretch")
        export_csv(comparison, "stockvision_company_comparison.csv", "Export comparison CSV")
        st.caption("Best/worst values are descriptive peer comparisons, not investment recommendations. Ratios can differ by sector and provider definitions; unavailable values remain blank.")

# =============================================================================
# 6. AI FORECASTING
# =============================================================================
elif page == "AI Forecasting":
    page_header(
        "QUANT RESEARCH / MACHINE LEARNING",
        "AI forecasting",
        "Intraday model outlook, 1/3/6-month targets and 1/3/5-year bear/base/bull CAGR scenarios.",
    )
    a, b, c = st.columns([1, 1, 1])
    with a:
        symbol = symbol_input("forecast_symbol", DEFAULT_SYMBOL)
    with b:
        model_name = st.selectbox("Estimator", ["Random Forest", "Extra Trees", "Gradient Boosting", "Ridge Regression"], key="forecast_model_name")
    with c:
        entry_default_frame = get_history(symbol, "1d", "5m") if symbol else pd.DataFrame()
        if entry_default_frame.empty and symbol:
            entry_default_frame = get_history(symbol, "5d")
        latest_reference = float(entry_default_frame.Close.iloc[-1]) if not entry_default_frame.empty else 1.0
        entry_price = st.number_input(
            "Planned entry price (₹)", min_value=0.01, value=max(0.01, round(latest_reference, 2)),
            step=0.05, format="%.2f", key=f"forecast_entry_price_v3_{symbol}",
            help="Reference price for calculating potential returns; it does not change model forecasts.",
        )

    st.caption("Intraday modelling uses 5-minute candles. Mid-term periods use trading-day horizons. Long-term bear/base/bull CAGR values are editable scenario assumptions, not model-generated certainties.")
    daily_frame = fetch_or_warn(symbol, "10y") if symbol else None
    intraday_frame = get_history(symbol, "1mo", "5m") if symbol else pd.DataFrame()
    intraday_horizon = 12  # 12 x 5-minute bars = approximately one trading hour.
    horizons = {"1 Month": 21, "3 Months": 63, "6 Months": 126}
    forecast_key = f"{symbol}|{model_name}|v3"

    if daily_frame is not None and st.button("Run complete AI forecast", type="primary", key="run_complete_forecast"):
        try:
            results: dict[str, Any] = {}
            with st.spinner("Training intraday and mid-term forecasting models…"):
                if not intraday_frame.empty and len(intraday_frame) >= 350:
                    results["Intraday"] = run_forecast(intraday_frame, intraday_horizon, model_name)
                else:
                    results["Intraday"] = None
                for label, horizon_bars in horizons.items():
                    results[label] = run_forecast(daily_frame, horizon_bars, model_name)
            st.session_state["sv_ai_forecast_v3"] = {"key": forecast_key, "results": results, "model": model_name}
            st.toast("Forecast models completed", icon="✅")
        except Exception as exc:
            st.session_state.pop("sv_ai_forecast_v3", None)
            st.error(f"Forecast could not be completed: {exc}")

    saved_forecast = st.session_state.get("sv_ai_forecast_v3")
    if saved_forecast and saved_forecast.get("key") == forecast_key:
        results = saved_forecast["results"]
        spot = float(daily_frame.Close.iloc[-1])
        st.markdown("---")
        section("Overall forecast verdict", "Short- and mid-term verdicts are gated by chronological holdout validation.")
        verdict_cards = st.columns(4)
        intraday_result = results.get("Intraday")
        if intraday_result:
            intraday_view = forecast_verdict(intraday_result, 0.0015)
            verdict_cards[0].metric("Intraday verdict", intraday_view["verdict"])
        else:
            intraday_view = None
            verdict_cards[0].metric("Intraday verdict", "Unavailable")
        mid_views = {label: forecast_verdict(results[label], band) for label, band in [("1 Month", .01), ("3 Months", .02), ("6 Months", .03)]}
        for col, label in zip(verdict_cards[1:], ["1 Month", "3 Months", "6 Months"]):
            col.metric(label + " verdict", mid_views[label]["verdict"])
        st.caption(f"Latest daily close: {inr(spot)} · Planned entry: {inr(entry_price)} · Estimator: {model_name}")

        # Intraday block
        st.markdown("---")
        section("Short-term · intraday", "5-minute source candles · model horizon approximately the next 60 minutes.")
        if intraday_result:
            iv = intraday_view
            i_cols = st.columns(5)
            i_cols[0].metric("Intraday verdict", iv["verdict"])
            i_cols[1].metric("Model target", inr(intraday_result["estimate"]), pct(intraday_result["estimate"] / entry_price - 1))
            i_cols[2].metric("Downside range", inr(intraday_result["empirical_low"]))
            i_cols[3].metric("Upside range", inr(intraday_result["empirical_high"]))
            intraday_data = add_indicators(intraday_frame)
            atr_value = float(intraday_data.ATR.iloc[-1]) if pd.notna(intraday_data.ATR.iloc[-1]) else np.nan
            if np.isfinite(atr_value) and atr_value > 0:
                if iv["raw_tilt"] == "BEARISH":
                    stop_loss = entry_price + 1.5 * atr_value
                    reward_target = min(intraday_result["estimate"], intraday_result["empirical_low"])
                else:
                    stop_loss = max(0.01, entry_price - 1.5 * atr_value)
                    reward_target = max(intraday_result["estimate"], intraday_result["empirical_high"])
                risk_per_share = abs(entry_price - stop_loss)
                reward_per_share = abs(reward_target - entry_price)
                rr = reward_per_share / risk_per_share if risk_per_share > 0 else np.nan
            else:
                stop_loss, rr = np.nan, np.nan
            stop_cols = st.columns(3)
            stop_cols[0].metric("ATR-based stop-loss", inr(stop_loss))
            stop_cols[1].metric("Indicative risk / reward", f"{rr:.2f} : 1" if np.isfinite(rr) else "—")
            stop_cols[2].metric("Holdout directional accuracy", pct(intraday_result["directional_accuracy"], signed=False))
            st.caption(iv["validation_note"])
        else:
            st.warning("Insufficient 5-minute history for the intraday model. Yahoo's intraday history may be limited or unavailable for this ticker.")

        # Mid-term blocks
        st.markdown("---")
        section("Mid-term price targets", "Independent model forecasts for 1, 3 and 6 months (21, 63 and 126 trading days).")
        mid_cols = st.columns(3, gap="large")
        mid_rows = []
        for col, label in zip(mid_cols, ["1 Month", "3 Months", "6 Months"]):
            result = results[label]
            view = mid_views[label]
            with col:
                panel(label.upper(), f"{horizons[label]} trading-day horizon")
                col.metric("Verdict", view["verdict"])
                col.metric("Target price", inr(result["estimate"]), pct(result["estimate"] / entry_price - 1))
                col.metric("Lower empirical range", inr(result["empirical_low"]))
                col.metric("Upper empirical range", inr(result["empirical_high"]))
                st.caption(view["validation_note"])
            mid_rows.append({
                "Horizon": label, "Verdict": view["verdict"], "Target price": result["estimate"],
                "Target return vs entry": result["estimate"] / entry_price - 1,
                "Lower range": result["empirical_low"], "Upper range": result["empirical_high"],
            })
        mid_table = pd.DataFrame(mid_rows)
        st.dataframe(mid_table, width="stretch", hide_index=True, column_config={
            "Target price": st.column_config.NumberColumn(format="₹%.2f"),
            "Target return vs entry": st.column_config.NumberColumn(format="%.2%"),
            "Lower range": st.column_config.NumberColumn(format="₹%.2f"),
            "Upper range": st.column_config.NumberColumn(format="₹%.2f"),
        })

        # Long-term scenario analysis: CAGR scenarios derive from trailing five-year price CAGR.
        st.markdown("---")
        section("Long-term · 1, 3 and 5 years", "Bear/base/bull CAGR assumptions are user-adjustable. Implied target prices are scenario maths, not guaranteed forecasts.")
        history_5y = get_history(symbol, "5y")
        if len(history_5y) > 252:
            observed_cagr = (float(history_5y.Close.iloc[-1]) / float(history_5y.Close.iloc[0])) ** (252 / max(1, len(history_5y) - 1)) - 1
            if not np.isfinite(observed_cagr):
                observed_cagr = 0.08
        else:
            observed_cagr = 0.08
        base_default = float(np.clip(observed_cagr, -0.30, 0.40))
        bear_default = float(np.clip(base_default - 0.05, -0.50, 0.60))
        bull_default = float(np.clip(base_default + 0.05, -0.50, 0.80))
        scenario_inputs: dict[int, dict[str, float]] = {}
        scenario_table_rows = []
        for years in [1, 3, 5]:
            with st.container(border=True):
                st.markdown(f"**{years}-year CAGR assumptions**")
                bears, bases, bulls = st.columns(3)
                bear_cagr = bears.number_input("Bear CAGR · %", min_value=-50.0, max_value=80.0, value=round(bear_default * 100, 2), step=0.5, key=f"forecast_bear_{symbol}_{years}")
                base_cagr = bases.number_input("Base CAGR · %", min_value=-50.0, max_value=80.0, value=round(base_default * 100, 2), step=0.5, key=f"forecast_base_{symbol}_{years}")
                bull_cagr = bulls.number_input("Bull CAGR · %", min_value=-50.0, max_value=80.0, value=round(bull_default * 100, 2), step=0.5, key=f"forecast_bull_{symbol}_{years}")
                scenario_inputs[years] = {"Bear": bear_cagr / 100, "Base": base_cagr / 100, "Bull": bull_cagr / 100}
            for case, cagr_value in scenario_inputs[years].items():
                target = spot * (1 + cagr_value) ** years if (1 + cagr_value) > 0 else np.nan
                scenario_table_rows.append({
                    "Horizon": f"{years}Y", "Case": case,
                    "CAGR": cagr_value, "Projected price": target,
                    "Total return vs latest close": target / spot - 1 if spot > 0 and np.isfinite(target) else np.nan,
                })
        scenario_table = pd.DataFrame(scenario_table_rows)
        st.dataframe(scenario_table, width="stretch", hide_index=True, column_config={
            "CAGR": st.column_config.NumberColumn(format="%.2%"),
            "Projected price": st.column_config.NumberColumn(format="₹%.2f"),
            "Total return vs latest close": st.column_config.NumberColumn(format="%.2%"),
        })
        # Compact long-term view for all horizons.
        scenario_verdicts = []
        for years in [1, 3, 5]:
            cases = scenario_inputs[years]
            base = cases["Base"]
            verdict = "POSITIVE BASE CASE" if base > .08 else "NEUTRAL BASE CASE" if base >= 0 else "NEGATIVE BASE CASE"
            if cases["Bear"] < 0 < cases["Bull"]:
                verdict += " · wide scenario split"
            scenario_verdicts.append(f"{years}Y: {verdict}")
        st.caption("Long-term scenario verdicts · " + " | ".join(scenario_verdicts))

        st.warning(
            "Model estimates and target ranges are research outputs, not calibrated probabilities or assurances. "
            "Short/mid-term verdicts require holdout MAE to beat a zero-return baseline and directional accuracy above 50%. "
            "Long-term CAGR cases are editable assumptions seeded from trailing price CAGR, not an independent analyst forecast. "
            "The intraday stop uses 1.5 × 5-minute ATR and is illustrative, not an order instruction."
        )

        with st.expander("Model validation and diagnostic charts"):
            validation_items = []
            if intraday_result:
                validation_items.append(("Intraday", intraday_result, "12 x 5-minute bars"))
            validation_items.extend([(label, results[label], f"{horizon} trading days") for label, horizon in horizons.items()])
            for label, result, horizon_label in validation_items:
                st.markdown(f"**{label} · {horizon_label}**")
                metrics = st.columns(4)
                metrics[0].metric("Holdout MAE", pct(result["mae"], signed=False))
                metrics[1].metric("Baseline MAE", pct(result["baseline_mae"], signed=False))
                metrics[2].metric("Directional accuracy", pct(result["directional_accuracy"], signed=False))
                metrics[3].metric("Holdout observations", f"{result['test_count']:,}")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=result["test_index"], y=result["actual"], name="Actual forward return"))
                fig.add_trace(go.Scatter(x=result["test_index"], y=result["predicted"], name="Predicted forward return"))
                fig.update_layout(title=f"Chronological holdout · {label}", yaxis_tickformat=".0%")
                st.plotly_chart(chart_layout(fig, 320), width="stretch")
        st.caption("For intraday forecasts, 12 bars of 5 minutes are approximately one hour. Mid-term horizons use 21/63/126 trading days. The 1/3/5-year scenarios use CAGR compounding from the latest daily close.")
    elif saved_forecast and saved_forecast.get("key") != forecast_key:
        st.info("The selected company or estimator changed. Run the complete forecast again to refresh the results.")

# =============================================================================
# 8. VALUATION CENTRE
# =============================================================================
elif page == "Valuation Centre":
    page_header(
        "INVESTMENT RESEARCH / SCENARIO ANALYSIS",
        "Valuation centre",
        "Transparent earnings-multiple scenarios and a simplified discounted cash-flow model.",
    )
    symbol = symbol_input("valuation_symbol", DEFAULT_SYMBOL)
    info = get_company_info(symbol) if symbol else {}
    spot_frame = get_history(symbol, "5d") if symbol else pd.DataFrame()
    spot = float(spot_frame.Close.iloc[-1]) if not spot_frame.empty else np.nan
    eps = info.get("trailingEps")

    cards = st.columns(3)
    cards[0].metric("Trailing EPS", inr(eps))
    cards[1].metric("Latest close", inr(spot))
    cards[2].metric("Trailing P/E", nfmt(info.get("trailingPE")))

    st.markdown("---")
    section("Earnings multiple scenarios", "Edit earnings growth and exit P/E assumptions; results are illustrative, not target prices.")
    if eps is None or not np.isfinite(eps) or eps <= 0:
        st.info("A positive provider-reported trailing EPS is required for this simplified P/E scenario model.")
    else:
        years = st.slider("Projection period · years", 1, 10, 5)
        a, b, c = st.columns(3)
        bear_growth = a.number_input("Bear EPS CAGR · %", -40.0, 60.0, -5.0)
        base_growth = b.number_input("Base EPS CAGR · %", -40.0, 80.0, 10.0)
        bull_growth = c.number_input("Bull EPS CAGR · %", -40.0, 100.0, 18.0)
        a, b, c = st.columns(3)
        bear_pe = a.number_input("Bear exit P/E", 1.0, 100.0, 12.0)
        base_pe = b.number_input("Base exit P/E", 1.0, 100.0, 20.0)
        bull_pe = c.number_input("Bull exit P/E", 1.0, 150.0, 28.0)

        rows = []
        for name, growth, multiple in [
            ("Bear", bear_growth, bear_pe),
            ("Base", base_growth, base_pe),
            ("Bull", bull_growth, bull_pe),
        ]:
            projected_eps = float(eps) * (1 + growth / 100) ** years
            illustrative_value = projected_eps * multiple
            cagr = (illustrative_value / spot) ** (1 / years) - 1 if spot > 0 and illustrative_value > 0 else np.nan
            margin_of_safety = 1 - spot / illustrative_value if illustrative_value > 0 else np.nan
            rows.append({
                "Scenario": name,
                "EPS CAGR": growth / 100,
                "Projected EPS": projected_eps,
                "Exit P/E": multiple,
                "Illustrative value": illustrative_value,
                "CAGR from spot": cagr,
                "Margin of safety": margin_of_safety,
            })
        scenario_frame = pd.DataFrame(rows)
        st.dataframe(
            scenario_frame,
            width="stretch",
            hide_index=True,
            column_config={
                "EPS CAGR": st.column_config.NumberColumn(format="%.1%"),
                "Projected EPS": st.column_config.NumberColumn(format="₹%.2f"),
                "Exit P/E": st.column_config.NumberColumn(format="%.1f"),
                "Illustrative value": st.column_config.NumberColumn(format="₹%.2f"),
                "CAGR from spot": st.column_config.NumberColumn(format="%.1%"),
                "Margin of safety": st.column_config.NumberColumn(format="%.1%"),
            },
        )

    st.markdown("---")
    section("Discounted cash-flow calculator", "Use consistent currency units for cash flow, debt and share count.")
    with st.form("sv_dcf_form"):
        left, right = st.columns(2)
        with left:
            fcf = st.number_input("Current free cash flow", min_value=0.0, value=1000.0)
            growth = st.number_input("Annual FCF growth · %", value=8.0) / 100
            discount = st.number_input("Discount rate · %", min_value=0.1, value=12.0) / 100
        with right:
            terminal_growth = st.number_input("Terminal growth · %", value=4.0) / 100
            years_dcf = st.number_input("Forecast years", min_value=1, max_value=15, value=5)
            net_debt = st.number_input("Net debt", value=0.0)
            shares = st.number_input("Shares outstanding", min_value=0.000001, value=100.0)
        submitted = st.form_submit_button("Calculate DCF", type="primary")

    if submitted:
        if discount <= terminal_growth:
            st.error("Discount rate must be greater than terminal growth rate.")
        else:
            cash_flows = [fcf * (1 + growth) ** year for year in range(1, int(years_dcf) + 1)]
            pv_cash_flows = sum(value / (1 + discount) ** year for year, value in enumerate(cash_flows, start=1))
            terminal_value = cash_flows[-1] * (1 + terminal_growth) / (discount - terminal_growth)
            pv_terminal = terminal_value / (1 + discount) ** int(years_dcf)
            equity_value = pv_cash_flows + pv_terminal - net_debt
            value_per_share = equity_value / shares
            dcf_results = pd.DataFrame([
                {"Metric": "Present value of forecast cash flows", "Value": pv_cash_flows},
                {"Metric": "Present value of terminal value", "Value": pv_terminal},
                {"Metric": "Enterprise value", "Value": pv_cash_flows + pv_terminal},
                {"Metric": "Equity value", "Value": equity_value},
                {"Metric": "Illustrative value per share", "Value": value_per_share},
            ])
            st.metric("Illustrative DCF value per share", inr(value_per_share))
            st.dataframe(dcf_results, width="stretch", hide_index=True)
            st.caption("Simplified FCFF model. Excludes minority interests, leases, dilution, cash restrictions and detailed capital structure adjustments.")


# =============================================================================
# 9. RISK ANALYSIS
# =============================================================================
elif page == "Risk Analysis":
    page_header(
        "PORTFOLIO RESEARCH / HISTORICAL RISK",
        "Risk analysis",
        "Annualized historical risk measures, drawdown profile and benchmark-relative statistics.",
    )
    a, b = st.columns([1, 2])
    with a:
        symbol = symbol_input("risk_symbol", DEFAULT_SYMBOL)
    with b:
        period = st.selectbox("Lookback period", ["6mo", "1y", "2y", "5y", "10y"], index=3)
    frame = fetch_or_warn(symbol, period) if symbol else None
    if frame is not None:
        benchmark_name = st.selectbox("Benchmark", list(INDEXES.keys()), index=0)
        benchmark = get_history(INDEXES[benchmark_name], period)
        stats = compute_risk(frame, benchmark)
        if not stats:
            empty_state("Not enough valid observations to calculate risk statistics.")
        else:
            section("Risk statistics", "Based on daily close-to-close returns; annualization assumes 252 trading sessions.")
            items = list(stats.items())
            for start in range(0, len(items), 4):
                cols = st.columns(4)
                for col, (label, value) in zip(cols, items[start:start + 4]):
                    with col:
                        st.metric(label, pct(value))

            returns = frame.Close.pct_change().dropna()
            wealth = (1 + returns).cumprod()
            drawdown = wealth / wealth.cummax() - 1
            figure = go.Figure(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown.values,
                    name="Drawdown",
                    fill="tozeroy",
                    line=dict(color=C["red"], width=1.7),
                )
            )
            figure.update_layout(title="Historical drawdown profile", yaxis_tickformat=".0%")
            st.plotly_chart(chart_layout(figure, 390), width="stretch")

            histogram = go.Figure(go.Histogram(x=returns, nbinsx=55, name="Daily return"))
            histogram.update_layout(title="Daily return distribution", xaxis_tickformat=".0%")
            st.plotly_chart(chart_layout(histogram, 330), width="stretch")
            st.caption("Historical risk is backward-looking. VaR/CVaR are sample statistics, not a maximum-loss guarantee.")


# =============================================================================
# 10. TRADING PLANNER
# =============================================================================
elif page == "Trading Planner":
    page_header(
        "DECISION SUPPORT / POSITION SIZING",
        "Trading planner",
        "Translate an entry, stop distance and risk budget into a transparent illustrative position size.",
    )
    symbol = symbol_input("planner_symbol", DEFAULT_SYMBOL)
    frame = fetch_or_warn(symbol, "1y") if symbol else None
    if frame is not None:
        indicators = add_indicators(frame)
        latest = indicators.iloc[-1]
        st.metric("Latest close", inr(latest.Close))
        left, middle, right = st.columns(3)
        entry = left.number_input("Planned entry · ₹", min_value=0.01, value=float(latest.Close), step=1.0)
        capital = middle.number_input("Available capital · ₹", min_value=1000.0, value=100000.0, step=5000.0)
        risk_pct = right.number_input("Risk budget · % of capital", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        atr = latest.ATR
        if pd.isna(atr) or atr <= 0:
            st.warning("ATR is unavailable for this symbol; stop distance cannot be calculated.")
        else:
            left, middle, right = st.columns(3)
            direction = left.selectbox("Position direction", ["Long", "Short"])
            atr_multiple = middle.slider("ATR stop multiple", 0.5, 5.0, 2.0, 0.25)
            reward_multiple = right.slider("Reward multiple", 1.0, 5.0, 2.0, 0.25)
            stop = entry - float(atr) * atr_multiple if direction == "Long" else entry + float(atr) * atr_multiple
            target = entry + abs(entry - stop) * reward_multiple if direction == "Long" else entry - abs(entry - stop) * reward_multiple
            if direction == "Short" and target <= 0:
                st.warning("Target falls at or below zero under these assumptions; adjust the reward multiple or entry.")
            try:
                sizing = position_size(capital, risk_pct, entry, stop)
                metrics = st.columns(4)
                metrics[0].metric("Entry", inr(entry))
                metrics[1].metric("Stop", inr(stop))
                metrics[2].metric("Target", inr(target))
                metrics[3].metric("Quantity", f"{sizing['quantity']:,} shares")
                left, right = st.columns(2)
                left.metric("Planned notional", inr(sizing["notional"]))
                right.metric("Planned stop loss", inr(sizing["planned_loss"]))
                st.caption(f"Risk budget: {inr(sizing['risk_budget'])} · Reward/risk: 1:{reward_multiple:.2f}")
            except Exception as exc:
                st.error(f"Position sizing failed: {exc}")
        st.warning("Illustrative planning only. Excludes brokerage, statutory charges, taxes, slippage, liquidity, gap risk, margin rules and portfolio correlation. No order is placed.")


# =============================================================================
# 11. AI STOCK SCANNER
# =============================================================================
elif page == "AI Stock Scanner":
    page_header(
        "DISCOVERY / RULE-BASED UNIVERSE SCAN",
        "AI stock scanner",
        "Screen a defined NSE ticker universe using transparent technical and momentum conditions.",
    )
    raw = st.text_area(
        "Ticker universe · comma separated",
        ",".join(symbol.replace(".NS", "") for symbol in DEFAULT_UNIVERSE[:15]),
        height=95,
    )
    left, right = st.columns(2)
    maximum_rsi = left.slider("Maximum RSI", 30, 85, 68)
    require_above_sma = right.checkbox("Require close above SMA 50", value=True)
    require_positive_macd = st.checkbox("Require MACD above signal line", value=False)
    if st.button("Run universe scan", type="primary"):
        symbols = []
        for token in raw.split(","):
            if token.strip():
                try:
                    symbols.append(normalize_symbol(token))
                except ValueError:
                    continue
        symbols = list(dict.fromkeys(symbols))[:60]
        results = []
        progress = st.progress(0.0)
        status = st.empty()
        for index, symbol in enumerate(symbols):
            status.caption(f"Scanning {symbol} · {index + 1}/{len(symbols)}")
            history = get_history(symbol, "1y")
            if len(history) >= 60:
                latest = add_indicators(history).iloc[-1]
                if pd.notna(latest.RSI) and pd.notna(latest.SMA50):
                    passes = latest.RSI <= maximum_rsi
                    passes = passes and (not require_above_sma or latest.Close > latest.SMA50)
                    passes = passes and (not require_positive_macd or latest.MACD > latest.MACDSignal)
                    if passes:
                        one_month = float(latest.Close / history.Close.iloc[-22] - 1) if len(history) > 22 else np.nan
                        results.append({
                            "Ticker": symbol.replace(".NS", ""),
                            "Last close": float(latest.Close),
                            "RSI": float(latest.RSI),
                            "Above SMA 50": bool(latest.Close > latest.SMA50),
                            "MACD positive": bool(latest.MACD > latest.MACDSignal),
                            "1M momentum": one_month,
                        })
            progress.progress((index + 1) / max(1, len(symbols)))
        status.empty()
        progress.empty()
        if results:
            result = pd.DataFrame(results).sort_values("1M momentum", ascending=False)
            st.dataframe(
                result,
                width="stretch",
                hide_index=True,
                column_config={
                    "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                    "RSI": st.column_config.NumberColumn(format="%.1f"),
                    "1M momentum": st.column_config.NumberColumn(format="%.2%"),
                },
            )
            export_csv(result, "stockvision_scanner_results.csv")
        else:
            st.info("No symbols matched the selected rules, or provider data was unavailable.")
    st.caption("The scanner covers only the entered sample universe; it is not a complete NSE search and does not issue investment recommendations.")


# =============================================================================
# 12. WATCHLIST & ALERTS
# =============================================================================
elif page == "Watchlist & Alerts":
    page_header(
        "PERSONAL WORKSPACE / SAVED RESEARCH",
        "Watchlist & alerts",
        "Manage tracked equities, price/RSI thresholds and saved research notes.",
    )
    watch_tab, alert_tab, notes_tab = st.tabs(["Watchlist", "Alerts", "Research notes"])

    with watch_tab:
        section("Add a ticker")
        with st.form("sv_add_watch_form"):
            col_symbol, col_label = st.columns([1, 2])
            raw_symbol = col_symbol.text_input("NSE ticker", "RELIANCE")
            label = col_label.text_input("Company label (optional)", "")
            submitted = st.form_submit_button("Add to watchlist", type="primary")
        if submitted:
            try:
                db_add_watch(normalize_symbol(raw_symbol), label.strip())
                st.success("Ticker saved to your watchlist.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        watch = db_get_watchlist()
        if watch.empty:
            empty_state("Your watchlist is empty. Add your first ticker above.")
        else:
            rows = []
            for _, item in watch.iterrows():
                symbol = str(item.symbol)
                history = get_history(symbol, "5d")
                last = float(history.Close.iloc[-1]) if not history.empty else np.nan
                change = float(last / history.Close.iloc[-2] - 1) if len(history) > 1 and history.Close.iloc[-2] else np.nan
                rows.append({"Ticker": symbol.replace(".NS", ""), "Label": item.label, "Last close": last, "Daily move": change})
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                    "Daily move": st.column_config.NumberColumn(format="%.2%"),
                },
            )
            removal = st.selectbox("Select a ticker to remove", watch.symbol.tolist(), format_func=lambda value: value.replace(".NS", ""))
            if st.button("Remove selected ticker"):
                db_remove_watch(removal)
                st.rerun()

    with alert_tab:
        section("Create a threshold alert", "Alerts are evaluated when you open or refresh this page.")
        with st.form("sv_create_alert_form"):
            col_a, col_b, col_c = st.columns(3)
            alert_symbol = col_a.text_input("Ticker", "TCS")
            alert_type = col_b.selectbox("Measure", ["price", "rsi"])
            operator = col_c.selectbox("Condition", ["above", "below"])
            threshold = st.number_input("Threshold", value=1000.0)
            submitted = st.form_submit_button("Save alert", type="primary")
        if submitted:
            try:
                db_create_alert(normalize_symbol(alert_symbol), alert_type, operator, threshold)
                st.success("Alert saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        alerts = db_get_alerts()
        if alerts.empty:
            empty_state("No alerts have been created.")
        else:
            for _, alert in alerts.iterrows():
                symbol = str(alert.symbol)
                history = get_history(symbol, "3mo")
                price = float(history.Close.iloc[-1]) if not history.empty else np.nan
                rsi = None
                if not history.empty and len(history) >= 20:
                    latest = add_indicators(history).iloc[-1]
                    rsi = float(latest.RSI) if pd.notna(latest.RSI) else None
                triggered = evaluate_alert(alert, price, rsi)
                with st.container(border=True):
                    col_one, col_two, col_three = st.columns([3, 2, 1])
                    with col_one:
                        st.markdown(f"**{symbol}** · {alert.alert_type.upper()} {alert.operator} {nfmt(alert.threshold)}")
                        st.caption(f"Current close: {inr(price)} · Created {str(alert.created_at)[:10]}")
                    with col_two:
                        st.markdown("<span class='sv-pill'>TRIGGERED</span>" if triggered else "<span class='sv-pill'>NOT TRIGGERED</span>", unsafe_allow_html=True)
                        st.caption("Active" if bool(alert.active) else "Inactive")
                    with col_three:
                        if st.button("Delete", key=f"delete_alert_{int(alert.id)}"):
                            db_delete_alert(int(alert.id))
                            st.rerun()
                        if st.button("Toggle", key=f"toggle_alert_{int(alert.id)}"):
                            db_set_alert_active(int(alert.id), not bool(alert.active))
                            st.rerun()

    with notes_tab:
        section("Save a research note")
        with st.form("sv_research_note_form"):
            note_symbol = st.text_input("Ticker", "RELIANCE")
            note_title = st.text_input("Note title")
            note_body = st.text_area("Research note", height=130)
            submitted = st.form_submit_button("Save research note", type="primary")
        if submitted:
            if not note_title.strip() or not note_body.strip():
                st.warning("Enter both a title and note content.")
            else:
                try:
                    db_save_note(normalize_symbol(note_symbol), note_title.strip(), note_body.strip())
                    st.success("Research note saved.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        notes = db_get_notes()
        if notes.empty:
            empty_state("No research notes saved yet.")
        else:
            for _, note in notes.iterrows():
                with st.expander(f"{note.symbol.replace('.NS', '')} · {note.title} · {str(note.created_at)[:10]}"):
                    st.write(note.body)
                    if st.button("Delete note", key=f"delete_note_{int(note.id)}"):
                        with db_connection() as con:
                            con.execute("DELETE FROM research_notes WHERE id=?", (int(note.id),))
                        st.rerun()


# =============================================================================
# 13. NEWS & SENTIMENT
# =============================================================================
elif page == "News & Sentiment":
    page_header(
        "MARKET INTELLIGENCE / HEADLINES",
        "News & sentiment",
        "Company and market headlines with source attribution and transparent keyword-based sentiment.",
    )
    col_query, col_limit = st.columns([3, 1])
    query = col_query.text_input("Company, ticker or topic", st.session_state.get("sv_news_search_query", "Indian stock market"), key="news_query_input")
    limit = col_limit.slider("Maximum headlines", 5, 40, 20)

    if st.button("Retrieve headlines", type="primary"):
        st.session_state["sv_news_search_query"] = query
        safe_query = re.sub(r"[^A-Za-z0-9 +&.-]", " ", query).strip().replace(" ", "+")
        feed_url = f"https://news.google.com/rss/search?q={safe_query}+India+stocks&hl=en-IN&gl=IN&ceid=IN:en"
        positive_terms = {"growth", "profit", "surge", "rises", "upgrade", "record", "strong", "gain", "expands", "wins", "beats"}
        negative_terms = {"loss", "falls", "drop", "decline", "fraud", "probe", "weak", "downgrade", "crash", "debt", "cuts"}
        try:
            with st.spinner("Fetching publisher headlines…"):
                entries = fetch_rss_entries(feed_url, limit)
            if not entries:
                st.info("No RSS entries were returned for this query.")
            for entry in entries:
                title = str(entry.get("title", "Untitled headline"))
                words = set(re.findall(r"[a-z]+", title.lower()))
                positive_count = len(words & positive_terms)
                negative_count = len(words & negative_terms)
                sentiment = "Positive" if positive_count > negative_count else "Negative" if negative_count > positive_count else "Neutral"
                source = entry.get("source", "Publisher unavailable")
                with st.container(border=True):
                    left, right = st.columns([5, 1])
                    with left:
                        st.markdown(f"**{title}**")
                        st.caption(f"{source} · {entry.get('published', 'Publication date unavailable')}")
                        if entry.get("link"):
                            st.markdown(f"[Open original article]({entry['link']})")
                    with right:
                        st.markdown(f"**{sentiment.upper()}**")
                    st.caption(
                        f"Positive keyword matches: {positive_count} · Negative keyword matches: {negative_count}"
                    )
        except Exception as exc:
            st.error(f"News feed could not be retrieved: {exc}")

    st.caption("Sentiment is a title-keyword heuristic, not a full-article or language-model assessment. RSS availability and publication timestamps depend on publishers.")


# =============================================================================
# 14. SETTINGS
# =============================================================================
elif page == "Settings":
    page_header(
        "SYSTEM / CONFIGURATION",
        "Settings",
        "Provider configuration, storage, deployment and data-integrity information.",
    )
    st.markdown(
        f"<div class='sv-panel'><div class='sv-kpi-label'>APPLICATION MODE</div>"
        f"<div class='sv-kpi-value'>Public · Read-only research</div>"
        f"<div class='sv-kpi-note'>No broker order placement or visitor credential collection.</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("### Market data provider")
    st.write(
        "Yahoo Finance through yfinance is an unofficial access route. Quotes and fundamentals may be delayed, incomplete, rate-limited or unavailable. It is not represented as a guaranteed live NSE feed. Intraday 5-minute history may be limited. The Nifty India Defence selection currently uses the MODEFENCE ETF as an explicitly labelled proxy, not the official index value."
    )
    if st.button("Check provider connectivity", type="primary"):
        diagnostics = {}
        for name, ticker in INDEXES.items():
            frame = get_history(ticker, "5d")
            diagnostics[name] = {
                "ticker": ticker,
                "available": not frame.empty,
                "observations": int(len(frame)),
                "latest_observation": str(frame.index[-1]) if not frame.empty else None,
            }
        st.json(diagnostics)

    st.markdown("---")
    st.markdown("### Storage and persistence")
    st.write(
        f"Watchlists, alerts and notes use SQLite at `{DB_PATH}`. Streamlit Community Cloud local filesystem persistence is not guaranteed; data can be lost when the app restarts or redeploys. A public multi-user deployment should use authentication and a persistent database."
    )

    st.markdown("---")
    st.markdown("### Broker integration and credentials")
    st.write(
        "Kotak Neo order placement is not enabled. A future integration must be checked against current official API documentation and account entitlements. Never commit API keys, MPINs, TOTP seeds or other private brokerage credentials to GitHub or expose them in the browser."
    )

    st.markdown("---")
    st.markdown("### Data integrity")
    st.write(
        "Missing data remains missing. The application does not fabricate prices, financial statements, official exchange breadth, forecast accuracy or investment returns. Historical performance is not a guarantee of future results."
    )

    st.markdown("---")
    st.markdown("### Cache management")
    if st.button("Clear cached market data"):
        st.cache_data.clear()
        st.success("Cached market data cleared.")

    st.markdown("---")
    st.markdown("### Application information")
    st.write(f"**Product:** STOCKVISION AI")
    st.write(f"**Version:** {APP_VERSION}")
    st.write(f"**Data provider:** {DATA_SOURCE}")
    st.write(f"**Python database:** SQLite")
    st.write(f"**Broker orders:** Disabled")


# -------------------------------- FOOTER --------------------------------------
st.markdown("---")
st.markdown(
    f"<div style='display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;color:{C['muted']};font-size:.68rem'>"
    "<span>STOCKVISION AI · INDIAN EQUITY RESEARCH</span>"
    "<span>Public data mode · Research only · Verify source data before acting</span></div>",
    unsafe_allow_html=True,
)
st.caption(
    "This application is for informational and educational research only. "
    "It is not investment advice, a solicitation, or a broker trading system."
)
