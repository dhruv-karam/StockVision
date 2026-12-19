from __future__ import annotations

import math
import json
import os
import hashlib
import re
import warnings
import time
import threading
import base64
import io
import zipfile
import importlib.util
import sys
from PIL import Image as PILImage
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from html import escape as html_escape, unescape as html_unescape
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path
from typing import Any, Mapping
from urllib.request import Request, urlopen, build_opener, HTTPCookieProcessor
from urllib.parse import urlencode, urljoin, urlparse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
import streamlit.components.v1 as components
try:
    from streamlit_sortables import sort_items as sv_sort_items
    SV_SORTABLES_AVAILABLE = True
except ImportError:
    sv_sort_items = None
    SV_SORTABLES_AVAILABLE = False
import yfinance as yf
try:
    from curl_cffi import requests as curl_requests
except ImportError:  # requirements.txt installs curl_cffi for NSE classification requests
    curl_requests = None
from plotly.subplots import make_subplots

# Load the model module from the same directory as this app.py. Streamlit can
# retain imported modules across reruns, and a plain `import ml_model` can pick
# up an older module from sys.modules or another directory on sys.path. Reading
# and compiling the sibling source directly also avoids stale .pyc bytecode.
_MODEL_MODULE_PATH = Path(__file__).resolve().with_name("ml_model.py")
if not _MODEL_MODULE_PATH.is_file():
    raise ImportError(
        "STOCKVISION requires ml_model.py beside app.py; missing file: "
        f"{_MODEL_MODULE_PATH}"
    )
_MODEL_MODULE_SPEC = importlib.util.spec_from_file_location(
    "ml_model", str(_MODEL_MODULE_PATH)
)
if _MODEL_MODULE_SPEC is None:
    raise ImportError(f"Unable to create loader for {_MODEL_MODULE_PATH}")
ml_model = importlib.util.module_from_spec(_MODEL_MODULE_SPEC)
sys.modules["ml_model"] = ml_model
_MODEL_MODULE_SOURCE = _MODEL_MODULE_PATH.read_text(encoding="utf-8")
exec(compile(_MODEL_MODULE_SOURCE, str(_MODEL_MODULE_PATH), "exec"), ml_model.__dict__)

import kotak_neo_equity  # Primary read-only NSE/BSE quotes and historical candles
from ui_compat import get_native_dataframe_api


# ---------------------------------------------------------------------------
# Inline risk statement helpers. Kept in app.py to avoid a deploy-time local
# module import failure on Streamlit Community Cloud.
# ---------------------------------------------------------------------------
STATEMENT_LABELS = ("Income statement", "Balance sheet", "Cash flow")

DEFAULT_FRESHNESS_DAYS = 120

def _period_columns(frame: pd.DataFrame | None) -> list[pd.Timestamp]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return []
    dates = pd.to_datetime(list(frame.columns), errors="coerce")
    result = sorted({pd.Timestamp(x).normalize() for x in dates if not pd.isna(x)})
    return result

def latest_statement_period(statements: Mapping[str, pd.DataFrame] | None) -> pd.Timestamp | None:
    """Latest period shared by all three statements, where a full set exists."""
    if not isinstance(statements, Mapping):
        return None
    sets = [set(_period_columns(statements.get(label))) for label in STATEMENT_LABELS]
    if any(not item for item in sets):
        return None
    common = set.intersection(*sets)
    return max(common) if common else None


def latest_risk_statement_period(statements: Mapping[str, pd.DataFrame] | None) -> pd.Timestamp | None:
    """Return the latest income period used to measure statement freshness.

    Income is the minimum requirement for risk fundamentals. Balance sheets are
    point-in-time statements and providers often return only the newest balance
    period; they are aligned independently when building the TTM bundle. Requiring
    four balance-sheet dates (or any exact overlap) incorrectly rejects valid
    quarterly income history and suppresses EPS growth, P/E and interest coverage.
    """
    if not isinstance(statements, Mapping):
        return None
    income_periods = _period_columns(statements.get("Income statement"))
    return max(income_periods) if income_periods else None


def statement_bundle_risk_usable(statements: Mapping[str, pd.DataFrame] | None) -> bool:
    """A risk-usable bundle needs dated income data; balance/cash-flow add coverage.

    Statements are still selected as one accounting basis. A balance sheet is
    used only when its latest column matches the latest income period; an unmatched
    balance sheet is omitted rather than using stale values or discarding valid
    income data. Cash flow remains optional.
    """
    if not isinstance(statements, Mapping):
        return False
    income = statements.get("Income statement")
    return bool(
        isinstance(income, pd.DataFrame)
        and not income.empty
        and _period_columns(income)
    )


def align_balance_sheet_to_income_period(
    statements: Mapping[str, pd.DataFrame] | None,
) -> dict[str, pd.DataFrame]:
    """Keep only a balance sheet reported for the latest income period.

    This is deliberately strict about the date but not about availability: if no
    matching balance exists, preserve income/cash-flow evidence and leave the
    balance-sheet metrics unscored instead of rejecting the whole bundle.
    """
    result = dict(statements or {})
    income_periods = _period_columns(result.get("Income statement"))
    balance = result.get("Balance sheet")
    if not income_periods or not isinstance(balance, pd.DataFrame) or balance.empty:
        result["Balance sheet"] = pd.DataFrame()
        return result
    latest_income = max(income_periods)
    matched_column = next((
        column for column in balance.columns
        if not pd.isna(pd.to_datetime(column, errors="coerce"))
        and pd.Timestamp(pd.to_datetime(column)).normalize() == latest_income
    ), None)
    if matched_column is None:
        result["Balance sheet"] = pd.DataFrame()
    else:
        aligned = balance.loc[:, [matched_column]].copy()
        aligned.attrs.update(dict(balance.attrs))
        result["Balance sheet"] = aligned
    return result


def statement_bundle_complete(statements: Mapping[str, pd.DataFrame] | None) -> bool:
    """Require all three statements to contain at least one usable period."""
    if not isinstance(statements, Mapping):
        return False
    return all(
        isinstance(statements.get(label), pd.DataFrame)
        and not statements[label].empty
        and bool(_period_columns(statements[label]))
        for label in STATEMENT_LABELS
    )

def period_age_days(period_end: Any, today: date | datetime | None = None) -> float:
    stamp = pd.to_datetime(period_end, errors="coerce")
    if pd.isna(stamp):
        return float("inf")
    current = pd.Timestamp(today or datetime.now(timezone.utc)).tz_localize(None).normalize() if pd.Timestamp(today or datetime.now(timezone.utc)).tzinfo else pd.Timestamp(today or datetime.now(timezone.utc)).normalize()
    stamp = pd.Timestamp(stamp).tz_localize(None).normalize() if pd.Timestamp(stamp).tzinfo else pd.Timestamp(stamp).normalize()
    return float((current - stamp).days)

def choose_reporting_basis(
    standalone: Mapping[str, pd.DataFrame] | None,
    consolidated: Mapping[str, pd.DataFrame] | None,
    *,
    max_age_days: int = DEFAULT_FRESHNESS_DAYS,
    materially_newer_days: int = 30,
    today: date | datetime | None = None,
) -> tuple[dict[str, pd.DataFrame], str, dict[str, Any]]:
    """Select one accounting basis without requiring a cash-flow statement.

    Preference order follows STOCKVISION's configured policy:
      1. Complete, fresh standalone set;
      2. Complete, fresh consolidated set when standalone is incomplete/stale;
      3. Fresh income-led partial set, consolidated before standalone;
      4. Newest stale risk-usable set for diagnostics only.

    No standalone/consolidated mixing occurs. Missing cash-flow facts reduce metric
    coverage, but do not erase income and balance-sheet values from the same basis.
    """
    standalone_dict = dict(standalone or {})
    consolidated_dict = dict(consolidated or {})
    s_full = statement_bundle_complete(standalone_dict)
    c_full = statement_bundle_complete(consolidated_dict)
    s_usable = statement_bundle_risk_usable(standalone_dict)
    c_usable = statement_bundle_risk_usable(consolidated_dict)
    s_end = latest_risk_statement_period(standalone_dict) if s_usable else None
    c_end = latest_risk_statement_period(consolidated_dict) if c_usable else None
    s_age = period_age_days(s_end, today) if s_end is not None else float("inf")
    c_age = period_age_days(c_end, today) if c_end is not None else float("inf")
    s_fresh = s_usable and s_age <= max_age_days
    c_fresh = c_usable and c_age <= max_age_days
    s_full_fresh = s_full and s_fresh
    c_full_fresh = c_full and c_fresh

    choose_consolidated = False
    reason = ""
    if s_full_fresh:
        if c_full_fresh and c_end is not None and s_end is not None and (c_end - s_end).days >= materially_newer_days:
            choose_consolidated = True
            reason = "Complete consolidated statements are materially newer than standalone statements."
        else:
            reason = "Complete, fresh standalone statements preferred."
    elif c_full_fresh:
        choose_consolidated = True
        reason = "Standalone statement set is incomplete or stale; complete, fresh consolidated set selected."
    elif c_fresh:
        # Respect the chosen full-set fallback policy: when standalone is not a
        # complete fresh set, prefer consolidated even if its cash-flow section
        # is partial. Use available facts without silently merging bases.
        choose_consolidated = True
        reason = "Fresh consolidated income/balance data selected; missing statements remain unscored."
    elif s_fresh:
        reason = "Fresh standalone income/balance data selected as the last available same-basis source."
    elif s_usable and c_usable:
        choose_consolidated = c_end is not None and (s_end is None or c_end > s_end)
        reason = "No risk-usable basis is fresh; newest same-basis set retained for diagnostics only."
    elif c_usable:
        choose_consolidated = True
        reason = "Only consolidated income-led data is available; freshness must be reviewed."
    elif s_usable:
        reason = "Only standalone income-led data is available; freshness must be reviewed."
    else:
        return {}, "unavailable", {
            "complete": False, "risk_usable": False, "stale": True, "period_end": None,
            "standalone_period_end": None, "consolidated_period_end": None,
            "reason": "Neither accounting basis contains dated income data aligned to any available balance sheet.",
        }

    selected = consolidated_dict if choose_consolidated else standalone_dict
    selected_end = c_end if choose_consolidated else s_end
    selected_age = c_age if choose_consolidated else s_age
    basis = "consolidated" if choose_consolidated else "standalone"
    return selected, basis, {
        "complete": statement_bundle_complete(selected),
        "risk_usable": statement_bundle_risk_usable(selected),
        "stale": selected_age > max_age_days,
        "period_end": str(selected_end.date()) if selected_end is not None else None,
        "age_days": selected_age,
        "cash_flow_available": isinstance(selected.get("Cash flow"), pd.DataFrame) and not selected.get("Cash flow").empty,
        "standalone_period_end": str(s_end.date()) if s_end is not None else None,
        "consolidated_period_end": str(c_end.date()) if c_end is not None else None,
        "reason": reason,
    }

def _consecutive_quarters(periods: list[pd.Timestamp]) -> bool:
    if len(periods) < 4:
        return False
    gaps = [(periods[i] - periods[i - 1]).days for i in range(1, len(periods))]
    return all(60 <= gap <= 120 for gap in gaps)

def _sum_columns(frame: pd.DataFrame, periods: list[pd.Timestamp]) -> pd.DataFrame:
    lookup = {pd.Timestamp(c).normalize(): c for c in frame.columns if not pd.isna(pd.to_datetime(c, errors="coerce"))}
    cols = [lookup[p] for p in periods if p in lookup]
    selected = frame.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    return selected.sum(axis=1, min_count=len(periods)).to_frame(periods[-1])

def build_ttm_statement_bundle(
    quarterly: Mapping[str, pd.DataFrame] | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build TTM from four consecutive income quarters and same-period balances.

    Income statement flows are summed across four quarters. Balance-sheet values
    are taken from the latest quarter. Cash flow is summed only when the same four
    cash-flow periods are present; otherwise the cash-flow frame remains empty and
    OCF/FCF simply do not contribute to risk coverage. Eight income quarters enable
    a prior-year TTM comparison. No partial-quarter annualisation is performed.
    """
    data = dict(quarterly or {})
    if not statement_bundle_risk_usable(data):
        return {}, {"complete": False, "reason": "No dated income statement (and aligned balance sheet when available)."}

    # TTM is calculated from four consecutive income-statement quarters.
    # Balance sheets are point-in-time facts: only the latest balance sheet is
    # needed, and it must match the latest income quarter (not all four quarters).
    income_periods = sorted(_period_columns(data.get("Income statement")))
    if len(income_periods) < 4 or not _consecutive_quarters(income_periods[-4:]):
        return {}, {"complete": False, "reason": "Four consecutive income-statement quarters are not available."}

    latest_four = income_periods[-4:]
    income = _sum_columns(data["Income statement"], latest_four)
    balance_frame = data.get("Balance sheet")
    balance = pd.DataFrame()
    if isinstance(balance_frame, pd.DataFrame) and not balance_frame.empty:
        balance_lookup = {
            pd.Timestamp(c).normalize(): c
            for c in balance_frame.columns
            if not pd.isna(pd.to_datetime(c, errors="coerce"))
        }
        if latest_four[-1] in balance_lookup:
            balance = balance_frame.loc[:, [balance_lookup[latest_four[-1]]]].copy()
            balance.columns = [latest_four[-1]]
        # No matching latest-quarter balance? Keep the TTM income statement and
        # mark balance-derived ratios unavailable rather than rejecting the TTM.

    cash_flow_frame = data.get("Cash flow")
    cash_periods = set(_period_columns(cash_flow_frame))
    cash_flow_complete = all(period in cash_periods for period in latest_four)
    cash_flow = _sum_columns(cash_flow_frame, latest_four) if cash_flow_complete else pd.DataFrame()

    prior_ttm_included = False
    # Prior-year TTM comparison depends on eight consecutive income periods.
    # Do not use a cross-statement intersection here: balance sheets are
    # point-in-time and may only be available for the latest quarter.
    if len(income_periods) >= 8 and _consecutive_quarters(income_periods[-8:]):
        prior_four = income_periods[-8:-4]
        income_prior = _sum_columns(data["Income statement"], prior_four)
        income = pd.concat([income, income_prior], axis=1)
        prior_cash_complete = all(period in cash_periods for period in prior_four)
        if prior_cash_complete and cash_flow_complete:
            cash_prior = _sum_columns(cash_flow_frame, prior_four)
            cash_flow = pd.concat([cash_flow, cash_prior], axis=1)
        prior_ttm_included = True

    for label, frame in (("Income statement", income), ("Balance sheet", balance), ("Cash flow", cash_flow)):
        original = data.get(label)
        if isinstance(original, pd.DataFrame):
            frame.attrs.update(dict(original.attrs))
        frame.attrs["aggregation"] = (
            "TTM from four consecutive quarterly filings" if label != "Balance sheet"
            else "Latest reported quarter; point-in-time balances"
        )

    return {
        "Income statement": income,
        "Balance sheet": balance,
        "Cash flow": cash_flow,
    }, {
        "complete": True,
        "period_end": str(latest_four[-1].date()),
        "quarters_used": [str(value.date()) for value in latest_four],
        "prior_ttm_available": prior_ttm_included,
        "cash_flow_complete": cash_flow_complete,
        "cash_flow_periods_available": len(cash_periods),
        "balance_sheet_available": not balance.empty,
        "reason": "Income TTM built from four consecutive quarters; cash flow included only where all four quarters are available.",
    }


from stockvision_database import (
    DB_PATH,
    db_add_watch,
    db_connection,
    db_create_alert,
    db_create_watchlist,
    db_delete_watchlist,
    db_get_all_saved_watch_symbols,
    db_get_notes,
    db_get_settings,
    db_get_watchlist,
    db_get_watchlist_counts,
    db_get_watchlist_names,
    db_init,
    db_remove_watch,
    db_rename_watchlist,
    db_reorder_watchlist_items,
    db_save_note,
    db_set_settings,
    db_delete_note,
)
from stockvision_watchlist_ui import (
    _open_watchlist_picker,
    _save_watchlist_picker_change,
    _watchlist_picker_key,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# STOCKVISION AI | Standalone Indian Equity Research Terminal
# Primary market data: Kotak Neo (NSE/BSE); Yahoo Finance is a secondary fallback.
# UI and data-adapter code lives here; forecasting, feature engineering,
# validation and recommendation classification live in the adjacent ml_model.py.
# =============================================================================

# =============================================================================
# CODE MAP / MAINTENANCE GUIDE
# =============================================================================
# 00  Authentication and per-session identity gate       (above APP_VERSION)
# 01  App configuration, constants and visual assets     (APP_VERSION onward)
# 02  Reusable HTML / JavaScript UI components            (component builders)
# 03  Theme and global visual system                      (THEME)
# 04  SQLite persistence and user-scoped repositories    (DATABASE)
# 05  Market-data providers, adapters and caching        (DATA LAYER)
# 06  Reusable UI helpers                                 (UI HELPERS)
# 07  Technical indicators and quantitative calculations (QUANT LAYER)
# 08  Research, risk and display calculations             (RESEARCH HELPERS)
# 09  Company research tab renderers                      (RESEARCH RENDERERS)
# 10  Navigation, page state and page renderers            (APP SHELL / PAGES)
#
# Separation rules:
# - Provider/network access belongs in the data layer.
# - SQL and transaction lifecycle belong in database helpers.
# - Calculations belong in quant/research helpers, not inside widgets.
# - Widgets and presentation belong in render functions.
# - Shared market data may use short-lived caches. User-owned records must
#   remain owner-filtered and must not use a cross-user cache.
# =============================================================================

_ASSET_DIR = Path(__file__).resolve().parent / "assets"
_SV_APP_LOGO_PATH = _ASSET_DIR / "stockvision_app_logo.png"
_SV_APP_FAVICON_PATH = _ASSET_DIR / "stockvision_app_favicon.png"
if not _SV_APP_LOGO_PATH.is_file() or not _SV_APP_FAVICON_PATH.is_file():
    raise FileNotFoundError("STOCKVISION visual assets are missing. Commit the assets/ folder alongside app.py.")
_SV_APP_LOGO_URI = "data:image/png;base64," + base64.b64encode(_SV_APP_LOGO_PATH.read_bytes()).decode("ascii")
_SV_APP_FAVICON = PILImage.open(_SV_APP_FAVICON_PATH).convert("RGBA")

st.set_page_config(
    page_title="STOCKVISION | Equity Intelligence",
    page_icon=_SV_APP_FAVICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

def _auth_claim(user_object: Any, claim: str, default: str = "") -> str:
    """Read one claim from Streamlit's dict-like authenticated user."""
    try:
        value = user_object.get(claim, default)
    except Exception:
        value = getattr(user_object, claim, default)
    return str(value or default).strip()


def _active_user_id() -> str:
    """Resolve the authenticated Google subject in the current Streamlit session."""
    active_user = st.user
    if not bool(getattr(active_user, "is_logged_in", False)):
        raise PermissionError("Sign in with Google before accessing personal data.")
    subject = _auth_claim(active_user, "sub")
    if not subject:
        raise PermissionError("The authenticated Google account has no stable subject identifier.")
    return "google:" + subject


def _render_google_login(message: str = "") -> None:
    """Render the branded Google sign-in gate and stop before app data loads."""
    st.markdown(
        """
        <style>
        .block-container{max-width:560px!important;padding-top:9vh!important}
        .sv-login-shell{background:#111a24;border:1px solid #2d3b4d;border-radius:20px;
          padding:30px 28px;margin:5vh auto 0;box-shadow:0 20px 55px rgba(0,0,0,.25)}
        .sv-login-brand{font-size:1.9rem;font-weight:900;letter-spacing:.06em;color:#e9f2fb}
        .sv-login-sub{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:#8798ad;margin-top:5px}
        .sv-login-title{font-size:1.35rem;font-weight:800;margin-top:28px;color:#eef5fc}
        .sv-login-copy{color:#91a0b3;font-size:.9rem;line-height:1.55;margin:8px 0 24px}
        .sv-login-foot{font-size:.72rem;color:#8190a2;margin-top:18px;line-height:1.5}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='sv-login-shell'>"
        "<div class='sv-login-brand'>STOCKVISION</div>"
        "<div class='sv-login-sub'>Indian equity research · quantitative analysis</div>"
        "<div class='sv-login-title'>Your market workspace</div>"
        "<div class='sv-login-copy'>Sign in with Google to create your private STOCKVISION workspace. "
        "Your watchlists, alerts, research notes and preferences are kept separate from other accounts.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if message:
        st.error(message)
    try:
        auth_settings = st.secrets["auth"]
        required_auth_keys = {
            "redirect_uri", "cookie_secret", "client_id",
            "client_secret", "server_metadata_url",
        }
        missing_auth_keys = sorted(required_auth_keys - set(auth_settings.keys()))
    except Exception:
        missing_auth_keys = [
            "redirect_uri", "cookie_secret", "client_id",
            "client_secret", "server_metadata_url",
        ]

    if missing_auth_keys:
        st.warning("Google sign-in is not configured yet.")
        st.caption(
            "Add the [auth] settings from AUTH_SETUP.md to Streamlit secrets. "
            "No personal workspace data is loaded until sign-in is active."
        )
        st.stop()

    if not hasattr(st, "login") or not hasattr(st, "user"):
        st.error("This deployment needs the Streamlit authentication extra. Install streamlit[auth]>=1.66.0 and restart.")
        st.stop()

    if st.button("Continue with Google", type="primary", width="stretch", key="sv_google_login"):
        st.login()
    st.markdown(
        "<div class='sv-login-foot'>Secure sign-in is handled by Google OpenID Connect. "
        "STOCKVISION never asks for your Google password.</div>",
        unsafe_allow_html=True,
    )
    st.stop()


# Fail closed: the app does not expose any personal-data views to anonymous visitors.
try:
    _authenticated_user = st.user
    _is_logged_in = bool(getattr(_authenticated_user, "is_logged_in", False))
except Exception:
    _authenticated_user = None
    _is_logged_in = False

if not _is_logged_in:
    _render_google_login()

CURRENT_USER_SUB = _auth_claim(_authenticated_user, "sub")
if not CURRENT_USER_SUB:
    st.error("Google did not provide a stable account identifier. Sign out and try again.")
    st.stop()

# Use Google's immutable OIDC subject, never email, as the account ownership key.
CURRENT_USER_EMAIL = _auth_claim(_authenticated_user, "email")
CURRENT_USER_NAME = _auth_claim(_authenticated_user, "name") or CURRENT_USER_EMAIL.split("@")[0]
CURRENT_USER_PICTURE = _auth_claim(_authenticated_user, "picture")

APP_VERSION = "4.45.0"
APP_TAGLINE = "Indian equity research · Quantitative analysis · Market intelligence"
MODEL_VERSION = getattr(ml_model, "MODEL_VERSION", "unavailable")
EXPECTED_MODEL_VERSION = "1.5.1"
if MODEL_VERSION != EXPECTED_MODEL_VERSION:
    st.warning(
        f"Forecast engine module mismatch: STOCKVISION expects ml_model.py v{EXPECTED_MODEL_VERSION}, "
        f"but v{MODEL_VERSION} was loaded from {_MODEL_MODULE_PATH}. "
        "Confirm that this exact sibling file is the v1.5.1 module and commit both files together."
    )

RISK_MODEL_VERSION = getattr(ml_model, "RISK_MODEL_VERSION", "unavailable")
EXPECTED_RISK_MODEL_VERSION = "1.3.0"
if RISK_MODEL_VERSION != EXPECTED_RISK_MODEL_VERSION:
    st.warning(
        f"Risk engine module mismatch: STOCKVISION expects ml_model.py v{EXPECTED_RISK_MODEL_VERSION}, "
        f"but v{RISK_MODEL_VERSION} was loaded from {_MODEL_MODULE_PATH}. "
        "Confirm that this exact sibling file is the v1.3.0 risk module and commit both files together."
    )

SORTABLE_WATCHLIST_STYLE = """
.sortable-component {
    width: 100%;
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    font-family: inherit !important;
}
.sortable-container {
    width: 100%;
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}
.sortable-container-body {
    display: flex !important;
    flex-direction: column !important;
    gap: 0 !important;
    background: transparent !important;
    padding: 0 !important;
}
.sortable-item, .sortable-item:hover {
    position: relative !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    height: 70px !important;
    min-height: 70px !important;
    max-height: 70px !important;
    box-sizing: border-box !important;
    padding: 10px 12px 10px 43px !important;
    margin: 0 !important;
    border: 0 !important;
    border-bottom: 1px solid rgba(140,158,180,.20) !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: #e9eff7 !important;
    box-shadow: none !important;
    font-size: 14px !important;
    font-weight: 650 !important;
    line-height: 1.45 !important;
    white-space: pre-line !important;
    overflow-wrap: anywhere !important;
    cursor: grab !important;
}
.sortable-item::before {
    content: "⠿";
    position: absolute;
    left: 10px;
    top: 50%;
    transform: translateY(-50%);
    color: #8292a6;
    font-size: 24px;
    line-height: 1;
    letter-spacing: -4px;
    cursor: grab;
}
.sortable-item:active {
    cursor: grabbing !important;
    background: rgba(54,145,190,.10) !important;
}
.sortable-item:hover {
    background: rgba(120,151,184,.07) !important;
}
"""
DATA_SOURCE = "Kotak Neo (primary NSE/BSE) · Yahoo Finance (secondary fallback)"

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
html, body { margin: 0; padding: 0; background: transparent; color: #e9eff7; overflow: hidden !important; height: auto !important; min-height: 0 !important; }
.wrap { width: 100%; height: auto; min-height: 0; padding: 0 1px 3px; position: relative; overflow: visible; }
.label { display:block; color:#e9eff7; font-size:13px; margin:0 0 7px; font-weight:600; }
.line { display:flex; gap:10px; align-items:center; }
.input-wrap { flex:1; min-width:0; }
input { width:100%; height:41px; border-radius:9px; border:1px solid #4a5362; background:#24262a; color:#f3f6fa; padding:0 13px; font-size:14px; outline:none; }
input:focus { border-color:#168FE0; box-shadow:0 0 0 1px #168FE0; }
button.search {
  flex:0 0 116px;height:41px;border:1px solid #168FE0!important;border-radius:9px;
  background:#168FE0!important;background-color:#168FE0!important;
  color:#06140f!important;font-weight:800;font-size:13px;cursor:pointer;
  box-shadow:0 3px 12px rgba(22,143,224,.22);
}
button.search:hover,button.search:focus,button.search:active {
  background:#087FC5!important;background-color:#087FC5!important;
  border-color:#087FC5!important;color:#06140f!important;
  filter:none;outline:none;
}
.hint { color:#91a0b4; font-size:10px; margin-top:5px; }
.suggestions { display:none; position:relative; z-index:99999; margin-top:5px; width:100%; max-height:220px; overflow-y:auto; overscroll-behavior:contain; background:#171e29; border:1px solid #344154; border-radius:11px; box-shadow:0 12px 28px rgba(0,0,0,.55); }
.suggestions.open { display:block; }
.option { width:100%; display:flex; align-items:center; justify-content:space-between; gap:12px; padding:9px 12px; background:transparent; border:0; border-bottom:1px solid #263244; color:#e9eff7; text-align:left; cursor:pointer; font:inherit; }
.option:last-child { border-bottom:0; }
.option:hover, .option.active { background:#253346; }
.option-main { min-width:0; }
.option-name { font-size:12px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.option-sub { color:#91a0b4; font-size:10px; margin-top:2px; }
.kind { flex:0 0 auto; color:#168FE0; font-size:9px; letter-spacing:.08em; text-transform:uppercase; }
.option-watchlist { cursor:default; }
.option-pick { flex:1 1 auto;min-width:0;display:flex;align-items:center;padding:0;background:transparent;border:0;color:inherit;text-align:left;cursor:pointer;font:inherit; }
 .option-watchlist { display:flex;align-items:center;justify-content:space-between;gap:12px; }
.option-pick:hover { background:transparent; }
.option-side { flex:0 0 auto;display:flex;align-items:center;gap:10px; }
button.bookmark { flex:0 0 34px;width:34px;height:34px;border:0;border-radius:8px;background:transparent;cursor:pointer;display:grid;place-items:center;padding:0; }
button.bookmark:hover { background:rgba(22,143,224,.12); }
button.bookmark svg { display:block;width:22px;height:22px;overflow:visible; }
button.bookmark.saved svg { filter:drop-shadow(0 0 4px rgba(22,143,224,.22)); }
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
  // Keep a selected result collapsed through Streamlit component rerenders.
  // Suggestions reopen only after the user changes the input text.
  let dismissedQuery = '';

  function sendValue(value) {
    window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:setComponentValue', value:value, dataType:'json'}, '*');
  }
  function sendQuery() {
    const q = input.value.trim();
    // Do not let a delayed keystroke event reopen suggestions after a result
    // has been selected. Typing a genuinely new query clears dismissedQuery.
    if ((dismissedQuery && q === dismissedQuery) || q === lastQuerySent) return;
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
  const wrap = document.querySelector('.wrap');
  function updateHeight() {
    // Measure only the component's own content. documentElement.scrollHeight can
    // inherit Streamlit's tall iframe viewport and create a huge empty panel.
    const contentHeight = wrap ? Math.ceil(wrap.getBoundingClientRect().height + 8) : 112;
    const h = Math.max(104, Math.min(340, contentHeight));
    window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:setFrameHeight', height:h}, '*');
  }
  function render() {
    const currentText = input.value.trim();
    box.innerHTML = '';
    selectedIndex = -1;
    // A selection leaves the chosen company in the search field, but must not
    // cause its matching suggestions to reopen on the next Streamlit rerun.
    if (!currentText || (dismissedQuery && currentText === dismissedQuery)) {
      box.classList.remove('open');
      requestAnimationFrame(updateHeight);
      return;
    }
    const matches = filtered();
    if (!matches.length) {
      const empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = 'Keep typing to search companies, tickers, indices and topics.';
      box.appendChild(empty);
    } else {
      matches.forEach((item, idx) => {
        const itemType = String(item.type || '').toLowerCase();
        const itemKind = String(item.kind || '').toLowerCase();
        const hasBookmark =
          item.watchlist_bookmarkable === true ||
          itemType === 'company' || itemType === 'index' ||
          itemKind === 'company' || itemKind === 'index';
        const row = hasBookmark ? document.createElement('div') : document.createElement('button');
        if (row.tagName === 'BUTTON') row.type = 'button';
        row.className = hasBookmark ? 'option option-watchlist' : 'option';
        row.setAttribute('role','option');
        if (hasBookmark) row.tabIndex = 0;

        const main = document.createElement('div'); main.className = 'option-main';
        const name = document.createElement('div'); name.className = 'option-name'; name.textContent = item.label;
        const sub = document.createElement('div'); sub.className = 'option-sub'; sub.textContent = item.subtitle || item.value || '';
        main.appendChild(name); main.appendChild(sub);
        const kind = document.createElement('span'); kind.className = 'kind'; kind.textContent = item.kind || 'Result';

        if (hasBookmark) {
          const pick = document.createElement('button');
          pick.type = 'button'; pick.className = 'option-pick';
          pick.appendChild(main);

          const side = document.createElement('div'); side.className = 'option-side';
          side.appendChild(kind);
          const bookmark = document.createElement('button');
          bookmark.type = 'button';
          bookmark.className = 'bookmark' + (item.watchlist_saved ? ' saved' : '');
          bookmark.setAttribute('aria-label', item.watchlist_saved ? 'Remove from watchlist' : 'Add to watchlist');
          bookmark.setAttribute('title', item.watchlist_saved ? 'Remove from watchlist' : 'Add to watchlist');
          const bookmarkSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
          bookmarkSvg.setAttribute('viewBox', '0 0 24 24');
          bookmarkSvg.setAttribute('aria-hidden', 'true');
          const bookmarkPath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
          bookmarkPath.setAttribute('d', 'M6.5 3.5h11A1.5 1.5 0 0 1 19 5v16l-7-4.4L5 21V5a1.5 1.5 0 0 1 1.5-1.5z');
          bookmarkPath.setAttribute('fill', item.watchlist_saved ? '#168FE0' : 'none');
          bookmarkPath.setAttribute('stroke', item.watchlist_saved ? '#168FE0' : '#a8b5c5');
          bookmarkPath.setAttribute('stroke-width', '1.8');
          bookmarkPath.setAttribute('stroke-linecap', 'round');
          bookmarkPath.setAttribute('stroke-linejoin', 'round');
          bookmarkSvg.appendChild(bookmarkPath);
          bookmark.appendChild(bookmarkSvg);
          bookmark.addEventListener('mousedown', function (e) { e.preventDefault(); e.stopPropagation(); });
          bookmark.addEventListener('click', function (e) {
            e.preventDefault(); e.stopPropagation();
            sendValue({
              action:'bookmark',
              item:item,
              query:input.value.trim(),
              event_id:String(Date.now())+'-'+Math.random().toString(16).slice(2)
            });
          });
          side.appendChild(bookmark);
          row.appendChild(pick);
          row.appendChild(side);
          row.addEventListener('mousedown', function (e) {
            if (e.target.closest('button.bookmark')) return;
            e.preventDefault();
            choose(item);
          });
          row.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(item); }
          });
        } else {
          row.appendChild(main);
          row.appendChild(kind);
          row.addEventListener('mousedown', function (e) { e.preventDefault(); choose(item); });
        }
        box.appendChild(row);
      });
    }
    box.classList.add('open');
    requestAnimationFrame(updateHeight);
  }
  function choose(item) {
    clearTimeout(queryTimer);
    input.value = item.label || item.value || '';
    dismissedQuery = input.value.trim();
    // Mark the selected label as already sent so no stale debounce can
    // overwrite the selected state after Streamlit navigates to the result.
    lastQuerySent = dismissedQuery;
    focused = false;
    box.classList.remove('open');
    box.innerHTML = '';
    updateHeight();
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
    const typedText = input.value.trim();
    // Typing a new query explicitly re-enables autocomplete.
    if (dismissedQuery && typedText !== dismissedQuery) dismissedQuery = '';
    render();
    clearTimeout(queryTimer);
    queryTimer = setTimeout(sendQuery, 300);
  });
  input.addEventListener('focus', function () { focused = true; render(); });
  input.addEventListener('blur', function () { focused = false; setTimeout(() => { box.classList.remove('open'); updateHeight(); }, 160); });
  document.addEventListener('mousedown', function(e) { if (!e.target.closest('.wrap')) { box.classList.remove('open'); updateHeight(); } });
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
    const requestedDismissedQuery = args.dismissed_query || '';
    currentArgsQuery = requestedQuery;
    if (!focused && input.value !== requestedQuery && input.value === '') input.value = requestedQuery;
    if (requestedDismissedQuery && requestedQuery.trim() === String(requestedDismissedQuery).trim()) {
      dismissedQuery = String(requestedDismissedQuery).trim();
    } else if (dismissedQuery && requestedQuery.trim() !== dismissedQuery) {
      dismissedQuery = '';
    }
    render();
  });
  if (window.ResizeObserver && wrap) {
    const resizeObserver = new ResizeObserver(() => requestAnimationFrame(updateHeight));
    resizeObserver.observe(wrap);
  }
  window.addEventListener('resize', updateHeight);
  window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:componentReady', apiVersion:1}, '*');
  requestAnimationFrame(updateHeight);
})();
</script>
</body>
</html>"""

_LIVE_SEARCH_DIR = Path(os.getenv(
    "STOCKVISION_SEARCH_COMPONENT_DIR_V3",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_live_search_component_v3"),
))
_LIVE_SEARCH_DIR.mkdir(parents=True, exist_ok=True)
(_LIVE_SEARCH_DIR / "index.html").write_text(_LIVE_SEARCH_HTML, encoding="utf-8")
sv_live_search_component = components.declare_component(
    "stockvision_live_search_v3",
    path=str(_LIVE_SEARCH_DIR),
)


# Drag-and-drop pinned-index manager. The iframe returns an ordered list only
# after a user drop, and a separate remove action for the remove control.
_INDEX_ORDER_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}html,body{margin:0;padding:0;background:transparent;color:#e9eff7;overflow:hidden}
.wrap{width:100%;padding:2px 1px 4px}.hint{font-size:11px;color:#91a0b4;margin:0 0 10px;line-height:1.45}
.list{display:flex;flex-direction:column;gap:7px}.item{display:flex;align-items:center;gap:11px;min-height:44px;padding:7px 10px;border:1px solid #2c394b;border-radius:10px;background:#141c28;transition:border-color .12s,background .12s}
.item.dragging{opacity:.48;border-style:dashed}.item.drop-target{border-color:#3ac8a5;background:#1a2a36}
.handle{width:22px;flex:0 0 22px;display:flex;align-items:center;justify-content:center;color:#91a0b4;font-size:19px;line-height:1;cursor:grab;touch-action:none;user-select:none}
.handle:active{cursor:grabbing}.name{min-width:0;flex:1;font-size:13px;font-weight:750;letter-spacing:.015em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.remove{border:1px solid #39475a;background:#111a26;color:#aeb9c8;width:29px;height:29px;border-radius:8px;font-size:17px;line-height:1;cursor:pointer;display:grid;place-items:center}
.remove:hover{border-color:#35A9E8;color:#35A9E8}.empty{border:1px dashed #39475a;border-radius:10px;padding:16px;color:#91a0b4;text-align:center;font-size:12px}
</style></head><body><div class="wrap"><div class="hint">Drag a row by its grip to change the dashboard order. The homepage and ticker follow this order.</div><div class="list" id="list"></div></div>
<script>
(function(){
 const list=document.getElementById('list');let items=[];let dragFrom=-1;let argsItems=[];
 function send(value){window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',value:value,dataType:'json'},'*')}
 function setHeight(){const h=Math.max(58,Math.min(520,document.querySelector('.wrap').getBoundingClientRect().height+6));window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:h},'*')}
 function eventId(){return String(Date.now())+'-'+Math.random().toString(16).slice(2)}
 function commitOrder(from,targetIndex,after){if(from<0||targetIndex<0||from>=items.length||targetIndex>=items.length)return;const next=items.slice();const moved=next.splice(from,1)[0];let insertAt=targetIndex+(after?1:0);if(from<insertAt)insertAt--;insertAt=Math.max(0,Math.min(insertAt,next.length));next.splice(insertAt,0,moved);if(JSON.stringify(next)===JSON.stringify(items))return;items=next;render();send({action:'reorder',items:items.slice(),event_id:eventId()})}
 function render(){list.innerHTML='';if(!items.length){const e=document.createElement('div');e.className='empty';e.textContent='No indices are pinned.';list.appendChild(e);requestAnimationFrame(setHeight);return}
  items.forEach((name,index)=>{const row=document.createElement('div');row.className='item';row.dataset.index=String(index);row.draggable=true;
   const handle=document.createElement('span');handle.className='handle';handle.textContent='⠿';handle.title='Drag to reorder';handle.setAttribute('aria-label','Drag to reorder');
   const title=document.createElement('span');title.className='name';title.textContent=name;
   const remove=document.createElement('button');remove.className='remove';remove.type='button';remove.textContent='×';remove.title='Unpin index';remove.setAttribute('aria-label','Unpin '+name);
   remove.addEventListener('click',()=>send({action:'remove',name:name,event_id:eventId()}));
   row.append(handle,title,remove);
   row.addEventListener('dragstart',e=>{dragFrom=index;row.classList.add('dragging');e.dataTransfer.effectAllowed='move';try{e.dataTransfer.setData('text/plain',String(index))}catch(_){}});
   row.addEventListener('dragend',()=>{dragFrom=-1;document.querySelectorAll('.item').forEach(x=>x.classList.remove('dragging','drop-target'))});
   row.addEventListener('dragover',e=>{e.preventDefault();row.classList.add('drop-target')});
   row.addEventListener('dragleave',()=>row.classList.remove('drop-target'));
   row.addEventListener('drop',e=>{e.preventDefault();row.classList.remove('drop-target');let from=dragFrom;if(from<0){try{from=Number(e.dataTransfer.getData('text/plain'))}catch(_){}}const rect=row.getBoundingClientRect();const after=e.clientY>rect.top+rect.height/2;commitOrder(from,index,after)});
   handle.addEventListener('pointerdown',e=>{if(e.pointerType==='mouse')return;dragFrom=index;handle.setPointerCapture(e.pointerId);row.classList.add('dragging')});
   handle.addEventListener('pointermove',e=>{if(dragFrom<0||e.pointerType==='mouse')return;const target=document.elementFromPoint(e.clientX,e.clientY);const targetRow=target&&target.closest('.item');document.querySelectorAll('.item').forEach(x=>x.classList.toggle('drop-target',x===targetRow))});
   handle.addEventListener('pointerup',e=>{if(dragFrom<0||e.pointerType==='mouse')return;const target=document.elementFromPoint(e.clientX,e.clientY);const targetRow=target&&target.closest('.item');const to=targetRow?Number(targetRow.dataset.index):-1;const rect=targetRow?targetRow.getBoundingClientRect():null;const after=!!(rect&&e.clientY>rect.top+rect.height/2);const from=dragFrom;dragFrom=-1;document.querySelectorAll('.item').forEach(x=>x.classList.remove('dragging','drop-target'));if(to>=0)commitOrder(from,to,after)});
   handle.addEventListener('pointercancel',()=>{dragFrom=-1;document.querySelectorAll('.item').forEach(x=>x.classList.remove('dragging','drop-target'))});
   list.appendChild(row);
  });requestAnimationFrame(setHeight)
 }
 window.addEventListener('message',e=>{const d=e.data||{};if(d.type!=='streamlit:render')return;const a=d.args||{};const next=Array.isArray(a.items)?a.items.map(String):[];if(JSON.stringify(next)!==JSON.stringify(argsItems)){argsItems=next.slice();items=next.slice();render()}});
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');render();
})();
</script></body></html>'''
_INDEX_ORDER_DIR = Path(os.getenv("STOCKVISION_INDEX_ORDER_COMPONENT_DIR", str(Path(__import__("tempfile").gettempdir()) / "stockvision_index_order_component")))
_INDEX_ORDER_DIR.mkdir(parents=True, exist_ok=True)
(_INDEX_ORDER_DIR / "index.html").write_text(_INDEX_ORDER_HTML, encoding="utf-8")
sv_index_order_component = components.declare_component("stockvision_index_order", path=str(_INDEX_ORDER_DIR))

# Entire pinned benchmark card is one clickable HTML button (not an overlay).
_HOME_INDEX_CARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:118px;min-height:0;overflow:hidden;background:transparent}
.index-card{
 appearance:none;-webkit-appearance:none;display:flex;flex-direction:column;
 align-items:flex-start;justify-content:flex-start;text-align:left;
 position:relative;width:100%;height:118px;min-height:118px;max-height:118px;
 margin:0;padding:15px 17px;overflow:hidden;cursor:pointer;
 border:1px solid #2b394a;border-radius:13px;
 background:#151e29;color:#e9eff7;font-family:Manrope,Arial,sans-serif;
 transition:border-color .12s ease,background .12s ease,transform .12s ease;
}
.index-card:hover{border-color:#168FE0;background:#172432}
.index-card:active{transform:translateY(1px)}
.index-card:focus-visible{outline:2px solid #168FE0;outline-offset:2px}
.label{
 color:#9eafc2;font-size:10px;font-weight:850;letter-spacing:.09em;
 text-transform:uppercase;line-height:1.25;min-height:14px;max-width:100%;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.value{
 display:block;width:100%;box-sizing:border-box;margin-top:9px;
 font:750 20px/1.2 'DM Mono',monospace;letter-spacing:-.035em;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-variant-numeric:tabular-nums;
}
.value.positive{color:#32B58D}
.value.negative{color:#EF777D}
.value.neutral{color:#aebdce}
.delta{
 display:inline-flex;align-items:center;gap:4px;max-width:100%;box-sizing:border-box;
 border-radius:20px;padding:3px 8px;margin-top:auto;
 font:600 10px/1.25 'DM Mono',monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.delta.positive{color:#7BE0BB;background:rgba(50,181,141,.13)}
.delta.negative{color:#F28B98;background:rgba(239,119,125,.13)}
.delta.neutral{color:#aebdce;background:rgba(145,160,180,.10)}
@media(max-width:760px){
 html,body{height:104px}
 .index-card{height:104px;min-height:104px;max-height:104px;padding:11px}
 .label{font-size:9px}
 .value{font-size:clamp(16px,4vw,19px);margin-top:7px}
 .delta{font-size:9px}
}
</style>
</head>
<body>
<button type="button" class="index-card" id="indexCard" aria-label="Open index research">
 <span class="label" id="label"></span>
 <span class="value neutral" id="value"></span>
 <span class="delta neutral" id="delta"></span>
</button>
<script>
(function(){
 const card=document.getElementById('indexCard');
 const label=document.getElementById('label');
 const value=document.getElementById('value');
 const delta=document.getElementById('delta');
 let indexName='',sequence=0;
 function send(){
   if(!indexName)return;
   const eventId=String(Date.now())+'-'+(++sequence);
   window.parent.postMessage({
     isStreamlitMessage:true,
     type:'streamlit:setComponentValue',
     value:{action:'open_index',index_name:indexName,event_id:eventId},
     dataType:'json'
   },'*');
 }
 card.addEventListener('click',send);
 function setHeight(){
   const h=window.matchMedia('(max-width:760px)').matches?104:118;
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:h},'*');
 }
 window.addEventListener('message',event=>{
   const data=event.data||{};
   if(data.type!=='streamlit:render')return;
   const args=data.args||{};
   indexName=String(args.index_name||'');
   label.textContent=indexName;
   value.textContent=String(args.value_text||'—');
   const tone=['positive','negative','neutral'].includes(args.tone)?args.tone:'neutral';
   value.className='value '+tone;
   delta.textContent=[args.arrow,args.delta_text].filter(Boolean).join(' ');
   delta.className='delta '+tone;
   card.setAttribute('aria-label','Open '+indexName+' index research');
   setHeight();
 });
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
 setHeight();
})();
</script>
</body>
</html>"""
_HOME_INDEX_CARD_DIR = Path(os.getenv(
    "STOCKVISION_HOME_INDEX_CARD_COMPONENT_DIR_V2",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_home_index_card_component_v2"),
))
_HOME_INDEX_CARD_DIR.mkdir(parents=True, exist_ok=True)
(_HOME_INDEX_CARD_DIR / "index.html").write_text(_HOME_INDEX_CARD_HTML, encoding="utf-8")
sv_home_index_card_component = components.declare_component(
    "stockvision_home_index_card_v2",
    path=str(_HOME_INDEX_CARD_DIR),
)

# Full-width, keyboard-accessible Watchlist quote rows. Any point on a row is clickable.
_WATCH_QUOTE_ROWS_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:auto;min-height:0;background:transparent;color:#e9eff7;overflow:hidden}
#rows{width:100%;display:flex;flex-direction:column}
.quote-row{
 width:100%;min-height:78px;display:grid;grid-template-columns:minmax(0,1fr) auto;
 align-items:center;gap:16px;padding:12px 2px 11px;margin:0;
 border:0;border-bottom:1px solid rgba(140,158,180,.18);border-radius:0;
 background:transparent;color:#e9eff7;text-align:left;cursor:pointer;
 font:inherit;appearance:none;-webkit-appearance:none;transition:background .12s ease;
}
.quote-row:hover{background:rgba(22,143,224,.055)}
.quote-row:focus-visible{outline:2px solid #168FE0;outline-offset:-2px}
.quote-left{min-width:0;display:flex;flex-direction:column;align-items:flex-start;gap:5px}
.instrument-line{display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
.instrument{font-size:13px;font-weight:760;line-height:1.35;color:#edf3fa;overflow-wrap:anywhere}
.badges{display:inline-flex;align-items:center;gap:4px;flex-wrap:wrap}
.badge{display:inline-flex;align-items:center;padding:2px 5px;border-radius:4px;background:rgba(230,184,95,.20);color:#e8c777;font-size:9px;font-weight:800;line-height:1.25}
.exchange{font-size:10px;color:#8492a5;letter-spacing:.015em}
.quote-right{min-width:112px;display:flex;flex-direction:column;align-items:flex-end;justify-content:center;gap:5px}
.price{font:760 14px 'DM Mono',monospace;color:#e9eff7;white-space:nowrap}
.change{font:650 11px 'DM Mono',monospace;text-align:right;white-space:nowrap}
.change.positive{color:#43c99c}
.change.negative{color:#ef777d}
.change.neutral{color:#91a0b4}
@media(max-width:480px){
 .quote-row{min-height:72px;gap:8px;padding:11px 1px}
 .instrument{font-size:12px}
 .quote-right{min-width:102px}
 .price{font-size:13px}
 .change{font-size:10px}
}
</style>
</head>
<body>
<div id="rows" role="list"></div>
<script>
(function(){
 const root=document.getElementById('rows');
 let items=[],lastArgs='',sequence=0;
 function send(symbol){
   const eventId=String(Date.now())+'-'+(++sequence);
   window.parent.postMessage({
     isStreamlitMessage:true,
     type:'streamlit:setComponentValue',
     value:{action:'open',symbol:symbol,event_id:eventId},
     dataType:'json'
   },'*');
 }
 function setHeight(){
   const height=Math.max(1,Math.ceil(root.getBoundingClientRect().height));
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:height},'*');
 }
 function createRow(item){
   const button=document.createElement('button');
   button.type='button';
   button.className='quote-row';
   button.setAttribute('role','listitem');
   button.setAttribute('aria-label','Open '+String(item.instrument||item.symbol||'stock')+' research');
   const left=document.createElement('span');left.className='quote-left';
   const titleLine=document.createElement('span');titleLine.className='instrument-line';
   const title=document.createElement('span');title.className='instrument';
   title.textContent=String(item.instrument||item.symbol||'');
   titleLine.appendChild(title);
   const badgeWrap=document.createElement('span');badgeWrap.className='badges';
   (Array.isArray(item.badges)?item.badges:[]).forEach(value=>{
     const badge=document.createElement('span');badge.className='badge';
     badge.textContent=String(value);badgeWrap.appendChild(badge);
   });
   titleLine.appendChild(badgeWrap);
   const exchange=document.createElement('span');exchange.className='exchange';
   exchange.textContent=String(item.exchange||'');
   left.append(titleLine,exchange);
   const right=document.createElement('span');right.className='quote-right';
   const price=document.createElement('span');price.className='price';
   price.textContent=String(item.price||'—');
   const change=document.createElement('span');
   const tone=['positive','negative','neutral'].includes(item.tone)?item.tone:'neutral';
   change.className='change '+tone;
   change.textContent=String(item.change||'—');
   right.append(price,change);
   button.append(left,right);
   const open=()=>send(String(item.symbol||''));
   button.addEventListener('click',open);
   button.addEventListener('keydown',event=>{
     if(event.key==='Enter'||event.key===' '){event.preventDefault();open();}
   });
   return button;
 }
 function render(){
   root.replaceChildren();
   items.forEach(item=>root.appendChild(createRow(item)));
   requestAnimationFrame(setHeight);
 }
 window.addEventListener('message',event=>{
   const data=event.data||{};
   if(data.type!=='streamlit:render')return;
   const args=data.args||{};
   const nextItems=Array.isArray(args.items)?args.items:[];
   const nextSignature=JSON.stringify(nextItems);
   if(nextSignature!==lastArgs){lastArgs=nextSignature;items=nextItems;render();}
   else requestAnimationFrame(setHeight);
 });
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
 setHeight();
})();
</script>
</body>
</html>"""
_WATCH_QUOTE_ROWS_DIR = Path(os.getenv(
    "STOCKVISION_WATCH_QUOTE_ROWS_COMPONENT_DIR",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_watch_quote_rows_component_v1"),
))
_WATCH_QUOTE_ROWS_DIR.mkdir(parents=True, exist_ok=True)
(_WATCH_QUOTE_ROWS_DIR / "index.html").write_text(_WATCH_QUOTE_ROWS_HTML, encoding="utf-8")
sv_watch_quote_rows_component = components.declare_component(
    "stockvision_watch_quote_rows_v1",
    path=str(_WATCH_QUOTE_ROWS_DIR),
)

# Transparent persistent bottom navigation (custom HTML; no Streamlit button skins).
_BOTTOM_NAV_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:transparent}
.group{display:flex;align-items:stretch;justify-content:space-around;gap:8px;width:100%;height:48px;margin:0;padding:0;background:transparent}
.item{appearance:none;-webkit-appearance:none;position:relative;display:flex;flex:1 1 0;min-width:0;height:48px;align-items:center;justify-content:center;gap:8px;margin:0;padding:0 8px 2px;border:0;border-bottom:2px solid transparent;border-radius:0;background:transparent!important;color:#aebdce;font:650 12px Manrope,Arial,sans-serif;white-space:nowrap;cursor:pointer;outline:none;transition:color .12s,border-color .12s}
.item svg{width:17px;height:17px;flex:0 0 17px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.item span{overflow:hidden;text-overflow:ellipsis}
.item:hover:not([aria-current="page"]){color:#eaf6ff;border-bottom-color:rgba(22,143,224,.45)}
.item[aria-current="page"]{color:#66c5f4!important;border-bottom:2px solid #168FE0!important;font-weight:800}
.item:focus-visible{outline:2px solid #7ac7f5;outline-offset:-3px}
@media(max-width:420px){.group{gap:2px}.item{gap:5px;padding-left:3px;padding-right:3px;font-size:11px}.item svg{width:15px;height:15px;flex-basis:15px}}
</style>
</head>
<body>
<div class="group" id="group" role="navigation" aria-label="Main navigation"></div>
<script>
(function(){
 const group=document.getElementById('group');
 let options=[],selected='',signature='',sequence=0;
 const iconPaths={
  Markets:'<path d="M3 3v18h18"/><path d="M7 14V8m-2 3h4m4 3V5m-2 6h4m4 8V9m-2 5h4"/>',
  Stocks:'<path d="M3 3v18h18"/><path d="m6 15 4-4 3 2 5-7"/><path d="M15 6h3v3"/>',
  Watchlist:'<path d="M6 3.75h12a1 1 0 0 1 1 1V21l-7-4-7 4V4.75a1 1 0 0 1 1-1Z"/>'
 };
 function send(value){
   const eventId=String(Date.now())+'-'+(++sequence);
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',value:{selected:value,event_id:eventId},dataType:'json'},'*');
 }
 function setHeight(){
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:48},'*');
 }
 function render(){
   group.replaceChildren();
   options.forEach(option=>{
     const button=document.createElement('button');
     button.type='button';button.className='item';
     button.setAttribute('aria-current',option.value===selected?'page':'false');
     button.tabIndex=option.value===selected?0:-1;
     const ns='http://www.w3.org/2000/svg';
     const svg=document.createElementNS(ns,'svg');
     svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');
     svg.innerHTML=iconPaths[option.value]||'';
     const label=document.createElement('span');label.textContent=option.label;
     button.append(svg,label);
     button.addEventListener('click',()=>{
       if(option.value===selected)return;
       selected=option.value;render();send(selected);
     });
     group.appendChild(button);
   });
   setHeight();
 }
 window.addEventListener('message',event=>{
   const data=event.data||{};
   if(data.type!=='streamlit:render')return;
   const args=data.args||{};
   const nextOptions=Array.isArray(args.options)?args.options:[];
   const nextSelected=String(args.selected||'');
   const nextSignature=JSON.stringify([nextOptions,nextSelected]);
   if(nextSignature!==signature){
     signature=nextSignature;options=nextOptions;selected=nextOptions.some(x=>x.value===nextSelected)?nextSelected:(nextOptions[0]?.value||'');render();
   }else setHeight();
 });
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
 setHeight();
})();
</script>
</body>
</html>"""
_BOTTOM_NAV_DIR = Path(os.getenv(
    "STOCKVISION_BOTTOM_NAV_COMPONENT_DIR",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_bottom_nav_component_v1"),
))
_BOTTOM_NAV_DIR.mkdir(parents=True, exist_ok=True)
(_BOTTOM_NAV_DIR / "index.html").write_text(_BOTTOM_NAV_HTML, encoding="utf-8")
sv_bottom_nav_component = components.declare_component(
    "stockvision_bottom_nav_v1",
    path=str(_BOTTOM_NAV_DIR),
)

# Blue segmented navigation component. Rendering the active button ourselves
# prevents Streamlit's theme-level primary/selected styles from recolouring it.
_BLUE_SEGMENTED_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:transparent}
.viewport{width:max-content;max-width:100%;overflow-x:auto;overflow-y:hidden;scrollbar-width:none;-webkit-overflow-scrolling:touch}
.viewport::-webkit-scrollbar{display:none}
.group{display:inline-flex;align-items:stretch;flex-flow:row nowrap;width:max-content;min-width:max-content;min-height:40px;gap:22px;border:0;border-radius:0;overflow:visible;background:transparent}
.segment{appearance:none;-webkit-appearance:none;display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto;width:max-content;min-width:max-content;height:40px;min-height:40px;margin:0;padding:0 4px;border:0;border-bottom:2px solid transparent;border-radius:0;background:transparent;color:#aebdce;font:650 12px Manrope,Arial,sans-serif;line-height:1;white-space:nowrap;cursor:pointer;outline:none;transition:color .12s,border-color .12s}
.segment:hover:not([aria-pressed="true"]){background:transparent;color:#eaf6ff;border-bottom-color:rgba(22,143,224,.45)}
.segment[aria-pressed="true"]{position:relative;z-index:1;background:transparent!important;color:#66c5f4!important;border:0!important;border-bottom:2px solid #168FE0!important;font-weight:800;box-shadow:none!important}
.segment:focus-visible{outline:2px solid #7ac7f5;outline-offset:-3px}
@media(max-width:520px){.group{gap:18px}.segment{padding:0 3px;font-size:11.5px}}
</style>
</head>
<body>
<div class="viewport" id="viewport">
  <div class="group" id="group" role="group" aria-label="Segmented navigation"></div>
</div>
<script>
(function(){
 const group=document.getElementById('group');
 const viewport=document.getElementById('viewport');
 let options=[],selected='',lastArgs='',sequence=0;
 function send(value){
   const eventId=String(Date.now())+'-'+(++sequence);
   window.parent.postMessage({
     isStreamlitMessage:true,
     type:'streamlit:setComponentValue',
     value:{selected:value,event_id:eventId},
     dataType:'json'
   },'*');
 }
 function setHeight(){
   const height=Math.max(40,Math.ceil(group.getBoundingClientRect().height));
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:height},'*');
 }
 function render(){
   group.replaceChildren();
   options.forEach((option,index)=>{
     const button=document.createElement('button');
     button.type='button';
     button.className='segment';
     button.textContent=option;
     button.setAttribute('aria-pressed',option===selected?'true':'false');
     button.tabIndex=option===selected?0:-1;
     button.addEventListener('click',()=>{
       if(option===selected)return;
       selected=option;
       render();
       send(option);
     });
     button.addEventListener('keydown',event=>{
       if(event.key!=='ArrowRight'&&event.key!=='ArrowLeft')return;
       event.preventDefault();
       const next=(index+(event.key==='ArrowRight'?1:-1)+options.length)%options.length;
       const target=options[next];
       selected=target;
       render();
       send(target);
       const active=group.children[next];
       if(active){active.focus();active.scrollIntoView({block:'nearest',inline:'nearest'});}
     });
     group.appendChild(button);
   });
   requestAnimationFrame(setHeight);
 }
 window.addEventListener('message',event=>{
   const data=event.data||{};
   if(data.type!=='streamlit:render')return;
   const args=data.args||{};
   const nextOptions=Array.isArray(args.options)?args.options.map(String):[];
   const nextSelected=String(args.selected||'');
   const signature=JSON.stringify([nextOptions,nextSelected]);
   if(signature!==lastArgs){
     lastArgs=signature;
     options=nextOptions;
     selected=options.includes(nextSelected)?nextSelected:(options[0]||'');
     render();
   }else requestAnimationFrame(setHeight);
 });
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
 setHeight();
})();
</script>
</body>
</html>"""
_BLUE_SEGMENTED_DIR = Path(os.getenv(
    "STOCKVISION_BLUE_SEGMENTED_COMPONENT_DIR_V2",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_blue_segmented_component_v2")
))
_BLUE_SEGMENTED_DIR.mkdir(parents=True, exist_ok=True)
(_BLUE_SEGMENTED_DIR / "index.html").write_text(_BLUE_SEGMENTED_HTML, encoding="utf-8")
sv_blue_segmented_component = components.declare_component(
    "stockvision_blue_segmented_v2",
    path=str(_BLUE_SEGMENTED_DIR),
)

# Watchlist navigation uses plain HTML buttons (not Streamlit radio widgets),
# with a scrollable tab rail and the Manage button in one stable component.
_WATCHLIST_TABS_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100%;background:transparent;color:#e9eff7;overflow:hidden}
.wrap{width:100%;height:48px;display:flex;align-items:stretch;gap:10px;overflow:hidden;border-bottom:1px solid rgba(140,158,180,.22)}
.viewport{flex:1 1 auto;min-width:0;max-width:100%;overflow-x:auto;overflow-y:hidden;scrollbar-width:none;-webkit-overflow-scrolling:touch}
.viewport::-webkit-scrollbar{display:none}
.tabs{display:inline-flex;align-items:stretch;flex-flow:row nowrap;width:max-content;min-width:max-content;height:48px;gap:0}
.tab{appearance:none;-webkit-appearance:none;display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto;width:max-content;min-width:max-content;height:48px;min-height:48px;max-height:48px;margin:0;padding:0 13px;border:0;border-bottom:3px solid transparent;border-radius:0;background:transparent;color:#9aa8ba;font:650 12px Manrope,Arial,sans-serif;line-height:1;white-space:nowrap;cursor:pointer;outline:none}
.tab:hover{color:#e7eef7;background:rgba(21,159,224,.045)}
.tab[aria-selected="true"]{color:#23b5f0;border-bottom-color:#159fe8;font-weight:800}
.tab:focus-visible,.manage:focus-visible{outline:2px solid #3ac8a5;outline-offset:-3px}
.manage{flex:0 0 48px;width:48px;height:40px;align-self:flex-start;margin:3px 0 0;padding:0;border:1px solid #3c4655;border-radius:12px;background:#211f1d;color:#e8eef6;font-size:17px;line-height:1;display:grid;place-items:center;cursor:pointer}
.manage:hover{background:#2a2c30;border-color:#627187}
</style>
</head>
<body>
<div class="wrap">
  <div class="viewport" id="viewport">
    <div class="tabs" id="tabs" role="tablist" aria-label="Watchlists"></div>
  </div>
  <button class="manage" id="manage" type="button" aria-label="Manage watchlists" title="Manage watchlists">☷</button>
</div>
<script>
(function(){
 const tabsRoot=document.getElementById('tabs');
 const viewport=document.getElementById('viewport');
 const manageButton=document.getElementById('manage');
 let options=[],selected='',sequence=0,lastArgs='';
 function send(action,name){
   const id=String(Date.now())+'-'+(++sequence);
   window.parent.postMessage({
     isStreamlitMessage:true,
     type:'streamlit:setComponentValue',
     value:{action:action,name:name||'',event_id:id},
     dataType:'json'
   },'*');
 }
 function setHeight(){
   window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:50},'*');
 }
 function render(){
   tabsRoot.replaceChildren();
   options.forEach((name,index)=>{
     const button=document.createElement('button');
     button.type='button';
     button.className='tab';
     button.textContent=name;
     button.setAttribute('role','tab');
     button.setAttribute('aria-selected',name===selected?'true':'false');
     button.tabIndex=name===selected?0:-1;
     button.addEventListener('click',()=>{
       if(name===selected)return;
       selected=name;
       render();
       send('select',name);
     });
     button.addEventListener('keydown',event=>{
       if(event.key!=='ArrowRight'&&event.key!=='ArrowLeft')return;
       event.preventDefault();
       const next=(index+(event.key==='ArrowRight'?1:-1)+options.length)%options.length;
       const target=options[next];
       selected=target;
       render();
       send('select',target);
       const active=[...tabsRoot.children].find(x=>x.textContent===target);
       if(active){active.focus();active.scrollIntoView({block:'nearest',inline:'nearest'});}
     });
     tabsRoot.appendChild(button);
   });
   const active=[...tabsRoot.children].find(x=>x.textContent===selected);
   if(active)active.scrollIntoView({block:'nearest',inline:'nearest'});
   setHeight();
 }
 manageButton.addEventListener('click',()=>send('manage',''));
 window.addEventListener('message',event=>{
   const data=event.data||{};
   if(data.type!=='streamlit:render')return;
   const args=data.args||{};
   const nextOptions=Array.isArray(args.options)?args.options.map(String):[];
   const nextSelected=String(args.selected||'');
   const signature=JSON.stringify([nextOptions,nextSelected]);
   if(signature!==lastArgs){
     lastArgs=signature;
     options=nextOptions;
     selected=options.includes(nextSelected)?nextSelected:(options[0]||'');
     render();
   }else setHeight();
 });
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
 setHeight();
})();
</script>
</body>
</html>"""
_WATCHLIST_TABS_DIR = Path(os.getenv(
    "STOCKVISION_WATCHLIST_TABS_COMPONENT_DIR",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_watchlist_tabs_component_v2")
))
_WATCHLIST_TABS_DIR.mkdir(parents=True, exist_ok=True)
(_WATCHLIST_TABS_DIR / "index.html").write_text(_WATCHLIST_TABS_HTML, encoding="utf-8")
sv_watchlist_tabs_component = components.declare_component(
    "stockvision_watchlist_tabs_v2",
    path=str(_WATCHLIST_TABS_DIR),
)

# Dedicated filter bottom sheet matching the supplied mobile trading-app reference.
_WATCH_FILTER_SHEET_HTML = '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<style>\n:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}\n*{box-sizing:border-box}\nhtml,body{margin:0;padding:0;width:100%;background:transparent;color:#f0f3f8;overflow:hidden}\n.sheet{width:100%;height:620px;min-height:620px;background:#0e1119;color:#f0f3f8;padding:16px 28px 18px;display:flex;flex-direction:column}\n.close-row{height:40px;display:flex;align-items:flex-start;justify-content:flex-end;flex:0 0 40px}\n.close{width:34px;height:34px;border:0;background:transparent;color:#dce2eb;font-size:31px;font-weight:300;line-height:1;cursor:pointer;padding:0;display:grid;place-items:center}\n.head{height:55px;display:flex;align-items:center;justify-content:space-between;gap:16px;flex:0 0 55px}\n.title{font-size:19px;font-weight:760;letter-spacing:-.02em;color:#f1f4f8}\n.clear{border:0;background:transparent;color:#159fe8;font-size:17px;font-weight:650;cursor:pointer;padding:7px 0}\n.exchange-row{display:flex;align-items:center;gap:13px;flex-wrap:wrap;min-height:54px;padding:3px 0 8px}\n.pill{height:50px;min-width:108px;padding:0 18px;border:1.5px solid #258fc4;border-radius:28px;background:transparent;color:#cbd7e5;font-size:16px;font-weight:600;cursor:pointer;white-space:nowrap;transition:background .14s,border-color .14s,box-shadow .14s,color .14s}\n.pill.active{border:1.5px solid #17b7f2;background:linear-gradient(180deg,#12a9e4 0%,#087fc5 100%);color:#fff;font-weight:800;box-shadow:0 0 0 2px rgba(18,169,228,.20),0 3px 12px rgba(0,145,220,.22);text-shadow:0 1px 1px rgba(0,0,0,.18)}\n.pill:focus-visible{outline:2px solid #73ccf4;outline-offset:2px}\n.sort-head{height:74px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex:0 0 74px;margin-top:6px}\n.sort-title{font-size:17px;font-weight:650;color:#f1f4f8}\n.default-pill{min-width:128px;height:54px;border:1.5px solid #258fc4;border-radius:28px;background:transparent;color:#d4deea;font-size:16px;font-weight:600;padding:0 18px;cursor:pointer;transition:background .14s,border-color .14s,box-shadow .14s,color .14s}\n.default-pill.active{background:linear-gradient(180deg,#12a9e4 0%,#087fc5 100%);border:1.5px solid #17b7f2;color:#fff;font-weight:800;box-shadow:0 0 0 2px rgba(18,169,228,.20),0 3px 12px rgba(0,145,220,.22)}\n.sort-list{display:flex;flex-direction:column;flex:1;min-height:0}\n.sort-row{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:12px;min-height:84px;border-bottom:1px solid rgba(145,160,180,.20)}\n.sort-label{font-size:16px;font-weight:550;color:#e6ebf2;white-space:nowrap}\n.choices{display:flex;align-items:center;justify-content:flex-end;gap:10px}\n.choice{height:51px;min-width:128px;padding:0 16px;border:1.5px solid #258fc4;border-radius:28px;background:transparent;color:#d4deea;font-size:15px;font-weight:600;white-space:nowrap;cursor:pointer;transition:background .14s,border-color .14s,box-shadow .14s,color .14s}\n.choice.active{background:linear-gradient(180deg,#12a9e4 0%,#087fc5 100%);border:1.5px solid #17b7f2;color:#fff;font-weight:800;box-shadow:0 0 0 2px rgba(18,169,228,.20),0 3px 12px rgba(0,145,220,.22);text-shadow:0 1px 1px rgba(0,0,0,.18)}\n.choice:focus-visible,.default-pill:focus-visible,.clear:focus-visible,.close:focus-visible{outline:2px solid #73ccf4;outline-offset:2px}\n@media(max-width:760px){\n .sheet{padding-left:28px;padding-right:28px}\n .sort-row{grid-template-columns:minmax(0,1fr) auto;gap:7px}\n .choices{gap:8px}\n .choice{min-width:0;padding:0 14px;font-size:14px}\n}\n@media(max-width:560px){\n .sheet{padding-left:20px;padding-right:20px}\n .exchange-row{gap:9px}\n .pill{min-width:0;height:44px;padding:0 18px;font-size:15px}\n .sort-head{height:68px;flex-basis:68px}\n .default-pill{height:46px;min-width:108px}\n .sort-row{min-height:80px}\n .sort-label{font-size:14px}\n .choice{height:44px;padding:0 10px;font-size:12px}\n .choices{gap:6px}\n}\n@media(max-width:380px){\n .sheet{padding-left:15px;padding-right:15px}\n .choice{padding:0 7px;font-size:11px}\n .choices{gap:4px}\n .pill{padding:0 14px}\n}\n</style>\n</head>\n<body>\n<div class="sheet" id="sheet">\n  <div class="close-row"><button class="close" id="close" aria-label="Close filters">×</button></div>\n  <div class="head">\n    <div class="title">Filters</div>\n    <button class="clear" id="clear">Clear</button>\n  </div>\n  <div class="exchange-row" id="exchanges"></div>\n  <div class="sort-head">\n    <div class="sort-title">Sort by</div>\n    <button class="default-pill" id="defaultSort">Default</button>\n  </div>\n  <div class="sort-list" id="sortRows"></div>\n</div>\n<script>\n(function(){\n const exchangeChoices=[\'NSE\',\'BSE\'];\n const sortChoices=[\n   {key:\'% Change\',label:\'% Change\',low:\'Low to high\',high:\'High to low\'},\n   {key:\'Alphabetically\',label:\'Alphabetically\',low:\'A to Z\',high:\'Z to A\'},\n   {key:\'Last traded price\',label:\'Last Traded Price\',low:\'Low to high\',high:\'High to low\'}\n ];\n const root=document.getElementById(\'sheet\');\n const exchangesNode=document.getElementById(\'exchanges\');\n const rowsNode=document.getElementById(\'sortRows\');\n let state={exchanges:[\'NSE\',\'BSE\'],sort_by:\'Default\',sort_direction:\'Saved order\'};\n let lastArgs=null,seq=0;\n\n function send(action,extra){\n   const eventId=String(Date.now())+\'-\'+(++seq);\n   window.parent.postMessage({\n     isStreamlitMessage:true,\n     type:\'streamlit:setComponentValue\',\n     value:Object.assign({action:action,event_id:eventId},extra||{}),\n     dataType:\'json\'\n   },\'*\');\n }\n function frameHeight(){\n   const h=Math.ceil(root.getBoundingClientRect().height+2);\n   window.parent.postMessage({isStreamlitMessage:true,type:\'streamlit:setFrameHeight\',height:h},\'*\');\n }\n function exchangeButton(name){\n   const button=document.createElement(\'button\');\n   button.type=\'button\';\n   button.className=\'pill\'+(state.exchanges.includes(name)?\' active\':\'\');\n   button.textContent=name;\n   button.setAttribute(\'aria-pressed\',state.exchanges.includes(name)?\'true\':\'false\');\n   button.addEventListener(\'click\',()=>{\n     const next=new Set(state.exchanges);\n     if(next.has(name))next.delete(name);else next.add(name);\n     state.exchanges=exchangeChoices.filter(x=>next.has(x));\n     render();\n     send(\'update\',state);\n   });\n   return button;\n }\n function render(){\n   exchangesNode.innerHTML=\'\';\n   exchangeChoices.forEach(name=>exchangesNode.appendChild(exchangeButton(name)));\n   const defaultButton=document.getElementById(\'defaultSort\');\n   defaultButton.classList.toggle(\'active\',state.sort_by===\'Default\');\n   defaultButton.setAttribute(\'aria-pressed\',state.sort_by===\'Default\'?\'true\':\'false\');\n   defaultButton.onclick=()=>{\n     state.sort_by=\'Default\';\n     state.sort_direction=\'Saved order\';\n     render();\n     send(\'update\',state);\n   };\n   rowsNode.innerHTML=\'\';\n   sortChoices.forEach(option=>{\n     const row=document.createElement(\'div\');row.className=\'sort-row\';\n     const label=document.createElement(\'div\');label.className=\'sort-label\';label.textContent=option.label;\n     const choices=document.createElement(\'div\');choices.className=\'choices\';\n     const low=document.createElement(\'button\');low.type=\'button\';low.className=\'choice\';\n     low.textContent=option.low;\n     const high=document.createElement(\'button\');high.type=\'button\';high.className=\'choice\';\n     high.textContent=option.high;\n     const activeForRow=state.sort_by===option.key;\n     const lowActive=activeForRow&&(state.sort_direction=== \'Low to high\'||state.sort_direction===\'A to Z\');\n     const highActive=activeForRow&&(state.sort_direction===\'High to low\'||state.sort_direction===\'Z to A\');\n     low.classList.toggle(\'active\',lowActive);high.classList.toggle(\'active\',highActive);\n     low.setAttribute(\'aria-pressed\',lowActive?\'true\':\'false\');\n     high.setAttribute(\'aria-pressed\',highActive?\'true\':\'false\');\n     low.addEventListener(\'click\',()=>{\n       state.sort_by=option.key;\n       state.sort_direction=option.low;\n       render();send(\'update\',state);\n     });\n     high.addEventListener(\'click\',()=>{\n       state.sort_by=option.key;\n       state.sort_direction=option.high;\n       render();send(\'update\',state);\n     });\n     choices.append(low,high);row.append(label,choices);rowsNode.appendChild(row);\n   });\n   requestAnimationFrame(frameHeight);\n }\n document.getElementById(\'close\').addEventListener(\'click\',()=>send(\'close\'));\n document.getElementById(\'clear\').addEventListener(\'click\',()=>{\n   state={exchanges:exchangeChoices.slice(),sort_by:\'Default\',sort_direction:\'Saved order\'};\n   render();send(\'clear\',state);\n });\n window.addEventListener(\'message\',event=>{\n   const data=event.data||{};\n   if(data.type!==\'streamlit:render\')return;\n   const args=data.args||{};\n   const incoming={\n     exchanges:Array.isArray(args.exchanges)?args.exchanges.slice():exchangeChoices.slice(),\n     sort_by:args.sort_by||\'Default\',\n     sort_direction:args.sort_direction||\'Saved order\'\n   };\n   const json=JSON.stringify(incoming);\n   if(json!==lastArgs){state=incoming;lastArgs=json;render();}\n   else requestAnimationFrame(frameHeight);\n });\n window.parent.postMessage({isStreamlitMessage:true,type:\'streamlit:componentReady\',apiVersion:1},\'*\');\n render();\n})();\n</script>\n</body>\n</html>'
_WATCH_FILTER_SHEET_DIR = Path(os.getenv(
    "STOCKVISION_WATCH_FILTER_COMPONENT_DIR",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_watch_filter_component_v1")
))
_WATCH_FILTER_SHEET_DIR.mkdir(parents=True, exist_ok=True)
(_WATCH_FILTER_SHEET_DIR / "index.html").write_text(_WATCH_FILTER_SHEET_HTML, encoding="utf-8")
sv_watch_filter_sheet_component = components.declare_component(
    "stockvision_watch_filter_sheet_v1",
    path=str(_WATCH_FILTER_SHEET_DIR),
)

# Stock editor component: handle, stock details and red remove button in one row.
_WATCH_EDIT_ROW_HTML = r"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;background:transparent;color:#e9eff7;overflow:hidden}
.wrap{width:100%;padding:0 1px 3px}.list{display:flex;flex-direction:column;width:100%;gap:0}
.row{display:grid;grid-template-columns:32px minmax(0,1fr) 44px;align-items:center;gap:10px;width:100%;height:70px;min-height:70px;max-height:70px;padding:0 10px;border-bottom:1px solid rgba(140,158,180,.22);background:#171716;transition:background .12s,opacity .12s}
.row:hover{background:#1c1d1c}.row.dragging{opacity:.42;background:#1c2b36}.row.drop-target{background:#1c2b36;box-shadow:inset 0 0 0 1px rgba(58,200,165,.48)}
.handle{width:28px;height:42px;display:flex;align-items:center;justify-content:center;color:#8998aa;font-size:22px;line-height:1;letter-spacing:-4px;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none}
.handle:active{cursor:grabbing}.details{min-width:0;display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:3px;text-align:left;overflow:hidden}
.name{width:100%;color:#edf2f8;font-size:13px;font-weight:760;line-height:1.25;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.exchange{width:100%;color:#9aa7b7;font-size:12px;font-weight:650;line-height:1.2;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.remove{justify-self:end;width:38px;height:38px;min-width:38px;border:0;border-radius:50%;background:#168FE0;color:#061523;display:grid;place-items:center;font-size:22px;font-weight:800;line-height:1;cursor:pointer;padding:0}
.remove:hover{background:#35A9E8}.remove:focus-visible,.handle:focus-visible{outline:2px solid #63c5ee;outline-offset:2px}
.empty{padding:18px 12px;color:#9aa7b7;text-align:center;font-size:12px;border:1px dashed #3a4655;border-radius:9px}
</style></head><body><div class="wrap"><div class="list" id="list"></div></div>
<script>
(function(){
 const list=document.getElementById('list');let items=[],argsItems=[],dragFrom=-1,sequence=0;
 function send(value){window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',value:value,dataType:'json'},'*')}
 function eventId(){return String(Date.now())+'-'+(++sequence)}
 function setHeight(){const height=Math.max(48,Math.ceil(document.querySelector('.wrap').getBoundingClientRect().height+6));window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:height},'*')}
 function splitLabel(raw){const parts=String(raw||'').split('\n');return{name:parts.shift()||'',exchange:parts.join(' · ')}}
 function clearDrag(){dragFrom=-1;document.querySelectorAll('.row').forEach(row=>row.classList.remove('dragging','drop-target'))}
 function moveItem(from,to,after){
   if(from<0||to<0||from>=items.length||to>=items.length||from===to)return;
   const next=items.slice(),moved=next.splice(from,1)[0];let at=to+(after?1:0);if(from<at)at--;
   at=Math.max(0,Math.min(at,next.length));next.splice(at,0,moved);
   if(next.every((v,i)=>v===items[i]))return;
   items=next;render();send({action:'reorder',items:items.slice(),event_id:eventId()});
 }
 function render(){
   list.innerHTML='';
   if(!items.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='No stocks in this watchlist.';list.appendChild(empty);requestAnimationFrame(setHeight);return}
   items.forEach((raw,index)=>{
     const row=document.createElement('div');row.className='row';row.dataset.index=String(index);row.draggable=true;
     const handle=document.createElement('span');handle.className='handle';handle.textContent='⠿';handle.title='Drag to reorder';handle.setAttribute('role','button');handle.setAttribute('tabindex','0');handle.setAttribute('aria-label','Drag to reorder');
     const details=document.createElement('div');details.className='details';const split=splitLabel(raw);
     const name=document.createElement('div');name.className='name';name.textContent=split.name;
     const exchange=document.createElement('div');exchange.className='exchange';exchange.textContent=split.exchange;details.append(name);if(split.exchange)details.append(exchange);
     const remove=document.createElement('button');remove.type='button';remove.className='remove';remove.textContent='×';remove.title='Remove stock';remove.setAttribute('aria-label','Remove '+split.name);
     remove.addEventListener('click',event=>{event.preventDefault();event.stopPropagation();const removed=items[index];items=items.filter((_,i)=>i!==index);render();send({action:'remove',item:removed,items:items.slice(),event_id:eventId()})});
     row.append(handle,details,remove);
     row.addEventListener('dragstart',event=>{if(event.target.closest('button.remove')){event.preventDefault();return}dragFrom=index;row.classList.add('dragging');event.dataTransfer.effectAllowed='move';try{event.dataTransfer.setData('text/plain',String(index))}catch(_){}});
     row.addEventListener('dragend',clearDrag);row.addEventListener('dragover',event=>{event.preventDefault();row.classList.add('drop-target')});row.addEventListener('dragleave',()=>row.classList.remove('drop-target'));
     row.addEventListener('drop',event=>{event.preventDefault();row.classList.remove('drop-target');let from=dragFrom;if(from<0){try{from=Number(event.dataTransfer.getData('text/plain'))}catch(_){}}const rect=row.getBoundingClientRect();moveItem(from,index,event.clientY>rect.top+rect.height/2);clearDrag()});
     handle.addEventListener('pointerdown',event=>{if(event.pointerType==='mouse')return;dragFrom=index;handle.setPointerCapture(event.pointerId);row.classList.add('dragging');event.preventDefault()});
     handle.addEventListener('pointermove',event=>{if(dragFrom<0||event.pointerType==='mouse')return;const target=document.elementFromPoint(event.clientX,event.clientY),targetRow=target&&target.closest('.row');document.querySelectorAll('.row').forEach(candidate=>candidate.classList.toggle('drop-target',candidate===targetRow))});
     handle.addEventListener('pointerup',event=>{if(dragFrom<0||event.pointerType==='mouse')return;const target=document.elementFromPoint(event.clientX,event.clientY),targetRow=target&&target.closest('.row'),from=dragFrom,to=targetRow?Number(targetRow.dataset.index):-1,rect=targetRow?targetRow.getBoundingClientRect():null,after=!!(rect&&event.clientY>rect.top+rect.height/2);clearDrag();if(to>=0)moveItem(from,to,after)});
     handle.addEventListener('pointercancel',clearDrag);
     handle.addEventListener('keydown',event=>{if((event.key==='ArrowUp'||event.key==='ArrowDown')&&items.length>1){event.preventDefault();const to=Math.max(0,Math.min(items.length-1,index+(event.key==='ArrowUp'?-1:1)));if(to!==index){const next=items.slice(),moved=next.splice(index,1)[0];next.splice(to,0,moved);items=next;render();send({action:'reorder',items:items.slice(),event_id:eventId()})}}});
     list.appendChild(row);
   });requestAnimationFrame(setHeight);
 }
 window.addEventListener('message',event=>{const data=event.data||{};if(data.type!=='streamlit:render')return;const args=data.args||{},next=Array.isArray(args.items)?args.items.map(String):[];if(JSON.stringify(next)!==JSON.stringify(argsItems)){argsItems=next.slice();items=next.slice();render()}else requestAnimationFrame(setHeight)});
 window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');render();
})();
</script></body></html>"""
_WATCH_EDIT_ROW_DIR = Path(os.getenv(
    "STOCKVISION_WATCH_EDIT_ROW_COMPONENT_DIR",
    str(Path(__import__("tempfile").gettempdir()) / "stockvision_watch_edit_row_component_v1")
))
_WATCH_EDIT_ROW_DIR.mkdir(parents=True, exist_ok=True)
(_WATCH_EDIT_ROW_DIR / "index.html").write_text(_WATCH_EDIT_ROW_HTML, encoding="utf-8")
sv_watch_edit_row_component = components.declare_component(
    "stockvision_watch_edit_rows_v1",
    path=str(_WATCH_EDIT_ROW_DIR),
)

# Quote-aware dropdown used by the market heatmap index picker. Positive and
# negative price movement is styled independently in every option row.
_INDEX_QUOTE_SELECT_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;font-family:Manrope,Arial,sans-serif}*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;color:#e9eff7;overflow:hidden}
.wrap{position:relative;width:100%;padding:1px 0 3px}.trigger{width:100%;min-height:44px;border:1px solid #3b4657;border-radius:10px;background:#141c28;color:#e9eff7;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:7px 13px;text-align:left;font:inherit;cursor:pointer}
.trigger:hover,.trigger.open{border-color:#3ac8a5}.trigger-main{min-width:0;display:flex;align-items:center;gap:13px;flex-wrap:wrap}.trigger-name{font-size:13px;font-weight:800;white-space:nowrap}.trigger-value{font:700 13px 'DM Mono',monospace;white-space:nowrap}.trigger-change{font:600 12px 'DM Mono',monospace;white-space:nowrap}.positive{color:#32b58d!important}.negative{color:#ef777d!important}.neutral{color:#91a0b4!important}.caret{color:#91a0b4;font-size:14px;flex:0 0 auto}
.menu{display:none;position:relative;margin-top:6px;z-index:20;max-height:244px;overflow:auto;border:1px solid #39475a;border-radius:10px;background:#101722;box-shadow:0 12px 30px rgba(0,0,0,.42)}.menu.open{display:block}.search{position:sticky;top:0;width:100%;height:38px;border:0;border-bottom:1px solid #293648;background:#141c28;color:#e9eff7;padding:0 12px;font:12px Manrope,Arial,sans-serif;outline:none}.option{width:100%;display:grid;grid-template-columns:minmax(120px,1.1fr) minmax(90px,.8fr) minmax(150px,1.2fr);gap:10px;align-items:center;padding:10px 12px;border:0;border-bottom:1px solid #202c3b;background:transparent;color:#e9eff7;text-align:left;cursor:pointer;font:inherit}.option:last-child{border-bottom:0}.option:hover,.option.active{background:#1b2938}.option-name{font-size:12px;font-weight:750;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.option-value{font:650 12px 'DM Mono',monospace;text-align:right;white-space:nowrap}.option-change{font:600 11px 'DM Mono',monospace;text-align:right;white-space:nowrap}.empty{padding:12px;color:#91a0b4;font-size:12px}
@media(max-width:640px){.option{grid-template-columns:minmax(0,1fr) auto;gap:5px}.option-name{grid-column:1}.option-value{grid-column:2;grid-row:1}.option-change{grid-column:1/3;text-align:left}}
</style></head><body><div class="wrap"><button class="trigger" id="trigger" type="button"><span class="trigger-main" id="selected"></span><span class="caret">▾</span></button><div class="menu" id="menu"><input class="search" id="search" placeholder="Search index" autocomplete="off"><div id="options"></div></div></div>
<script>
(function(){const trigger=document.getElementById('trigger'),selected=document.getElementById('selected'),menu=document.getElementById('menu'),search=document.getElementById('search'),list=document.getElementById('options');let options=[],value='',open=false;
 function send(v){window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',value:v,dataType:'json'},'*')}
 function height(){window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:open?300:54},'*')}
 function makeSpan(cls,txt){const x=document.createElement('span');x.className=cls;x.textContent=txt||'';return x}
 function selectedRow(){selected.innerHTML='';const item=options.find(x=>x.name===value);if(!item){selected.append(makeSpan('trigger-name','Choose index'));return}selected.append(makeSpan('trigger-name',item.name));selected.append(makeSpan('trigger-value '+(item.direction||'neutral'),item.last||'—'));selected.append(makeSpan('trigger-change '+(item.direction||'neutral'),item.change_text||'Quote unavailable'))}
 function renderOptions(){list.innerHTML='';const q=search.value.trim().toLowerCase();const matched=options.filter(x=>!q||String(x.name).toLowerCase().includes(q));if(!matched.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='No matching indices';list.append(empty);return}matched.forEach(item=>{const row=document.createElement('button');row.type='button';row.className='option'+(item.name===value?' active':'');row.append(makeSpan('option-name',item.name),makeSpan('option-value '+(item.direction||'neutral'),item.last||'—'),makeSpan('option-change '+(item.direction||'neutral'),item.change_text||'Quote unavailable'));row.addEventListener('click',()=>{value=item.name;selectedRow();open=false;menu.classList.remove('open');trigger.classList.remove('open');height();send(value)});list.append(row)})}
 trigger.addEventListener('click',()=>{open=!open;menu.classList.toggle('open',open);trigger.classList.toggle('open',open);if(open){search.value='';renderOptions();search.focus()}height()});search.addEventListener('input',renderOptions);document.addEventListener('mousedown',e=>{if(!e.target.closest('.wrap')&&open){open=false;menu.classList.remove('open');trigger.classList.remove('open');height()}});search.addEventListener('keydown',e=>{if(e.key==='Escape'){open=false;menu.classList.remove('open');trigger.classList.remove('open');height()}});
 window.addEventListener('message',e=>{const d=e.data||{};if(d.type!=='streamlit:render')return;const a=d.args||{};options=Array.isArray(a.options)?a.options:[];value=String(a.selected||'');selectedRow();if(open)renderOptions();height()});window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
})();
</script></body></html>'''
_INDEX_QUOTE_SELECT_DIR = Path(os.getenv("STOCKVISION_INDEX_QUOTE_COMPONENT_DIR", str(Path(__import__("tempfile").gettempdir()) / "stockvision_index_quote_component")))
_INDEX_QUOTE_SELECT_DIR.mkdir(parents=True, exist_ok=True)
(_INDEX_QUOTE_SELECT_DIR / "index.html").write_text(_INDEX_QUOTE_SELECT_HTML, encoding="utf-8")
sv_index_quote_select_component = components.declare_component("stockvision_index_quote_select", path=str(_INDEX_QUOTE_SELECT_DIR))


# Company detail and chart-period navigation share a dedicated HTML component.
# The strip is intrinsic-width; each segment is sized to its label plus padding.
# The viewport scrolls horizontally on narrow screens without stretching tabs.
_CONTENT_FIT_STOCK_TABS_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: dark; font-family: Manrope, Arial, sans-serif; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; width: max-content; min-width: 0; max-width: none; overflow: visible; background: transparent; color: #e9eff7; }
/* Do not let the component's full-width iframe viewport become the tab strip.
   Every wrapper is intrinsic-width; only the individual buttons determine the
   overall strip length. On narrow screens the page can scroll horizontally. */
.viewport { display: inline-block; width: max-content; min-width: 0; max-width: none; overflow: visible; padding: 1px 1px 4px; }
.tabs { display: inline-flex; flex: 0 0 auto; flex-flow: row nowrap; align-items: stretch; width: max-content; min-width: 0; max-width: none; gap: 22px; }
.tab {
  appearance: none; -webkit-appearance: none; box-sizing: border-box;
  display: flex; flex: 0 0 auto; width: max-content; min-width: max-content; max-width: none;
  height: 40px; min-height: 40px; max-height: 40px;
  align-items: center; justify-content: center; margin: 0; padding: 0 4px;
  border: 0; border-bottom: 2px solid transparent; border-radius: 0;
  background: transparent; color: #aebdce; font: 600 12px Manrope, Arial, sans-serif;
  line-height: 1; letter-spacing: 0; text-align: center; white-space: nowrap;
  overflow: visible; text-overflow: clip; cursor: pointer;
}
.tab:hover { background: transparent; border: 0; border-bottom: 2px solid rgba(22,143,224,.45); color:#eaf6ff; }
.tab[aria-pressed="true"] {
  position: relative; z-index: 1; color: #66c5f4!important;
  background: transparent!important; border: 0!important;
  border-bottom: 2px solid #168FE0!important;
  box-shadow: none!important; font-weight: 800;
}
.tab:focus-visible { outline: 2px solid #7ac7f5; outline-offset: -3px; }
</style>
</head>
<body>
<div class="viewport" id="viewport">
  <div class="tabs" id="tabs" role="group" aria-label="Selection options"></div>
</div>
<script>
(function () {
  const tabsRoot = document.getElementById('tabs');
  const viewport = document.getElementById('viewport');
  let options = [];
  let selected = '';
  let tabHeight = 40;
  let frameHeight = 51;
  const measureCanvas = document.createElement('canvas');
  const measureContext = measureCanvas.getContext('2d');

  function labelWidth(value) {
    // Match the visible button font. Add horizontal padding and a small safety
    // margin so no label is clipped at browser zoom levels.
    measureContext.font = '600 12px Manrope, Arial, sans-serif';
    return Math.ceil(measureContext.measureText(String(value)).width + 36);
  }

  let eventSequence = 0;
  function sendValue(value) {
    const eventId = String(Date.now()) + '-' + (++eventSequence);
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: 'streamlit:setComponentValue',
      value: { selected: value, event_id: eventId },
      dataType: 'json'
    }, '*');
  }

  function setFrameHeight() {
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: 'streamlit:setFrameHeight',
      height: frameHeight
    }, '*');
  }

  function choose(value) {
    if (!options.includes(value) || value === selected) return;
    selected = value;
    render();
    sendValue(value);
  }

  function render() {
    tabsRoot.replaceChildren();
    options.forEach((value, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'tab';
      button.textContent = value;
      button.setAttribute('aria-pressed', value === selected ? 'true' : 'false');
      button.tabIndex = 0;
      const preferredWidth = labelWidth(value);
      // Each cell is only as wide as its own label plus fixed horizontal
      // padding. The strip itself stays intrinsic-width instead of stretching
      // to the iframe/window width; the outer viewport handles narrow screens.
      button.style.flex = '0 0 auto';
      button.style.width = `${preferredWidth}px`;
      button.style.minWidth = `${preferredWidth}px`;
      button.style.maxWidth = `${preferredWidth}px`;
      button.style.height = `${tabHeight}px`;
      button.style.minHeight = `${tabHeight}px`;
      button.style.maxHeight = `${tabHeight}px`;
      button.addEventListener('click', () => choose(value));
      button.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
        event.preventDefault();
        const next = (index + (event.key === 'ArrowRight' ? 1 : -1) + options.length) % options.length;
        const target = options[next];
        choose(target);
        const targetButton = tabsRoot.children[next];
        if (targetButton) targetButton.focus();
      });
      tabsRoot.appendChild(button);
    });
    setFrameHeight();
  }

  window.addEventListener('message', (event) => {
    const data = event.data || {};
    if (data.type !== 'streamlit:render') return;
    const args = data.args || {};
    const nextOptions = Array.isArray(args.options) ? args.options.map(String) : [];
    const nextSelected = String(args.selected || '');
    const nextHeight = Number.isFinite(Number(args.tab_height)) && Number(args.tab_height) > 0 ? Number(args.tab_height) : 40;
    const nextFrameHeight = Number.isFinite(Number(args.frame_height)) && Number(args.frame_height) > 0 ? Number(args.frame_height) : 51;
    const optionsChanged = JSON.stringify(nextOptions) !== JSON.stringify(options);
    const selectionChanged = nextSelected !== selected;
    const dimensionsChanged = nextHeight !== tabHeight || nextFrameHeight !== frameHeight;
    options = nextOptions;
    tabHeight = nextHeight;
    frameHeight = nextFrameHeight;
    if (options.length) selected = options.includes(nextSelected) ? nextSelected : options[0];
    if (optionsChanged || selectionChanged || dimensionsChanged) render();
    else setFrameHeight();
  });

  window.parent.postMessage({
    isStreamlitMessage: true,
    type: 'streamlit:componentReady',
    apiVersion: 1
  }, '*');
  setFrameHeight();
})();
</script>
</body>
</html>"""
_CONTENT_FIT_STOCK_TABS_DIR = Path(
    os.getenv(
        "STOCKVISION_CONTENT_FIT_TABS_COMPONENT_DIR_V3",
        str(Path(__import__("tempfile").gettempdir()) / "stockvision_content_fit_tabs_component_v3"),
    )
)
_CONTENT_FIT_STOCK_TABS_DIR.mkdir(parents=True, exist_ok=True)
(_CONTENT_FIT_STOCK_TABS_DIR / "index.html").write_text(_CONTENT_FIT_STOCK_TABS_HTML, encoding="utf-8")
sv_content_fit_stock_tabs_component = components.declare_component(
    "stockvision_content_fit_stock_tabs_v3", path=str(_CONTENT_FIT_STOCK_TABS_DIR)
)


def _render_intrinsic_tabs(options, selected, key, tab_height=40):
    """Render transparent blue-outline tabs with canonical Streamlit state."""
    clean = [str(x) for x in options]
    if not clean:
        return selected

    state_key = str(key)
    current = st.session_state.get(state_key, selected)
    if current not in clean:
        current = selected if selected in clean else clean[0]
        st.session_state[state_key] = current

    component_key = "sv_intrinsic_segment_" + re.sub(
        r"[^a-zA-Z0-9_-]", "_", state_key
    )
    event_state_key = component_key + "__last_event"

    result = sv_content_fit_stock_tabs_component(
        options=clean,
        selected=current,
        tab_height=int(tab_height),
        frame_height=max(43, int(tab_height) + 11),
        key=component_key,
        default=None,
    )

    if isinstance(result, dict):
        event_id = str(result.get("event_id") or "")
        if event_id and st.session_state.get(event_state_key) != event_id:
            st.session_state[event_state_key] = event_id
            requested = str(result.get("selected") or "")
            if requested in clean:
                st.session_state[state_key] = requested
                current = requested

    current = st.session_state.get(state_key, current)
    if current not in clean:
        current = clean[0]
        st.session_state[state_key] = current
    return current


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

# Explorer list mirrors a modern market-indices screen: searchable Indian and
# global benchmarks, with key and sector-based groupings. Prices always come
# from the provider; unavailable symbols remain visibly unavailable.
INDIAN_INDEX_EXPLORER = [
    {"name": "NIFTY 50", "label": "NIFTY", "symbol": "^NSEI", "group": "key"},
    {"name": "SENSEX", "label": "SENSEX", "symbol": "^BSESN", "group": "key"},
    {"name": "NIFTY BANK", "label": "BANKNIFTY", "symbol": "^NSEBANK", "group": "key"},
    {"name": "INDIA VIX", "label": "INDIAVIX", "symbol": "^INDIAVIX", "group": "key"},
    {"name": "NIFTY FINANCIAL SERVICES", "label": "FINNIFTY", "symbol": "^CNXFIN", "group": "key"},
    {"name": "NIFTY MIDCAP 50", "label": "MIDCPNIFTY", "symbol": "^NSEMDCP50", "group": "key"},
    {"name": "NIFTY 500", "label": "NIFTY 500", "symbol": "^CNX500", "group": "key"},
    {"name": "NIFTY SMALLCAP 100", "label": "NIFTY SMALLCAP", "symbol": "^NSESML100", "group": "key"},
    {"name": "NIFTY NEXT 50", "label": "NIFTY NEXT 50", "symbol": "^NSMIDCP", "group": "key"},
    {"name": "NIFTY MIDCAP 100", "label": "NIFTY MIDCAP 100", "symbol": "^NSEMDCP100", "group": "key"},
    {"name": "NIFTY IT", "label": "NIFTY IT", "symbol": "^CNXIT", "group": "sector"},
    {"name": "NIFTY AUTO", "label": "NIFTY AUTO", "symbol": "^CNXAUTO", "group": "sector"},
    {"name": "NIFTY PHARMA", "label": "NIFTY PHARMA", "symbol": "^CNXPHARMA", "group": "sector"},
    {"name": "NIFTY FMCG", "label": "NIFTY FMCG", "symbol": "^CNXFMCG", "group": "sector"},
    {"name": "NIFTY METAL", "label": "NIFTY METAL", "symbol": "^CNXMETAL", "group": "sector"},
    {"name": "NIFTY REALTY", "label": "NIFTY REALTY", "symbol": "^CNXREALTY", "group": "sector"},
    {"name": "NIFTY PSU BANK", "label": "NIFTY PSU BANK", "symbol": "^CNXPSUBANK", "group": "sector"},
    {"name": "NIFTY PRIVATE BANK", "label": "NIFTY PRIVATE BANK", "symbol": "^CNXPVTBANK", "group": "sector"},
    {"name": "NIFTY ENERGY", "label": "NIFTY ENERGY", "symbol": "^CNXENERGY", "group": "sector"},
    {"name": "NIFTY INFRASTRUCTURE", "label": "NIFTY INFRA", "symbol": "^CNXINFRA", "group": "sector"},
    {"name": "NIFTY MEDIA", "label": "NIFTY MEDIA", "symbol": "^CNXMEDIA", "group": "sector"},
]

GLOBAL_INDEX_CATALOG = {
    "DOW JONES": "^DJI",
    "S&P 500": "^GSPC",
    "NASDAQ COMPOSITE": "^IXIC",
    "FTSE 100": "^FTSE",
    "DAX": "^GDAXI",
    "CAC 40": "^FCHI",
    "NIKKEI 225": "^N225",
    "HANG SENG": "^HSI",
    "SHANGHAI COMPOSITE": "000001.SS",
    "ASX 200": "^AXJO",
    "KOSPI": "^KS11",
    "STRAITS TIMES": "^STI",
}
GLOBAL_INDEX_EXPLORER = [
    {"name": name, "label": name, "symbol": symbol, "group": "key"}
    for name, symbol in GLOBAL_INDEX_CATALOG.items()
]
INDEXES.update(GLOBAL_INDEX_CATALOG)
INDEX_CATEGORIES.update({name: "Global" for name in GLOBAL_INDEX_CATALOG})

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
    "Risk Analysis", "Trading Planner",
    "AI Stock Scanner", "Watchlist & Alerts", "News & Sentiment", "Settings",
]

# 03. THEME / GLOBAL VISUAL SYSTEM -------------------------------------------
# Dark mode is the sole application theme; the appearance selector is removed.
st.session_state.sv_theme = "Dark"
st.session_state.pop("sv_theme_radio", None)
st.session_state.sv_theme_version = APP_VERSION
if "sv_page" not in st.session_state:
    st.session_state.sv_page = "Market Dashboard"
if st.session_state.get("sv_page") not in PAGES:
    st.session_state.sv_page = "Market Dashboard"
if "sv_global_symbol" not in st.session_state:
    st.session_state.sv_global_symbol = "RELIANCE"
if st.session_state.get("sv_explore_exchange") not in (None, "NSE", "BSE"):
    st.session_state.sv_explore_exchange = "NSE"
if st.session_state.get("sv_global_exchange") not in (None, "NSE", "BSE"):
    st.session_state.sv_global_exchange = "NSE"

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
 --sv-ui-accent:#168FE0;
 --primary-color:#168FE0; --st-primary-color:#168FE0; color-scheme:dark;
}}
html,body,[class*="css"] {{ font-family:'Manrope',sans-serif; }}
.stApp {{ background:var(--sv-bg); color:var(--sv-text); }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {{ display:none !important; width:0 !important; min-width:0 !important; }}
[data-testid="stAppViewContainer"] > .main {{ margin-left:0 !important; }}
.block-container {{ max-width:1640px; padding-top:3.8rem!important; padding-bottom:3.3rem; }}
h1,h2,h3,h4 {{ color:var(--sv-text)!important; font-family:'Manrope',sans-serif!important; letter-spacing:-.035em; }}
h1 {{ font-size:1.95rem!important; font-weight:800!important; }}
h2 {{ font-size:1.25rem!important; font-weight:800!important; }}
h3 {{ font-size:1.02rem!important; font-weight:750!important; }}
p,label {{ color:var(--sv-text); }}
[data-testid="stMetric"] {{ background:var(--sv-surface); border:1px solid var(--sv-border); border-radius:12px; padding:15px 17px; min-height:106px; }}
[data-testid="stMetricLabel"] p {{ color:var(--sv-muted)!important; font-size:.68rem!important; font-weight:800!important; letter-spacing:.08em; text-transform:uppercase; }}
[data-testid="stMetricValue"] {{ font-family:'DM Mono',monospace; font-size:1.45rem!important; font-weight:500; letter-spacing:-.035em; }}
[data-testid="stMetricDelta"] {{ font-family:'DM Mono',monospace; font-size:.76rem!important; }}
.sv-benchmark-card {{
 display:flex;flex-direction:column;align-items:flex-start;box-sizing:border-box;
 width:100%;height:118px;min-height:118px;max-height:118px;
 background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:13px;
 padding:15px 17px;overflow:hidden;
}}
/* Pinned index cards are rendered as single clickable HTML buttons. */
.sv-benchmark-label {{
 color:var(--sv-muted);font-size:.66rem;font-weight:850;letter-spacing:.09em;
 text-transform:uppercase;line-height:1.25;min-height:14px;max-width:100%;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}}
.sv-benchmark-value {{
 display:block;width:100%;box-sizing:border-box;
 font-family:'DM Mono',monospace;font-size:clamp(1.12rem,1.65vw,1.43rem);
 font-weight:750;letter-spacing:-.035em;line-height:1.2;margin-top:9px;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
 font-variant-numeric:tabular-nums;
}}
.sv-benchmark-value.positive {{color:#32B58D}} .sv-benchmark-value.negative {{color:#EF777D}} .sv-benchmark-value.neutral {{color:var(--sv-muted)}}
.sv-benchmark-delta {{
 display:inline-flex;align-items:center;gap:4px;max-width:100%;box-sizing:border-box;
 border-radius:20px;padding:3px 8px;margin-top:auto;font:600 .68rem 'DM Mono',monospace;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;line-height:1.25;
}}
.sv-benchmark-delta.positive {{color:#7BE0BB;background:rgba(50,181,141,.13)}} .sv-benchmark-delta.negative {{color:#F28B98;background:rgba(239,119,125,.13)}} .sv-benchmark-delta.neutral {{color:var(--sv-muted);background:var(--sv-surface2)}}
.sv-benchmark-row-gap {{height:12px;width:100%;}}
.sv-compare-heading {{font-size:.68rem;color:var(--sv-muted);font-weight:850;letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px}}
.sv-compare-card {{min-height:100%;background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:12px;padding:10px 12px}}
.sv-compare-card [data-testid="stSelectbox"] {{margin:0}}
.sv-compare-card [data-testid="stSelectbox"] label {{display:none}}
.sv-compare-card [data-baseweb="select"] > div {{background:var(--sv-surface2);border-color:var(--sv-border);border-radius:9px}}
[data-testid="stVerticalBlockBorderWrapper"]:has(div[class*="st-key-sv_index_compare_slot_"]) {{background:var(--sv-surface)!important;border:1px solid var(--sv-border)!important;border-radius:12px!important;padding:10px 12px!important;}}
.sv-market-ticker-fixed {{position:fixed!important;top:0!important;left:0!important;right:0!important;width:100vw!important;height:36px!important;z-index:999999!important;overflow:hidden!important;border-radius:0!important;border-left:0!important;border-right:0!important;background:#111a26!important;opacity:1!important;filter:none!important;backdrop-filter:none!important;}}
/* Persistent transparent bottom navigation: the iframe renders the tab strip. */
.st-key-sv_bottom_navigation {{
  position:fixed!important;left:50%!important;bottom:12px!important;transform:translateX(-50%)!important;
  width:min(620px,calc(100vw - 24px))!important;max-width:calc(100vw - 24px)!important;
  z-index:999990!important;background:rgba(11,16,25,.88)!important;
  border:1px solid rgba(125,145,168,.20)!important;border-radius:14px!important;
  padding:2px 10px 0!important;box-shadow:0 10px 30px rgba(0,0,0,.30)!important;
  backdrop-filter:blur(12px)!important;-webkit-backdrop-filter:blur(12px)!important;
}}
.st-key-sv_bottom_navigation [data-testid="stElementContainer"],
.st-key-sv_bottom_navigation [data-testid="stCustomComponentV1"],
.st-key-sv_bottom_navigation iframe {{
  display:block!important;width:100%!important;max-width:100%!important;
  border:0!important;background:transparent!important;box-shadow:none!important;
}}
/* Cleaner, roomy moving-average multi-select */
div[class*="st-key-sv_detailed_chart_mas_"] [data-testid="stMultiSelect"] {{width:100%!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="select"] > div {{min-height:48px!important;background:var(--sv-surface)!important;border:1px solid var(--sv-border)!important;border-radius:12px!important;padding:5px 8px!important;box-shadow:none!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="tag"] {{background:#263548!important;border:1px solid #40536b!important;border-radius:8px!important;color:#e9eff7!important;padding:3px 7px!important;margin:3px!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="tag"] span {{color:#e9eff7!important;font-weight:700!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="tag"] button {{color:#b9c7d8!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="tag"] button:hover {{background:#3b4d63!important;color:#fff!important;}}
div[class*="st-key-sv_detailed_chart_mas_"] [data-baseweb="select"] input {{min-width:90px!important;}}

div[class*="st-key-sv_home_edit_indices_tile"] button {{
 width:100%!important;min-height:118px!important;height:118px!important;box-sizing:border-box!important;
 display:flex!important;flex-direction:column!important;align-items:center!important;justify-content:center!important;
 white-space:pre-line!important;background:var(--sv-surface)!important;color:var(--sv-text)!important;
 border:1px solid var(--sv-border)!important;border-radius:12px!important;padding:14px 12px!important;
 font-size:.88rem!important;font-weight:800!important;box-shadow:none!important;
}}
div[class*="st-key-sv_home_edit_indices_tile"] button:hover {{border-color:var(--sv-ui-accent)!important;transform:translateY(-1px);}}
.stButton>button,.stDownloadButton>button {{ border:1px solid var(--sv-border); border-radius:9px; min-height:2.45rem; font-weight:750; transition:all .15s ease; }}
.stButton>button:hover,.stDownloadButton>button:hover {{ border-color:var(--sv-ui-accent); transform:translateY(-1px); }}
.stButton>button[kind="primary"] {{ background:var(--sv-ui-accent); border-color:var(--sv-ui-accent); color:#06140F; }}
[data-testid="stFormSubmitButton"] button,
[data-testid="stFormSubmitButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] {{
  background:#168FE0!important;
  background-color:#168FE0!important;
  border:1px solid #168FE0!important;
  color:#FFFFFF!important;
  box-shadow:0 3px 12px rgba(22,143,224,.22)!important;
}}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stFormSubmitButton"] button:focus,
[data-testid="stFormSubmitButton"] button:active {{
  background:#087FC5!important;
  background-color:#087FC5!important;
  border-color:#087FC5!important;
  color:#FFFFFF!important;
}}
[data-testid="stFormSubmitButton"] button *,
[data-testid="stFormSubmitButton"] button svg {{
  color:#FFFFFF!important;
  fill:currentColor!important;
}}
.stTextInput input,.stNumberInput input,.stTextArea textarea {{ border-radius:9px!important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--sv-border); border-radius:10px; overflow:hidden; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:var(--sv-border); border-radius:12px; }}
[data-testid="stExpander"] {{ border:1px solid var(--sv-border); border-radius:10px; background:var(--sv-surface); }}
[data-testid="stCaptionContainer"] p {{ color:var(--sv-muted); font-size:.72rem; }}
/* Blue is the navigation/segmented-control accent; financial gain/loss colours remain semantic. */
input[type=checkbox] {{accent-color:var(--sv-ui-accent)!important;}}
/* All native segmented selectors share the transparent app-tab treatment. */
[data-testid="stSegmentedControl"] {{
  background:transparent!important;border:0!important;box-shadow:none!important;
}}
[data-testid="stSegmentedControl"] > div {{
  display:flex!important;align-items:stretch!important;gap:22px!important;
  background:transparent!important;border:0!important;box-shadow:none!important;
}}
[data-testid="stSegmentedControl"] button,
[data-testid="stSegmentedControl"] [role="radio"] {{
  background:transparent!important;background-color:transparent!important;
  color:#aebdce!important;border:0!important;border-radius:0!important;
  border-bottom:2px solid transparent!important;box-shadow:none!important;
  padding-left:4px!important;padding-right:4px!important;
}}
[data-testid="stSegmentedControl"] button[aria-pressed="true"],
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] {{
  background:transparent!important;background-color:transparent!important;
  color:#66c5f4!important;border:0!important;
  border-bottom:2px solid #168FE0!important;box-shadow:none!important;font-weight:800!important;
}}
[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
[data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] * {{
  color:#66c5f4!important;
}}
[data-testid="stTextInput"] input:focus, [data-testid="stDateInput"] input:focus, [data-baseweb="select"]:focus-within {{border-color:var(--sv-ui-accent)!important;box-shadow:0 0 0 1px var(--sv-ui-accent)!important;}}

/* Date picker: override Streamlit/BaseWeb calendar's independent theme accent. */
[data-testid="stDateInput"] [data-baseweb="input"]:focus-within,
[data-testid="stDateInput"] [data-baseweb="input"] > div:focus-within,
[data-testid="stDateInput"]:focus-within [data-baseweb="input"] > div,
[data-baseweb="datepicker"]:focus-within [data-baseweb="input"] > div {{
  border-color:#168FE0!important;
  box-shadow:0 0 0 1px #168FE0!important;
}}
[data-testid="stDateInput"] input::selection,
[data-baseweb="datepicker"] input::selection {{
  background:#168FE0!important;
  color:#FFFFFF!important;
}}
[data-baseweb="calendar"],
[data-baseweb="datepicker"] [data-baseweb="calendar"],
[data-testid="stDateInput"] [data-baseweb="calendar"] {{
  --primary:#168FE0!important;
  --primary-color:#168FE0!important;
  --calendar-selected:#168FE0!important;
  color:#E9EFF7!important;
}}
/* Selected day / range endpoints. */
[data-baseweb="calendar"] [aria-selected="true"],
[data-baseweb="datepicker"] [aria-selected="true"],
[data-testid="stDateInput"] [aria-selected="true"],
[data-baseweb="calendar"] [data-selected="true"],
[data-baseweb="datepicker"] [data-selected="true"],
.react-datepicker__day--selected,
.react-datepicker__day--keyboard-selected,
.react-datepicker__month-text--selected,
.react-datepicker__quarter-text--selected {{
  background:#168FE0!important;
  background-color:#168FE0!important;
  color:#FFFFFF!important;
  border-color:#168FE0!important;
  border-radius:50%!important;
}}
/* Days between the start and end of a selected date range. */
[data-baseweb="calendar"] [data-in-range="true"],
[data-baseweb="calendar"] [aria-current="date"][aria-selected="false"],
[data-baseweb="datepicker"] [data-in-range="true"],
.react-datepicker__day--in-range,
.react-datepicker__day--in-selecting-range,
.react-datepicker__day--selecting-range-start,
.react-datepicker__day--selecting-range-end,
.react-datepicker__day--range-start,
.react-datepicker__day--range-end {{
  background:rgba(22,143,224,.22)!important;
  background-color:rgba(22,143,224,.22)!important;
  color:#DDEEFF!important;
  border-color:transparent!important;
  border-radius:0!important;
}}
.react-datepicker__day--range-start,
.react-datepicker__day--range-end,
.react-datepicker__day--selected {{
  background:#168FE0!important;
  background-color:#168FE0!important;
  color:#FFFFFF!important;
  border-radius:50%!important;
}}
/* Hover, keyboard focus and today marker inside the calendar. */
[data-baseweb="calendar"] [role="button"]:hover,
[data-baseweb="calendar"] button:hover,
.react-datepicker__day:hover,
[data-baseweb="calendar"] [data-focused="true"],
[data-baseweb="calendar"] [aria-current="date"] {{
  outline-color:#168FE0!important;
  border-color:#168FE0!important;
}}
[data-baseweb="calendar"] [aria-current="date"]:not([aria-selected="true"]),
.react-datepicker__day--today:not(.react-datepicker__day--selected) {{
  color:#66C5F4!important;
  box-shadow:inset 0 0 0 1px rgba(22,143,224,.65)!important;
}}
[data-baseweb="calendar"] [data-baseweb="button"]:focus,
[data-baseweb="calendar"] button:focus-visible,
.react-datepicker__day:focus-visible {{
  outline:2px solid #168FE0!important;
  outline-offset:1px!important;
}}
/* Native Streamlit tabs: transparent text tabs with a blue active underline. */
[data-testid="stTabs"] {{
  background:transparent!important;
}}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  display:flex!important;align-items:stretch!important;gap:22px!important;
  background:transparent!important;border:0!important;
  border-bottom:1px solid rgba(125,145,168,.26)!important;
  box-shadow:none!important;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  position:relative!important;display:inline-flex!important;align-items:center!important;
  justify-content:center!important;padding:0 4px!important;margin:0!important;
  min-height:40px!important;height:40px!important;
  background:transparent!important;color:#aebdce!important;
  border:0!important;border-radius:0!important;box-shadow:none!important;
  font-weight:650!important;white-space:nowrap!important;
}}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
  background:transparent!important;color:#66c5f4!important;
  border:0!important;box-shadow:inset 0 -2px 0 #168FE0!important;font-weight:800!important;
}}
/* Hide BaseWeb's own moving marker: the active tab label already draws the
   single blue underline. Keeping both produced a red/blue double indicator. */
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-baseweb="tab-list"] [data-baseweb="tab-highlight"],
[data-baseweb="tab-highlight"] {{
  display:none!important;
  opacity:0!important;
  height:0!important;
  background:transparent!important;
  border:0!important;
  box-shadow:none!important;
}}
[data-testid="stTabs"] [data-baseweb="tab-border"],
[data-baseweb="tab-list"] [data-baseweb="tab-border"] {{
  background:rgba(125,145,168,.26)!important;
  background-color:rgba(125,145,168,.26)!important;
}}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
[data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-baseweb="tab-list"] [role="tab"][aria-selected="true"] {{
  color:#66C5F4!important;
  background:transparent!important;
  border-bottom:2px solid #168FE0!important;
  box-shadow:inset 0 -2px 0 #168FE0!important;
  font-weight:800!important;
}}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] *,
[data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"] *,
[data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
[data-baseweb="tab-list"] [role="tab"][aria-selected="true"] * {{
  color:#66C5F4!important;
}}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {{
  background:transparent!important;color:#eaf6ff!important;
}}
[data-baseweb="tab"][aria-selected="true"],
[role="tab"][aria-selected="true"] {{
  color:#66C5F4!important;background:transparent!important;
}}
[data-testid="stMultiSelect"] [data-baseweb="tag"] {{background:#173d3b!important;border-color:#2b766e!important;color:#e6fbf7!important;}}
[data-testid="stMultiSelect"] [data-baseweb="tag"] span {{color:#e6fbf7!important;}}
.sv-sentiment {{display:inline-flex;align-items:center;padding:4px 9px;border-radius:20px;font-size:.66rem;font-weight:850;letter-spacing:.06em;text-transform:uppercase;border:1px solid transparent;}}
.sv-sentiment.positive {{color:#75dfb7;background:rgba(50,181,141,.13);border-color:rgba(50,181,141,.28);}}
.sv-sentiment.neutral {{color:#bac5d2;background:rgba(145,160,180,.12);border-color:rgba(145,160,180,.24);}}
.sv-sentiment.negative {{color:#f28b98;background:rgba(239,119,125,.13);border-color:rgba(239,119,125,.28);}}
.sv-financial-chart-card {{background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:12px;padding:8px 10px 2px;min-height:350px;}}
.sv-under-development {{background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:14px;padding:26px 24px;text-align:center;max-width:680px;margin:22px auto;}}
.sv-under-development .title {{font-size:1.05rem;font-weight:850;color:var(--sv-text);}}
.sv-under-development .note {{font-size:.78rem;color:var(--sv-muted);margin-top:7px;}}

hr {{ border-color:var(--sv-border); opacity:.85; }}
.sv-rec-label {{color:#91a0b4;font-size:11px;margin-top:8px;}}
.sv-rec-value {{color:#e9eff7;font-family:'DM Mono',monospace;font-size:18px;font-weight:700;margin-top:3px;}}
.sv-rec-small {{color:#e9eff7;font-size:13px;font-weight:650;margin-top:3px;}}
.sv-rec-track {{height:5px;background:#4b515c;border-radius:8px;margin:9px 0 6px;position:relative;}}
.sv-rec-track span {{display:none;}}
.sv-rec-foot {{color:#91a0b4;font-size:10px;margin-top:5px;line-height:1.5;}}
.sv-rec-return {{font-family:'DM Mono',monospace;font-size:clamp(1.75rem,3vw,2.35rem);font-weight:950;letter-spacing:-.055em;line-height:1;color:#fff;text-align:right;white-space:nowrap;}}
.sv-rec-return-label {{font-size:.62rem;color:#aebdca;font-weight:850;letter-spacing:.11em;text-transform:uppercase;text-align:right;margin-bottom:6px;}}
.sv-rec-meta {{font-size:.72rem;color:#b5c7d6;font-weight:650;margin-top:6px;}}
.sv-rec-panel-shell {{display:block!important;width:560px!important;max-width:100%!important;box-sizing:border-box;margin:0 0 14px 0!important;}}
.sv-intraday-panel-shell {{display:block!important;width:560px!important;max-width:calc(100vw - 36px)!important;box-sizing:border-box;margin:0 0 14px 0!important;}}
.sv-rec-details-shell {{display:block!important;width:560px!important;max-width:100%!important;box-sizing:border-box;margin:7px 0 14px 0!important;}}
.sv-rec-panel-title {{color:#39a9e8;font-weight:800;font-size:.95rem;margin:5px 0 10px;}}
.sv-rec-main-card {{box-sizing:border-box;width:100%;display:flex;align-items:center;justify-content:space-between;gap:18px;min-height:88px;padding:14px 16px;border-radius:11px;border-left:4px solid var(--sv-rec-accent);background:var(--sv-rec-bg);box-shadow:0 7px 18px rgba(0,0,0,.16);}}

/* Compact Risk View: same 560px footprint as the recommendation card. */
.sv-risk-summary-shell {{display:block!important;width:560px!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;margin:0 0 7px 0!important;padding:0!important;background:transparent!important;border:0!important;}}
.sv-risk-summary-card {{display:flex!important;box-sizing:border-box!important;width:100%!important;max-width:100%!important;min-width:0!important;min-height:92px!important;align-items:center!important;justify-content:space-between!important;gap:12px!important;padding:12px 16px!important;border:0!important;border-left:4px solid var(--sv-risk-summary-border,#27b9e6)!important;border-radius:11px!important;background:linear-gradient(110deg,var(--sv-risk-summary-bg-start,#102e3d) 0%,var(--sv-risk-summary-bg-end,#102a39) 100%)!important;box-shadow:0 7px 18px rgba(0,0,0,.16)!important;}}
.sv-risk-summary-left {{min-width:0!important;flex:1 1 auto!important;}}
.sv-risk-summary-eyebrow,.sv-risk-summary-label {{color:#a9c0ce!important;font-size:10px!important;letter-spacing:1.3px!important;font-weight:800!important;line-height:1.25!important;}}
.sv-risk-summary-eyebrow {{margin-bottom:6px!important;}}
.sv-risk-summary-headline {{color:var(--sv-risk-summary-accent)!important;font-size:23px!important;line-height:1.08!important;font-weight:900!important;}}
.sv-risk-summary-subline {{color:#c0d1dc!important;font-size:11px!important;line-height:1.35!important;margin-top:7px!important;overflow-wrap:anywhere!important;}}
.sv-risk-summary-right {{text-align:right!important;flex:0 0 auto!important;}}
.sv-risk-summary-label {{margin-bottom:3px!important;}}
.sv-risk-summary-score {{color:#fff!important;font-size:38px!important;line-height:1.05!important;font-weight:900!important;letter-spacing:-1.5px!important;white-space:nowrap!important;}}
.sv-risk-summary-ticker {{color:#91aebb!important;font-size:9px!important;margin-top:3px!important;}}

/* Fair-entry card: aligned to the top recommendation card and sized to the full two-card stack. */
.sv-fair-entry-shell {{display:block!important;box-sizing:border-box!important;width:160px!important;max-width:100%!important;min-width:0!important;margin:39px 0 10px 4px!important;padding:0!important;align-self:flex-start!important;flex:0 1 160px!important;}}
.sv-fair-entry-card {{position:relative!important;display:flex!important;flex-direction:column!important;align-items:flex-start!important;justify-content:flex-start!important;gap:0!important;box-sizing:border-box!important;width:100%!important;max-width:160px!important;min-width:0!important;height:208px!important;min-height:208px!important;max-height:208px!important;padding:14px 11px!important;border:1px solid rgba(137,164,188,.24)!important;border-left:3px solid #d7b86b!important;border-radius:13px!important;background:radial-gradient(circle at 100% 0%,rgba(215,184,107,.10),transparent 42%),linear-gradient(150deg,#1a2d3e 0%,#112331 100%)!important;box-shadow:0 8px 24px rgba(0,0,0,.18)!important;overflow:hidden!important;}}
.sv-fair-entry-eyebrow {{display:flex!important;align-items:center!important;gap:6px!important;color:#d9c58f!important;font-size:8px!important;font-weight:900!important;letter-spacing:1px!important;line-height:1.2!important;}}
.sv-fair-entry-eyebrow:before {{content:''!important;display:inline-block!important;width:6px!important;height:6px!important;flex:0 0 6px!important;border-radius:50%!important;background:#d7b86b!important;box-shadow:0 0 9px rgba(215,184,107,.6)!important;}}
.sv-fair-entry-title {{color:#aebdca!important;font-size:8px!important;font-weight:800!important;letter-spacing:.075em!important;line-height:1.25!important;margin-top:10px!important;text-transform:uppercase!important;}}
.sv-fair-entry-value {{color:#fff!important;font:900 20px/1.08 'DM Mono',monospace!important;letter-spacing:-.055em!important;white-space:nowrap!important;overflow:visible!important;margin-top:5px!important;font-variant-numeric:tabular-nums!important;}}
.sv-fair-entry-status {{display:inline-flex!important;align-items:center!important;max-width:100%!important;box-sizing:border-box!important;padding:5px 7px!important;border-radius:8px!important;font-size:10px!important;font-weight:900!important;letter-spacing:.01em!important;line-height:1.2!important;margin-top:10px!important;white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important;}}
.sv-fair-entry-status.good {{color:#73dfbf!important;background:rgba(51,190,150,.12)!important;border:1px solid rgba(51,190,150,.3)!important;}}
.sv-fair-entry-status.wait {{color:#f2ca79!important;background:rgba(223,174,76,.12)!important;border:1px solid rgba(223,174,76,.3)!important;}}
.sv-fair-entry-status.muted {{color:#bdc8d4!important;background:rgba(145,160,180,.12)!important;border:1px solid rgba(145,160,180,.22)!important;}}
@media (max-width:760px) {{.sv-fair-entry-shell {{width:100%!important;max-width:100%!important;min-width:0!important;margin:12px 0 14px 0!important;flex:1 1 auto!important;}}.sv-fair-entry-card {{width:100%!important;max-width:100%!important;min-width:0!important;height:158px!important;min-height:158px!important;max-height:158px!important;padding:13px 14px!important;}}.sv-fair-entry-value {{font-size:23px!important;}}.sv-fair-entry-status {{font-size:10px!important;}}}}

.sv-rec-main-left {{display:flex;align-items:center;gap:12px;min-width:0;}}
.sv-rec-symbol {{width:36px;height:36px;flex:0 0 36px;border-radius:50%;background:#07131c;display:flex;align-items:center;justify-content:center;color:var(--sv-rec-accent);font-size:22px;font-weight:800;}}
.sv-rec-action {{font-size:25px;font-weight:900;color:var(--sv-rec-accent);line-height:1.12;}}
.sv-rec-return-box {{flex:0 0 auto;min-width:112px;}}
.sv-rec-price-row {{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:9px;}}
.sv-rec-price-box:last-child {{text-align:right;}}
.sv-rec-foot {{color:#91a0b4;font-size:10px;margin-top:6px;line-height:1.5;}}
.sv-rec-divider {{border:0;border-top:1px solid #2c394b;margin:10px 0 9px;}}
.sv-intraday-panel-shell {{padding:0;}}
.sv-intraday-panel-shell .sv-trade-signal,.sv-intraday-panel-shell .sv-trade-grid {{display:flex;box-sizing:border-box;width:100%;max-width:100%;}}
.sv-intraday-panel-shell .sv-trade-level {{box-sizing:border-box;width:100%;max-width:100%;}}
@media (max-width:560px) {{.sv-rec-main-card {{gap:10px;padding:12px;}}.sv-rec-symbol {{width:30px;height:30px;flex-basis:30px;}}.sv-rec-action {{font-size:21px;}}.sv-rec-return {{font-size:1.65rem;}}.sv-rec-price-row {{gap:10px;}}}}

.sv-trade-signal {{display:flex;flex-direction:column;justify-content:flex-start;align-items:stretch;gap:8px;padding:14px 16px;border:1px solid var(--sv-border);border-left:4px solid var(--sv-trade-accent);border-radius:13px;background:linear-gradient(120deg,rgba(27,43,59,.98),rgba(17,26,38,.98));margin:4px 0 12px;}}
.sv-trade-signal > div:last-child {{text-align:left!important;}}
.sv-trade-signal.buy {{background:linear-gradient(115deg,rgba(24,75,65,.62),rgba(17,26,38,.98));}}
.sv-trade-signal.sell {{background:linear-gradient(115deg,rgba(83,39,51,.62),rgba(17,26,38,.98));}}
.sv-trade-signal.wait {{background:linear-gradient(115deg,rgba(62,72,86,.46),rgba(17,26,38,.98));}}
.sv-trade-signal.watch {{background:linear-gradient(115deg,rgba(92,72,35,.50),rgba(17,26,38,.98));}}
.sv-trade-validation {{font-size:.62rem;color:#91a0b4;line-height:1.35;margin-top:2px;}}
.sv-trade-eyebrow {{font-size:.62rem;letter-spacing:.12em;font-weight:850;color:#9eacbd;text-transform:uppercase;}}
.sv-trade-action {{font-size:1.28rem;font-weight:950;letter-spacing:.02em;color:var(--sv-trade-accent);line-height:1.2;margin-top:3px;}}
.sv-trade-reason {{font-size:.72rem;color:#c0cad6;margin-top:4px;}}
.sv-trade-move {{font-family:'DM Mono',monospace;font-size:1.5rem;font-weight:900;color:var(--sv-trade-accent);white-space:nowrap;text-align:left;margin-top:3px;}}
.sv-trade-grid {{display:flex;flex-direction:column;gap:9px;margin:0 0 7px;width:100%;}}
.sv-trade-level {{display:flex;justify-content:space-between;align-items:center;gap:14px;width:100%;box-sizing:border-box;background:linear-gradient(145deg,#1b2735,#131c28);border:1px solid #35465a;border-radius:11px;padding:11px 14px;min-height:62px;}}
.sv-trade-level.entry {{border-top:3px solid #54b9ed;}}
.sv-trade-level.target {{border-top:3px solid #35c69a;}}
.sv-trade-level.stop {{border-top:3px solid #ef777d;}}
.sv-trade-level-label {{font-size:.63rem;font-weight:850;letter-spacing:.10em;text-transform:uppercase;color:#9eafc2;}}
.sv-trade-level-value {{font:850 1.12rem 'DM Mono',monospace;color:#f0f5fb;margin:0;text-align:right;}}
.sv-trade-note {{font-size:.68rem;color:#95a4b8;margin-top:6px;line-height:1.45;}}
.sv-risk-metric-grid {{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:10px 0 17px;}}
.sv-risk-metric-card {{position:relative;overflow:visible;min-height:112px;padding:14px 15px 13px;border-radius:13px;border:1px solid #344153;border-left:3px solid var(--sv-risk-accent);background:linear-gradient(140deg,rgba(35,49,66,.96),rgba(18,26,38,.98));box-shadow:0 7px 18px rgba(0,0,0,.16);}}
.sv-risk-metric-card:has(.sv-risk-info-wrap[open]) {{z-index:30;}}

.sv-risk-card-top {{display:grid;grid-template-columns:minmax(0,1fr) 18px;align-items:start;gap:8px;position:relative;z-index:35;}}
.sv-risk-card-label {{font-size:.63rem;color:#a8b6c7;font-weight:850;letter-spacing:.085em;text-transform:uppercase;line-height:1.35;}}
.sv-risk-info-wrap {{position:relative;display:inline-flex;align-items:center;justify-content:center;grid-column:2;grid-row:1;justify-self:end;width:18px;height:20px;outline:none;cursor:help;z-index:45;}}
.sv-risk-info-icon {{display:inline-block;color:#9fb5cc;font:900 14px/1 Arial,sans-serif;text-align:center;transition:color .15s ease,transform .15s ease;}}
.sv-risk-info-wrap:hover .sv-risk-info-icon,.sv-risk-info-wrap:focus .sv-risk-info-icon {{color:#62c6ef;transform:scale(1.12);}}
.sv-risk-tooltip {{display:none;position:absolute;right:0;top:calc(100% + 82px);z-index:1200;box-sizing:border-box;width:230px;max-width:min(230px,calc(100vw - 34px));min-width:min(190px,calc(100vw - 34px));padding:10px 12px;border-radius:9px;border:1px solid #52677e;background:#101c2a;color:#e1eaf3;font-size:.72rem;font-weight:550;line-height:1.48;white-space:normal;overflow-wrap:break-word;word-break:normal;text-transform:none;letter-spacing:normal;text-align:left;box-shadow:0 10px 28px rgba(0,0,0,.42);pointer-events:none;}}
.sv-risk-info-wrap:hover .sv-risk-tooltip,.sv-risk-info-wrap:focus .sv-risk-tooltip,.sv-risk-info-wrap:focus-within .sv-risk-tooltip {{display:block;}}\n.sv-risk-info-wrap:hover,.sv-risk-info-wrap:focus {{z-index:1300;}}
.sv-risk-metric-card:hover {{z-index:70;}}
.sv-risk-card-value {{position:relative;z-index:1;font:850 1.48rem 'DM Mono',monospace;letter-spacing:-.035em;color:var(--sv-risk-accent);margin-top:12px;line-height:1.1;font-variant-numeric:tabular-nums;}}
.sv-risk-card-unit {{position:relative;z-index:1;font-size:.65rem;color:#8293a8;margin-top:6px;}}
@media (max-width:560px) {{.sv-trade-signal {{align-items:stretch;}}.sv-trade-move {{font-size:1.25rem;}}.sv-trade-grid {{display:flex;flex-direction:column;}}.sv-trade-level {{width:100%;}}.sv-risk-metric-grid {{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}}.sv-risk-metric-card {{padding:11px 12px;min-height:102px;}}.sv-risk-card-value {{font-size:1.22rem;}}}}
.sv-range-label {{color:var(--sv-muted);font-size:10px;margin:4px 0 2px;}}
.sv-range-track {{height:5px;background:#4b515c;border-radius:8px;margin:7px 0 14px;position:relative;width:100%;box-sizing:border-box;}}
.sv-range-marker {{position:absolute;top:50%;width:0;height:0;border-left:6px solid transparent;border-right:6px solid transparent;border-bottom:10px solid #ef777d;transform:translate(-50%,-80%);}}
.sv-watch-row {{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center;padding:10px 8px;border-bottom:1px solid var(--sv-border);}}
.sv-watch-symbol {{font-size:13px;font-weight:750;color:var(--sv-text);}}
.sv-watch-exchange {{font-size:10px;color:var(--sv-muted);margin-top:3px;}}
.sv-watch-price {{font-family:'DM Mono',monospace;font-weight:700;text-align:right;font-size:13px;}}
.sv-watch-change {{font-family:'DM Mono',monospace;text-align:right;font-size:11px;margin-top:3px;}}
.sv-watchlist-heading {{font-size:1.05rem;font-weight:850;letter-spacing:-.02em;color:var(--sv-text);margin:8px 0 3px;}}
.sv-watchlist-meta {{font-size:.68rem;color:var(--sv-muted);margin:0 0 12px;}}
.sv-watchlist-empty {{padding:19px 16px;border:1px dashed #3a4b60;border-radius:13px;background:linear-gradient(140deg,#172333,#121a26);color:#c0cad6;font-size:.9rem;margin:12px 0;}}
.sv-watch-quote {{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center;padding:16px 12px;border-bottom:1px solid rgba(140,158,180,.18);min-height:84px;}}
.sv-watch-quote-main {{font-size:.98rem;font-weight:700;color:var(--sv-text);line-height:1.25;overflow-wrap:anywhere;}}
.sv-watch-quote-exchange {{font-size:.72rem;color:#8492a5;margin-top:7px;letter-spacing:.015em;}}
.sv-watch-quote-price {{font:700 1rem 'DM Mono',monospace;color:var(--sv-text);text-align:right;white-space:nowrap;}}
.sv-watch-quote-change {{font:600 .78rem 'DM Mono',monospace;text-align:right;margin-top:7px;white-space:nowrap;}}
.sv-watch-chip-note {{font-size:.67rem;color:var(--sv-muted);margin:1px 0 8px;}}
.sv-watch-manager-title {{font-size:1.3rem;font-weight:850;letter-spacing:-.035em;margin:8px 0 4px;color:var(--sv-text);}}
.sv-watch-search-title {{font-size:1.22rem;font-weight:820;letter-spacing:-.025em;color:#eef4fb;margin:4px 0 14px;}}
.sv-watch-search-subtitle {{font-size:.69rem;color:#8795a8;margin:-8px 0 11px;}}
.sv-watch-search-row {{display:grid;grid-template-columns:42px minmax(0,1fr) 42px;gap:10px;align-items:center;min-height:76px;padding:10px 2px;border-bottom:1px solid rgba(140,158,180,.18);}}
.sv-watch-search-kind {{width:39px;height:39px;border-radius:50%;background:#1a2735;display:flex;align-items:center;justify-content:center;color:#91a6bb;font-size:19px;}}
.sv-watch-search-name {{font-size:.91rem;font-weight:650;color:#edf3fa;line-height:1.35;}}
div[class*="st-key-sv_watch_search_open_"] button {{width:100%!important;min-height:32px!important;height:auto!important;padding:0!important;justify-content:flex-start!important;text-align:left!important;background:transparent!important;border:0!important;box-shadow:none!important;color:#edf3fa!important;font-size:.91rem!important;font-weight:650!important;white-space:normal!important;line-height:1.35!important;}}
div[class*="st-key-sv_watch_search_open_"] button:hover {{color:#22b3ef!important;background:transparent!important;}}

.sv-watch-search-meta {{font-size:.73rem;color:#8491a4;margin-top:5px;letter-spacing:.015em;}}
div[class*="st-key-sv_watch_search_bookmark_"] button {{position:relative!important;height:40px!important;min-height:40px!important;width:40px!important;min-width:40px!important;padding:0!important;background:transparent!important;border:0!important;color:transparent!important;font-size:0!important;box-shadow:none!important;}}
div[class*="st-key-sv_watch_search_bookmark_"] button::before {{content:"";position:absolute;left:13px;top:9px;width:15px;height:20px;background:#8d9bad;clip-path:polygon(0 0,100% 0,100% 100%,50% 74%,0 100%);}}
div[class*="st-key-sv_watch_search_bookmark_"] button::after {{content:"";position:absolute;left:15px;top:11px;width:11px;height:15px;background:#111923;clip-path:polygon(0 0,100% 0,100% 100%,50% 74%,0 100%);}}
div[class*="st-key-sv_watch_search_bookmark_saved_"] button::before {{background:#16a8ed;}}
div[class*="st-key-sv_watch_search_bookmark_saved_"] button::after {{display:none;}}
div[class*="st-key-sv_watch_search_bookmark_"] button:hover::before {{background:#35baf3;}}
div[class*='st-key-sv_watch_search_back_container'] button {{height:44px!important;min-height:44px!important;width:44px!important;min-width:44px!important;padding:0!important;background:transparent!important;border:0!important;color:#149fe2!important;font-size:27px!important;}}
div[class*='st-key-sv_watch_search_input'] input {{min-height:52px!important;border-radius:13px!important;background:#222a33!important;border:1px solid #455366!important;font-size:1rem!important;padding-left:14px!important;}}
.sv-watch-search-section {{font-size:1rem;font-weight:780;color:#e8eef6;margin:17px 0 5px;}}
div[class*='st-key-sv_watch_search_clear_container'] button {{background:transparent!important;border:0!important;color:#16a8ed!important;box-shadow:none!important;min-height:36px!important;padding:0 3px!important;}}
.sv-watch-search-empty {{padding:24px 14px;color:#9aa7b7;background:#141e2a;border-radius:12px;text-align:center;margin:12px 0;}}
div[class*='st-key-sv_watch_search_openbar'] button {{min-height:48px!important;height:48px!important;border-radius:14px!important;text-align:left!important;justify-content:flex-start!important;background:#171f2b!important;border:1px solid #3a485a!important;color:#9eaabc!important;font-weight:550!important;padding-left:15px!important;}}
.sv-watch-search-category-icon {{font-size:20px;color:#7f90a5;}}
.sv-watch-picker-root {{display:flex;flex-direction:column;min-height:0!important;gap:5px!important;}}
.sv-watch-picker-title {{font-size:1.12rem;font-weight:850;color:#159fe0;letter-spacing:-.02em;}}
.sv-watch-picker-count {{display:inline-flex;align-items:center;padding:2px 6px;border-radius:6px;background:rgba(48,190,151,.18);color:#50d2ad;font:700 .68rem 'DM Mono',monospace;white-space:nowrap;}}
.sv-watch-picker-count.full {{background:rgba(21,143,224,.17);color:#72B7FF;}}
.sv-watch-picker-name {{font-size:.86rem;font-weight:600;color:#e9eff6;line-height:1.25;}}
div[class*="st-key-sv_watchlist_picker_row_"] {{padding:5px 0!important;border-bottom:1px solid rgba(140,158,180,.16)!important;}}
div[class*="st-key-sv_watchlist_picker_list"] {{max-height:min(43vh,330px)!important;overflow-y:auto!important;overflow-x:hidden!important;overscroll-behavior:contain!important;scrollbar-width:thin!important;scrollbar-color:#46566b transparent!important;padding-right:5px!important;}}
div[class*="st-key-sv_watchlist_picker_list"] [data-testid="stVerticalBlock"] {{max-height:none!important;overflow:visible!important;gap:0!important;}}
div[class*="st-key-sv_watchlist_picker_"] [data-testid="stCheckbox"] {{width:100%;}}
div[class*="st-key-sv_watchlist_picker_"] [data-testid="stCheckbox"] label {{width:100%;display:flex;align-items:center;justify-content:center;}}
div[class*="st-key-sv_watchlist_picker_"] [data-testid="stCheckbox"] label p {{display:none!important;}}
div[class*="st-key-sv_watchlist_picker_"] [data-testid="stCheckbox"] input {{width:18px!important;height:18px!important;}}
div[class*="st-key-sv_watchlist_picker_close"] button {{border:0!important;background:transparent!important;color:#e7edf5!important;font-size:1.45rem!important;padding:0!important;min-height:32px!important;height:32px!important;}}
div[class*="st-key-sv_stock_header_bookmark"] button {{position:relative!important;display:inline-flex!important;align-items:center!important;justify-content:center!important;width:40px!important;min-width:40px!important;max-width:40px!important;height:38px!important;min-height:38px!important;max-height:38px!important;padding:0!important;overflow:hidden!important;white-space:nowrap!important;border:1px solid var(--sv-border)!important;border-radius:9px!important;background:transparent!important;color:transparent!important;font-size:0!important;line-height:0!important;box-shadow:none!important;}}
div[class*="st-key-sv_stock_header_bookmark"] button p,
div[class*="st-key-sv_stock_header_bookmark"] button span,
div[class*="st-key-sv_stock_header_bookmark"] button [data-testid="stMarkdownContainer"] {{display:none!important;}}
div[class*="st-key-sv_stock_header_bookmark"] button::before {{content:"";position:absolute;left:13px;top:8px;width:13px;height:19px;background:#8d9bad;clip-path:polygon(0 0,100% 0,100% 100%,50% 75%,0 100%);}}
div[class*="st-key-sv_stock_header_bookmark_saved"] button {{border-color:#168FE0!important;background:rgba(22,143,224,.09)!important;}}
div[class*="st-key-sv_stock_header_bookmark_saved"] button::before {{background:#168FE0;}}
div[class*="st-key-sv_stock_header_bookmark"] button:hover {{border-color:#168FE0!important;}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) {{width:min(440px,calc(100vw - 32px))!important;max-width:min(440px,calc(100vw - 32px))!important;max-height:min(76dvh,570px)!important;min-height:0!important;height:auto!important;overflow:hidden!important;border-radius:16px!important;}}
/* Keep one close button: hide Streamlit's extra dialog header/close chrome for this picker. */
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogHeader"],
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogCloseButton"],
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) button[aria-label="Close"] {{
  display:none!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogBody"] {{overflow:hidden!important;padding:14px 16px 12px!important;}}
@media(max-width:680px) {{
 div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) {{position:fixed!important;left:50%!important;right:auto!important;top:50%!important;bottom:auto!important;transform:translate(-50%,-50%)!important;width:calc(100vw - 24px)!important;max-width:440px!important;height:auto!important;max-height:min(72dvh,540px)!important;min-height:0!important;margin:0!important;border-radius:16px!important;padding-bottom:env(safe-area-inset-bottom)!important;}}
 div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogBody"] {{padding:12px 13px 10px!important;}}
 div[class*="st-key-sv_watchlist_picker_list"] {{max-height:min(38dvh,280px)!important;}}
}}

@media(max-width:680px) {{
 .sv-watch-search-row {{grid-template-columns:40px minmax(0,1fr) 40px;gap:9px;}}
 .sv-watch-search-name {{font-size:.9rem;}}\n div[class*='st-key-sv_watch_search_open_'] button {{font-size:.9rem!important;}}
 .sv-watch-search-input input {{min-height:54px!important;}}
}}
.sv-watch-manager-row {{display:flex;align-items:center;gap:10px;box-sizing:border-box;min-height:62px;height:62px;padding:0 8px;border-bottom:1px solid rgba(140,158,180,.18);}}
.sv-watch-manager-name {{font-size:.9rem;font-weight:700;color:var(--sv-text);min-width:0;overflow-wrap:anywhere;}}
.sv-watch-manager-sub {{font-size:.68rem;color:var(--sv-muted);margin-top:3px;}}
.sv-watch-edit-note {{font-size:.68rem;color:var(--sv-muted);margin:4px 0 10px;}}
.sv-watch-edit-row {{display:flex;align-items:center;gap:10px;padding:13px 8px;border-bottom:1px solid rgba(140,158,180,.18);}}
.sv-watch-edit-symbol {{font-size:.96rem;font-weight:650;color:var(--sv-text);}}
.sv-watch-edit-exchange {{font-size:.74rem;color:#8592a4;margin-top:6px;}}
.sv-watch-tool-btn button {{min-height:2.55rem!important;min-width:2.55rem!important;border-radius:12px!important;padding:0 .55rem!important;font-weight:800!important;}}
.sv-watch-toolbar {{display:grid;grid-template-columns:minmax(0,1fr) 48px 48px;gap:9px;align-items:center;margin:8px 0 13px;}}
.sv-watch-toolbar button {{height:46px!important;min-height:46px!important;border-radius:13px!important;}}

/* Watchlist navigation is rendered by stockvision_watchlist_tabs_v2. */
div[class*="st-key-sv_watch_manager_item_"] {{padding:0 8px!important;border-bottom:1px solid rgba(140,158,180,.18)!important;}}
div[class*="st-key-sv_watch_manager_item_"] [data-testid="stMarkdownContainer"] p {{margin:0!important;}}
div[class*="st-key-sv_watch_manager_delete_button_"] button {{height:40px!important;min-height:40px!important;width:40px!important;min-width:40px!important;
 border-radius:50%!important;background:#168FE0!important;border:0!important;color:#061523!important;
 font-size:22px!important;font-weight:850!important;line-height:1!important;padding:0!important;}}
div[class*="st-key-sv_watch_manager_delete_button_"] button:hover {{background:#35A9E8!important;color:#061523!important;}}

.sv-watchlist-meta {{font-size:.68rem;color:#8291a4;margin:2px 0 9px;}}
.sv-watch-quote {{padding:15px 8px;min-height:84px;}}
.sv-watch-quote-main {{display:flex;align-items:center;flex-wrap:wrap;gap:6px;font-size:.97rem;font-weight:750;}}
.sv-watch-badge {{display:inline-flex;align-items:center;padding:2px 6px;border-radius:5px;background:#554c2c;color:#f4dfa0;font-size:.63rem;font-weight:850;letter-spacing:.025em;line-height:1.5;}}
.sv-watch-quote-exchange {{font-size:.75rem;color:#7f8b9c;margin-top:7px;}}
.sv-watch-quote-price {{font-size:1rem;font-weight:700;}}
.sv-watch-quote-change {{font-size:.78rem;font-weight:650;}}
.sv-watch-page-title {{font-size:1.28rem;font-weight:850;letter-spacing:-.035em;color:var(--sv-text);margin:2px 0 13px;}}
.sv-watch-screen-header {{display:flex;align-items:center;gap:13px;margin:4px 0 20px;}}
.sv-watch-screen-header button {{width:42px!important;height:42px!important;min-height:42px!important;border-radius:50%!important;}}
.sv-watch-screen-title {{font-size:1.25rem;font-weight:800;color:var(--sv-text);letter-spacing:-.025em;}}
.sv-watch-list-namebar {{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:13px 4px 16px;border-bottom:1px solid rgba(140,158,180,.20);margin-bottom:8px;}}
.sv-watch-list-name {{font-size:1.05rem;font-weight:650;color:var(--sv-text);}}
.sv-watch-list-namebar button {{height:40px!important;min-height:40px!important;width:42px!important;min-width:42px!important;border-radius:11px!important;}}
.sv-watch-delete-column button {{height:42px!important;min-height:42px!important;width:42px!important;min-width:42px!important;margin:8px auto!important;padding:0!important;border-radius:50%!important;background:#168FE0!important;border:0!important;color:#061523!important;font-size:22px!important;font-weight:850!important;}}
div[class*="st-key-sv_watch_manager_delete_"] button,div[class*="st-key-sv_watch_manager_delete_fallback_"] button {{height:40px!important;min-height:40px!important;width:40px!important;min-width:40px!important;margin:0 auto!important;padding:0!important;border-radius:50%!important;background:#168FE0!important;border:0!important;color:#061523!important;font-size:22px!important;font-weight:850!important;line-height:1!important;}}
div[class*="st-key-sv_watch_manager_delete_"] button:hover,div[class*="st-key-sv_watch_manager_delete_fallback_"] button:hover {{background:#35A9E8!important;color:#061523!important;}}
div[class*="st-key-sv_watch_manager_delete_column"] > [data-testid="stVerticalBlock"] {{display:flex!important;flex-direction:column!important;gap:0!important;padding:0!important;margin:0!important;}}
div[class*="st-key-sv_watch_manager_delete_"]:not([class*="column"]) {{display:flex!important;align-items:center!important;justify-content:center!important;height:70px!important;min-height:70px!important;max-height:70px!important;box-sizing:border-box!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_manager_delete_"]:not([class*="column"]) > [data-testid="stVerticalBlock"] {{display:flex!important;align-items:center!important;justify-content:center!important;gap:0!important;height:70px!important;min-height:70px!important;max-height:70px!important;padding:0!important;margin:0!important;}}
div[class*="st-key-sv_watch_manager_delete_"]:not([class*="column"]) [data-testid="stButton"] {{width:40px!important;height:40px!important;min-height:40px!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_manager_delete_fallback_"] {{height:62px!important;min-height:62px!important;display:flex!important;align-items:center!important;justify-content:center!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_manager_delete_fallback_"] [data-testid="stButton"] {{margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_edit_remove_"] {{display:flex!important;align-items:center!important;justify-content:center!important;box-sizing:border-box!important;width:100%!important;height:70px!important;min-height:70px!important;max-height:70px!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_edit_remove_"] > [data-testid="stVerticalBlock"] {{display:flex!important;align-items:center!important;justify-content:center!important;gap:0!important;width:100%!important;height:70px!important;min-height:70px!important;max-height:70px!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_edit_remove_"] [data-testid="stButton"] {{display:flex!important;align-items:center!important;justify-content:center!important;width:40px!important;height:40px!important;margin:0!important;padding:0!important;}}
div[class*="st-key-sv_watch_edit_remove_"] button {{display:flex!important;align-items:center!important;justify-content:center!important;width:40px!important;height:40px!important;min-height:40px!important;margin:0!important;padding:0!important;}}
.sv-watch-delete-column button:hover {{background:#35A9E8!important;color:#061523!important;}}
.sv-watch-sort-note {{font-size:.69rem;color:#8391a4;margin:4px 0 11px;}}
.sv-watch-new-list-row {{display:flex;align-items:center;gap:10px;padding:15px 6px;margin-top:10px;color:#9aa8b8;font-weight:700;}}
.sv-watch-new-list-row button {{border:0!important;background:transparent!important;color:#93a3b6!important;min-height:44px!important;padding:0 8px!important;}}
.sv-watch-edit-save button {{position:sticky!important;bottom:8px!important;width:100%!important;min-height:54px!important;border-radius:18px!important;font-size:1rem!important;font-weight:850!important;box-shadow:0 -5px 20px rgba(6,10,17,.38)!important;}}
.sv-watch-remove-selected button {{background:#168FE0!important;color:#061523!important;border:0!important;}}
div[class*="st-key-sv_watch_stock_open"] button {{width:auto!important;min-height:unset!important;padding:0!important;border:0!important;background:transparent!important;color:#e9eff7!important;font-size:.97rem!important;font-weight:750!important;justify-content:flex-start!important;text-align:left!important;box-shadow:none!important;}}
div[class*="st-key-sv_watch_stock_open"] button:hover {{color:#59c6f4!important;background:transparent!important;}}
div[class*="st-key-sv_watch_stock_open"] button p {{font-weight:750!important;}}
div[class*="st-key-sv_watch_manage_open"] button {{border-radius:12px!important;}}
div[class*="st-key-sv_watch_filter_button"] button {{border-radius:12px!important;}}
div[class*="st-key-sv_watch_edit_open"] button {{border-radius:12px!important;}}
div[data-testid="stDialog"] [role="dialog"] {{border:1px solid #34465b!important;border-radius:20px!important;background:#111923!important;}}
div[data-testid="stDialog"] [role="dialog"] h2 {{font-size:1.2rem!important;}}
@media(max-width:680px) {{
 .sv-watch-toolbar {{grid-template-columns:minmax(0,1fr) 44px 44px;gap:7px;}}
 .sv-watch-quote {{padding:14px 4px;min-height:82px;}}
 .sv-watch-quote-main {{font-size:.94rem;}}
 .sv-watch-quote-price {{font-size:.95rem;}}
 .sv-watch-quote-change {{font-size:.72rem;}}
 .sv-watch-page-title {{font-size:1.2rem;}}
 .sv-watch-screen-title {{font-size:1.15rem;}}
 .sv-watch-delete-column button {{height:40px!important;min-height:40px!important;width:40px!important;min-width:40px!important;}}
 div[class*="st-key-sv_watch_edit_save"] {{position:sticky!important;bottom:5px!important;z-index:80!important;background:linear-gradient(180deg,rgba(9,13,21,0),rgba(9,13,21,.96) 22%)!important;padding:9px 0 3px!important;}}
div[class*="st-key-sv_watch_edit_save"] button {{width:100%!important;min-height:54px!important;border-radius:18px!important;font-size:1rem!important;font-weight:850!important;box-shadow:0 -5px 20px rgba(6,10,17,.38)!important;}}
div[class*="st-key-sv_watch_manage_new_form"] {{border-top:1px solid rgba(140,158,180,.20)!important;padding-top:12px!important;margin-top:12px!important;}}
 div[data-testid="stDialog"] [role="dialog"] {{position:fixed!important;left:0!important;right:0!important;top:auto!important;bottom:0!important;transform:none!important;width:100vw!important;max-width:100vw!important;margin:0!important;border-radius:22px 22px 0 0!important;max-height:82vh!important;overflow-y:auto!important;}}
}}
div[class*="st-key-sv_watch_add_query"] input {{min-height:2.9rem!important;border-radius:14px!important;background:#141c28!important;border-color:#3a485a!important;}}
div[class*="st-key-sv_watchlist_filters"] button,div[class*="st-key-sv_watchlist_edit_toggle"] button {{min-height:2.9rem!important;min-width:2.9rem!important;border-radius:13px!important;}}
div[data-testid="stDialog"] [role="dialog"] {{border:1px solid #34465b!important;border-radius:20px!important;background:#111923!important;}}
div[data-testid="stDialog"] [role="dialog"] h2 {{font-size:1.2rem!important;}}
/* STOCKVISION mobile filter bottom sheet */
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) {{
  position:fixed!important;
  left:50%!important;
  right:auto!important;
  top:auto!important;
  bottom:0!important;
  transform:translateX(-50%)!important;
  width: min(720px, 100vw)!important;
  max-width:100vw!important;
  max-height: min(84vh, 680px)!important;
  margin:0!important;
  padding:0!important;
  overflow:hidden!important;
  border:1px solid rgba(72,89,111,.42)!important;
  border-bottom:0!important;
  border-radius:24px 24px 0 0!important;
  background:#0e1119!important;
  box-shadow:0 -12px 38px rgba(0,0,0,.42)!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) h2 {{
  display:none!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) [data-testid="stDialogHeader"] {{
  display:none!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) [data-testid="stDialogBody"] {{
  padding:0!important;
  margin:0!important;
  overflow:hidden!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) > div {{
  padding:0!important;
  margin:0!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) div[class*="st-key-sv_watch_filter_sheet_mount"] {{
  width:100%!important;
  padding:0!important;
  margin:0!important;
  gap:0!important;
  background:#0e1119!important;
}}
div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) iframe {{
  display:block!important;
  width:100%!important;
  border:0!important;
  background:transparent!important;
}}
@media(max-width:760px) {{
  div[data-testid="stDialog"] [role="dialog"]:has(div[class*="st-key-sv_watch_filter_sheet_mount"]) {{
    position:fixed!important;
    left:0!important;
    right:0!important;
    top:auto!important;
    bottom:0!important;
    transform:none!important;
    width:100vw!important;
    max-width:100vw!important;
    max-height:84vh!important;
    margin:0!important;
    border-left:0!important;
    border-right:0!important;
    border-bottom:0!important;
    border-radius:24px 24px 0 0!important;
    padding-bottom:env(safe-area-inset-bottom)!important;
  }}
}}
.sv-search-top {{margin-bottom:12px;}}
.sv-market-index-title {{font-size:1.9rem;font-weight:800;letter-spacing:-.045em;color:var(--sv-text);line-height:1.15;padding-top:2px;}}
.sv-market-index-heading {{font-size:1.02rem;font-weight:800;color:var(--sv-text);margin:14px 0 8px;}}
.sv-index-name {{font-size:1rem;font-weight:600;color:var(--sv-text);padding-top:8px;}}
.sv-index-quote {{text-align:right;font-family:'DM Mono',monospace;font-size:1.02rem;font-weight:600;color:var(--sv-text);padding-top:2px;}}
.sv-index-change {{text-align:right;font-family:'DM Mono',monospace;font-size:.82rem;margin-top:5px;}}
.sv-index-change.negative {{color:#E36A80;}}
.sv-index-change.positive {{color:#32B58D;}}
.sv-index-change.neutral {{color:var(--sv-muted);}}
.sv-index-divider {{height:1px;background:var(--sv-border);margin:10px 0 8px;width:100%;}}
div[class*="st-key-sv_market_region_"] button {{width:100%;min-height:3rem;border:0!important;border-radius:0!important;background:transparent!important;color:#9aa5b4!important;font-size:1rem!important;font-weight:700!important;border-bottom:2px solid transparent!important;}}
div[class*="st-key-sv_market_region_"] button[kind="primary"] {{color:#159fe0!important;border-bottom-color:#159fe0!important;box-shadow:none!important;}}
div[class*="st-key-sv_market_filter_"] button {{min-height:2.25rem;border-radius:24px!important;border:1px solid #148fca!important;background:transparent!important;color:var(--sv-text)!important;font-size:.84rem!important;font-weight:650!important;}}
div[class*="st-key-sv_market_filter_"] button[kind="primary"] {{background:#079fe3!important;border-color:#079fe3!important;color:#fff!important;}}
div[class*="st-key-sv_market_index_back"] button {{min-height:2.5rem;border:0!important;background:transparent!important;font-size:1.5rem!important;padding:0 .25rem!important;}}
div[class*="st-key-sv_market_pin_row_"] button {{min-height:2.15rem!important;min-width:2.15rem!important;width:2.15rem!important;padding:0!important;border-radius:8px!important;background:transparent!important;border:1px solid var(--sv-border)!important;color:var(--sv-muted)!important;}}
div[class*="st-key-sv_market_pin_row_"] button[kind="primary"] {{color:#3AC8A5!important;border-color:#3AC8A5!important;background:rgba(58,200,165,.10)!important;}}
div[class*="st-key-sv_market_pin_row_"] button p {{font-size:0!important;}}
div[class*="st-key-sv_market_pin_row_"] button span[aria-hidden="true"] {{font-size:1.1rem!important;}}
div[class*="st-key-sv_market_index_search"] input {{min-height:3rem!important;border-radius:22px!important;padding-left:15px!important;font-size:1rem!important;}}
div[class*="st-key-sv_market_pin_move_"] button,div[class*="st-key-sv_market_pin_remove_"] button {{min-height:1.9rem;padding:0 .35rem!important;}}


.sv-compare-heading {{margin-bottom:8px;}}
.sv-market-ticker-fixed .sv-ticker-item {{min-width:245px;}}

.sv-forecast-kpi {{background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:12px;padding:13px 15px;min-height:88px;box-sizing:border-box;}}
.sv-forecast-kpi-label {{font-size:.68rem;color:var(--sv-muted);font-weight:750;letter-spacing:.035em;text-transform:uppercase;}}
.sv-forecast-kpi-value {{font-family:'DM Mono',monospace;font-size:1.38rem;color:var(--sv-text);font-weight:800;line-height:1.25;margin-top:8px;}}
.sv-forecast-kpi-note {{font-size:.72rem;color:var(--sv-muted);margin-top:5px;line-height:1.45;}}
.sv-forecast-section-label {{font-size:.7rem;color:var(--sv-muted);font-weight:800;letter-spacing:.08em;text-transform:uppercase;}}
.sv-forecast-target-value {{font-family:'DM Mono',monospace;font-size:1.5rem;font-weight:850;color:var(--sv-text);line-height:1.25;margin:8px 0 5px;}}
.sv-scenario-row {{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid var(--sv-border);}}
/* Forecast scenario cards have physical fixed dimensions; narrower viewports scroll horizontally. */
.sv-fixed-scenario-strip {{display:flex;flex-flow:row nowrap;align-items:stretch;gap:14px;width:100%;max-width:100%;overflow-x:auto;padding:3px 2px 14px;scrollbar-width:thin;}}
.sv-fixed-scenario-card {{box-sizing:border-box;flex:0 0 320px;width:320px;min-width:320px;max-width:320px;height:236px;min-height:236px;max-height:236px;overflow:hidden;background:var(--sv-surface);border:1px solid var(--sv-border);border-radius:12px;padding:15px 16px;}}
.sv-fixed-scenario-card-title {{font-size:.70rem;color:var(--sv-muted);font-weight:850;letter-spacing:.085em;text-transform:uppercase;margin-bottom:10px;}}
.sv-fixed-scenario-row {{display:flex;justify-content:space-between;align-items:center;gap:12px;min-height:51px;padding:7px 0;border-bottom:1px solid var(--sv-border);}}
.sv-fixed-scenario-row:last-child {{border-bottom:0;}}

/* Fixed-width, horizontally scrollable period selectors. */
div[class*="st-key-market_heatmap_source"] [data-testid="stSegmentedControl"],
div[class*="st-key-market_heatmap_period"] [data-testid="stSegmentedControl"],
div[class*="st-key-sv_tech_ma_type_"] [data-testid="stSegmentedControl"],
div[class*="st-key-sv_stock_overview_period"] [data-testid="stSegmentedControl"],
div[class*="st-key-sv_detailed_chart_period_"] [data-testid="stSegmentedControl"] {{
 width:max-content!important;max-width:100%!important;overflow-x:auto!important;flex-wrap:nowrap!important;scrollbar-width:thin!important;
}}
div[class*="st-key-market_heatmap_source"] [data-testid="stSegmentedControl"] button {{flex:0 0 138px!important;width:138px!important;min-width:138px!important;max-width:138px!important;height:36px!important;}}
div[class*="st-key-market_heatmap_period"] [data-testid="stSegmentedControl"] button {{flex:0 0 82px!important;width:82px!important;min-width:82px!important;max-width:82px!important;height:36px!important;}}
div[class*="st-key-sv_tech_ma_type_"] [data-testid="stSegmentedControl"] button {{flex:0 0 132px!important;width:132px!important;min-width:132px!important;max-width:132px!important;height:38px!important;}}
div[class*="st-key-sv_stock_overview_period"] [data-testid="stSegmentedControl"] button,
div[class*="st-key-sv_detailed_chart_period_"] [data-testid="stSegmentedControl"] button {{flex:0 0 auto!important;width:auto!important;min-width:0!important;max-width:none!important;height:38px!important;}}


.sv-brand {{ color:var(--sv-text); font-size:1.25rem; font-weight:850; letter-spacing:.055em; }}
.sv-brand span {{ color:var(--sv-ui-accent); }}
.sv-app-masthead {{display:flex;flex-direction:column;align-items:flex-start;gap:2px;margin:0 0 10px;}}
.sv-app-logo {{display:block;width:clamp(180px,19vw,225px);height:auto;max-width:100%;object-fit:contain;}}
.sv-app-masthead .sv-tagline {{margin-top:0;}}
@media(max-width:640px) {{.sv-app-logo {{width:min(195px,68vw);}}}}
.sv-tagline {{ color:var(--sv-muted); font-size:.62rem; line-height:1.7; letter-spacing:.1em; text-transform:uppercase; margin-top:5px; }}
.sv-eyebrow {{ color:var(--sv-ui-accent); font-size:.66rem; font-weight:850; letter-spacing:.17em; text-transform:uppercase; margin-bottom:7px; }}
.sv-page-title {{ color:var(--sv-text); font-size:2rem; font-weight:850; letter-spacing:-.055em; line-height:1.15; margin:.1rem 0 .4rem; }}
.sv-subtitle {{ color:var(--sv-muted); font-size:.84rem; margin-bottom:1.15rem; }}
.sv-pill {{ display:inline-block; border:1px solid var(--sv-border); border-radius:30px; padding:4px 9px; color:var(--sv-muted); background:var(--sv-surface2); font-size:.65rem; font-weight:800; letter-spacing:.05em; }}
.sv-panel {{ background:var(--sv-surface); border:1px solid var(--sv-border); border-radius:12px; padding:16px 18px; }}
.sv-panel-title {{ color:var(--sv-text); font-size:.94rem; font-weight:800; }}
.sv-panel-note {{ color:var(--sv-muted); font-size:.7rem; margin-top:3px; }}
.sv-etf-holdings-title {{color:var(--sv-text);font-size:1rem;font-weight:800;letter-spacing:-.015em;margin:7px 0 28px;}}
.sv-etf-profile-grid {{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:18px;row-gap:23px;width:100%;padding:3px 0 0;}}
.sv-etf-profile-item {{min-width:0;display:flex;flex-direction:column;gap:7px;}}
.sv-etf-profile-full {{grid-column:1 / -1;}}
.sv-etf-profile-label {{color:#929ba8;font-size:.78rem;font-weight:500;line-height:1.25;}}
.sv-etf-profile-value {{color:#edf2f8;font-size:.88rem;font-weight:620;line-height:1.3;overflow-wrap:anywhere;font-variant-numeric:tabular-nums;}}
@media(max-width:680px) {{
 .sv-etf-profile-grid {{column-gap:12px;row-gap:21px;}}
 .sv-etf-profile-label {{font-size:.74rem;}}
 .sv-etf-profile-value {{font-size:.84rem;}}
}}
.sv-etf-holdings-head {{display:grid;grid-template-columns:minmax(0,1fr) minmax(100px,22%);gap:12px;align-items:center;padding:0 2px 13px;color:#eef3f8;font-size:.83rem;font-weight:750;}}
.sv-etf-holdings-head span:last-child {{text-align:right;}}
.sv-etf-holdings-row {{display:grid;grid-template-columns:minmax(0,1fr) minmax(100px,22%);gap:12px;align-items:center;min-height:61px;padding:12px 2px;border-bottom:1px solid rgba(132,148,168,.20);}}
.sv-etf-holding-name {{min-width:0;color:#dce3ec;font-size:.9rem;font-weight:520;line-height:1.35;overflow-wrap:anywhere;}}
.sv-etf-holding-weight {{color:#edf2f8;font-size:.9rem;font-weight:600;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}}
@media(max-width:560px) {{
 .sv-etf-holdings-title {{margin-bottom:25px;}}
 .sv-etf-holdings-head,.sv-etf-holdings-row {{grid-template-columns:minmax(0,1fr) minmax(78px,25%);gap:8px;}}
 .sv-etf-holding-name,.sv-etf-holding-weight {{font-size:.84rem;}}
}}
.sv-kpi-label {{ color:var(--sv-muted); font-size:.65rem; font-weight:850; letter-spacing:.1em; text-transform:uppercase; }}
.sv-kpi-value {{ color:var(--sv-text); font-family:'DM Mono',monospace; font-size:1.45rem; font-weight:600; margin-top:9px; }}
.sv-kpi-note {{ color:var(--sv-muted); font-size:.68rem; margin-top:5px; }}
.sv-active {{ border-left:3px solid var(--sv-ui-accent); padding-left:9px; }}
.sv-mono {{ font-family:'DM Mono',monospace; }}

.sv-nav-caption {{ color:var(--sv-muted); font-size:.63rem; font-weight:850; letter-spacing:.15em; margin:8px 0 7px; }}
div[class*="st-key-sv_main_tab_"] button {{ min-height:2.9rem;background:transparent!important;border:0!important;border-bottom:2px solid transparent!important;border-radius:0!important;color:#aebdce!important;font-size:.92rem;font-weight:750;letter-spacing:.025em;box-shadow:none!important;transition:color .15s ease,border-color .15s ease; }}
div[class*="st-key-sv_main_tab_"] button[kind="primary"] {{ background:transparent!important;border:0!important;border-bottom:2px solid #168FE0!important;color:#66c5f4!important;box-shadow:none!important; }}
div[class*="st-key-sv_main_tab_"] button[kind="secondary"] {{ background:transparent!important;border:0!important;border-bottom:2px solid transparent!important;color:#aebdce!important; }}
div[class*="st-key-sv_main_tab_"] button:hover {{ background:transparent!important;border-bottom-color:rgba(22,143,224,.50)!important;color:#eaf6ff!important; }}
/* Stock-detail tabs use native stateful buttons; old segmented-control rules removed. */
/* Content-width stock-chart range options. */
div[class*="st-key-sv_detailed_chart_period_"] [data-testid="stSegmentedControl"] button,
div[class*="st-key-sv_stock_overview_period"] [data-testid="stSegmentedControl"] button {{
 flex:0 0 auto!important;width:auto!important;min-width:0!important;max-width:none!important;height:38px!important;min-height:38px!important;padding-left:14px!important;padding-right:14px!important;white-space:nowrap!important;
}}
div[class*="st-key-sv_detailed_chart_period_"] [data-testid="stSegmentedControl"] button[aria-pressed="true"],
div[class*="st-key-sv_stock_overview_period"] [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
 background:transparent!important;background-color:transparent!important;border:0!important;
 border-bottom:2px solid #168FE0!important;color:#66c5f4!important;box-shadow:none!important;font-weight:800!important;
}}
/* Compact Candlestick / Line selector: group both labels without stretching. */
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stElementContainer"] {{
 display:flex!important;flex:0 0 auto!important;width:max-content!important;max-width:100%!important;
}}
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] {{
 display:inline-flex!important;flex:0 0 auto!important;width:max-content!important;max-width:100%!important;
 overflow-x:auto!important;flex-wrap:nowrap!important;scrollbar-width:thin!important;
}}
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] > div {{
 display:flex!important;flex:0 0 auto!important;flex-wrap:nowrap!important;width:max-content!important;min-width:0!important;
}}
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] button,
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] [role="radio"] {{
 box-sizing:border-box!important;display:inline-flex!important;align-items:center!important;justify-content:center!important;
 flex:0 0 auto!important;width:auto!important;min-width:0!important;max-width:none!important;
 height:40px!important;min-height:40px!important;padding:0 20px!important;white-space:nowrap!important;
}}
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] button[aria-pressed="true"],
div[class*="st-key-sv_detailed_chart_type_"] [data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] {{
 background:transparent!important;background-color:transparent!important;border:0!important;
 border-bottom:2px solid #168FE0!important;color:#66c5f4!important;box-shadow:none!important;font-weight:800!important;
}}
[data-testid="stPlotlyChart"] {{
 display:block !important; width:100% !important; min-width:0 !important;
 position:relative !important; top:auto !important; bottom:auto !important;
 inset:auto !important; transform:none !important; flex:0 0 auto !important;
 margin:0 0 12px !important; scroll-margin-block:14px;
}}
[data-testid="stPlotlyChart"] > div {{ width:100% !important; min-width:0 !important; position:relative !important; }}
[data-testid="stPlotlyChart"] iframe {{ display:block !important; width:100% !important; max-width:100% !important; border:0 !important; }}

/* =========================================================
   STOCKVISION RESPONSIVE LAYOUT
   Keep the wide desktop composition; reflow into a single,
   touch-friendly column on tablets and phones.
   ========================================================= */
@media (max-width: 760px) {{
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    width:100%!important;max-width:100%!important;min-width:0!important;
    overflow-x:hidden!important;
  }}
  .block-container {{
    width:100%!important;max-width:100%!important;min-width:0!important;
    padding:3.25rem .78rem calc(6.1rem + env(safe-area-inset-bottom))!important;
    margin:0 auto!important;
  }}
  [data-testid="stMainBlockContainer"] {{
    width:100%!important;max-width:100%!important;min-width:0!important;
    padding-left:0!important;padding-right:0!important;
  }}
  [data-testid="stVerticalBlock"], [data-testid="stElementContainer"],
  [data-testid="stMarkdown"], [data-testid="stMarkdownContainer"] {{
    min-width:0!important;max-width:100%!important;
  }}
  /* Streamlit column layouts reflow instead of compressing into tiny columns. */
  [data-testid="stHorizontalBlock"] {{
    display:flex!important;flex-wrap:wrap!important;gap:.65rem!important;
    width:100%!important;max-width:100%!important;min-width:0!important;
    align-items:stretch!important;
  }}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
    flex:1 1 100%!important;width:100%!important;min-width:0!important;
    max-width:100%!important;margin:0!important;padding:0!important;
  }}
  [data-testid="column"] > [data-testid="stVerticalBlock"],
  [data-testid="column"] > div {{
    width:100%!important;max-width:100%!important;min-width:0!important;
  }}
  /* Preserve explicitly horizontal navigation/period strips. */
  div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stHorizontalBlock"],
  div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stHorizontalBlock"] {{
    flex-wrap:nowrap!important;gap:0!important;width:max-content!important;
    min-width:100%!important;max-width:100%!important;overflow-x:auto!important;
  }}
  div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="column"],
  div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="column"] {{
    flex:0 0 auto!important;width:max-content!important;min-width:max-content!important;
    max-width:max-content!important;padding:0!important;
  }}
  [data-testid="stTabs"] [data-baseweb="tab-list"],
  [data-baseweb="tab-list"] {{
    max-width:100%!important;overflow-x:auto!important;overflow-y:hidden!important;
    white-space:nowrap!important;scrollbar-width:none!important;
  }}
  [data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar,
  [data-baseweb="tab-list"]::-webkit-scrollbar {{display:none!important;}}
  [data-testid="stTabs"] [data-baseweb="tab"] {{flex:0 0 auto!important;min-width:max-content!important;padding:0 10px!important;}}
  [data-testid="stSegmentedControl"] {{max-width:100%!important;overflow-x:auto!important;}}
  [data-testid="stSegmentedControl"] > div {{width:max-content!important;min-width:100%!important;gap:14px!important;}}
  [data-testid="stSegmentedControl"] button {{flex:0 0 auto!important;min-width:max-content!important;}}
  /* Compact header, titles and section spacing. */
  .sv-app-masthead {{gap:1px!important;margin-bottom:8px!important;}}
  .sv-app-logo {{width:min(170px,58vw)!important;max-height:72px!important;}}
  .sv-tagline {{font-size:.52rem!important;letter-spacing:.075em!important;line-height:1.45!important;}}
  .sv-page-title {{font-size:clamp(1.35rem,6vw,1.7rem)!important;line-height:1.15!important;overflow-wrap:anywhere!important;}}
  h1 {{font-size:1.55rem!important;line-height:1.18!important;}}
  h2 {{font-size:1.12rem!important;}}
  h3 {{font-size:.98rem!important;}}
  .sv-subtitle {{font-size:.76rem!important;margin-bottom:.8rem!important;}}
  /* Inputs and buttons need comfortable touch targets without exceeding viewport. */
  [data-testid="stTextInput"] input,
  [data-testid="stNumberInput"] input,
  [data-testid="stDateInput"] input,
  [data-testid="stSelectbox"] [data-baseweb="select"] > div,
  [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
    min-height:42px!important;max-width:100%!important;font-size:16px!important;
  }}
  [data-testid="stTextArea"] textarea {{min-height:105px!important;font-size:16px!important;}}
  [data-testid="stButton"] > button,
  [data-testid="stFormSubmitButton"] button,
  [data-testid="stDownloadButton"] button {{min-height:40px!important;max-width:100%!important;}}
  [data-testid="stSlider"] {{padding-left:2px!important;padding-right:2px!important;}}
  [data-testid="stDateInput"] [data-baseweb="popover"],
  [data-baseweb="popover"], [data-baseweb="calendar"] {{max-width:calc(100vw - 20px)!important;}}
  /* Cards, metrics and forecast panels become fluid. */
  [data-testid="stMetric"] {{min-height:78px!important;padding:10px 11px!important;}}
  [data-testid="stMetricValue"] {{font-size:1.15rem!important;overflow-wrap:anywhere!important;}}
  .sv-panel {{padding:12px!important;border-radius:11px!important;}}
  .sv-benchmark-card {{height:104px!important;min-height:104px!important;max-height:104px!important;padding:11px!important;}}
  .sv-benchmark-value {{font-size:clamp(1rem,4vw,1.25rem)!important;}}
  .sv-forecast-kpi {{padding:10px 11px!important;min-height:80px!important;}}
  .sv-forecast-kpi-value {{font-size:1.12rem!important;overflow-wrap:anywhere!important;}}
  .sv-risk-metric-grid {{grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:8px!important;}}
  .sv-risk-metric-card {{min-width:0!important;padding:10px!important;min-height:96px!important;}}
  .sv-risk-card-value {{font-size:clamp(1rem,4.2vw,1.25rem)!important;overflow-wrap:anywhere!important;}}
  .sv-risk-card-label {{font-size:.58rem!important;letter-spacing:.04em!important;}}
  .sv-rec-panel-shell, .sv-intraday-panel-shell {{
    width:100%!important;max-width:100%!important;min-width:0!important;
    margin-left:0!important;margin-right:0!important;
  }}
  .sv-rec-main-card {{width:100%!important;max-width:100%!important;min-width:0!important;gap:9px!important;padding:11px!important;flex-wrap:wrap!important;}}
  .sv-risk-summary-shell {{width:100%!important;max-width:100%!important;margin-bottom:7px!important;}}
  .sv-risk-summary-card {{min-height:86px!important;padding:11px 12px!important;gap:8px!important;}}
  .sv-risk-summary-eyebrow,.sv-risk-summary-label {{font-size:9px!important;}}
  .sv-risk-summary-headline {{font-size:18px!important;}}
  .sv-risk-summary-subline {{font-size:9px!important;line-height:1.3!important;}}
  .sv-risk-summary-score {{font-size:clamp(25px,7vw,32px)!important;}}

  .sv-rec-main-left {{min-width:0!important;flex:1 1 140px!important;}}
  .sv-rec-return-box {{min-width:0!important;flex:0 1 auto!important;}}
  .sv-rec-return {{font-size:clamp(1.25rem,6vw,1.75rem)!important;}}
  .sv-rec-price-row {{grid-template-columns:minmax(0,1fr) minmax(0,1fr)!important;gap:10px!important;}}
  .sv-rec-value {{font-size:1rem!important;overflow-wrap:anywhere!important;}}
  .sv-trade-signal {{padding:12px!important;}}
  .sv-trade-move {{font-size:1.18rem!important;white-space:normal!important;}}
  .sv-trade-level {{padding:10px!important;gap:8px!important;min-height:54px!important;}}
  .sv-trade-level-value {{font-size:.98rem!important;overflow-wrap:anywhere!important;}}
  .sv-etf-profile-grid {{grid-template-columns:repeat(2,minmax(0,1fr))!important;column-gap:12px!important;row-gap:18px!important;}}
  .sv-etf-profile-item {{min-width:0!important;overflow-wrap:anywhere!important;}}
  /* Charts and tabular data stay inside the screen; wide tables scroll within their own frame. */
  [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"],
  [data-testid="stAltairChart"], [data-testid="stImage"],
  .sv-financial-chart-card {{width:100%!important;max-width:100%!important;min-width:0!important;}}
  [data-testid="stPlotlyChart"] > div,
  [data-testid="stPlotlyChart"] iframe,
  [data-testid="stPlotlyChart"] .js-plotly-plot,
  [data-testid="stPlotlyChart"] .plot-container {{
    width:100%!important;max-width:100%!important;min-width:0!important;
  }}
  [data-testid="stDataFrame"], [data-testid="stTable"] {{
    display:block!important;width:100%!important;max-width:100%!important;overflow-x:auto!important;
  }}
  [data-testid="stDataFrame"] iframe {{max-width:100%!important;}}
  [data-testid="stDataFrame"] [role="grid"] {{min-width:560px;}}
  .sv-fixed-scenario-strip {{width:100%!important;max-width:100%!important;overflow-x:auto!important;scroll-snap-type:x proximity!important;}}
  .sv-fixed-scenario-card {{flex-basis:min(320px,86vw)!important;width:min(320px,86vw)!important;min-width:min(320px,86vw)!important;max-width:min(320px,86vw)!important;scroll-snap-align:start!important;}}
  /* Watchlist, alerts and search tools. */
  .sv-watch-quote {{grid-template-columns:minmax(0,1fr) auto!important;gap:8px!important;padding:12px 2px!important;}}
  .sv-watch-quote-price {{font-size:.86rem!important;}}
  .sv-watch-quote-change {{font-size:.66rem!important;}}
  .sv-watch-toolbar {{grid-template-columns:minmax(0,1fr) 42px 42px!important;gap:6px!important;}}
  .sv-watch-manager-row {{min-width:0!important;padding:0 4px!important;}}
  .sv-watch-manager-name {{overflow-wrap:anywhere!important;}}
  .sv-watchlist-empty {{padding:15px 11px!important;font-size:.82rem!important;}}
  .sv-under-development {{padding:18px 13px!important;margin:14px auto!important;}}
  [data-testid="stDialog"] [role="dialog"] {{
    width:calc(100vw - 16px)!important;max-width:calc(100vw - 16px)!important;
    max-height:90dvh!important;overflow-y:auto!important;margin:8px!important;
    border-radius:16px!important;
  }}
  /* Fixed market ribbon and bottom navigation respect mobile safe areas. */
  .sv-market-ticker-fixed {{height:34px!important;width:100vw!important;}}
  .st-key-sv_bottom_navigation {{
    left:50%!important;right:auto!important;bottom:calc(6px + env(safe-area-inset-bottom))!important;
    transform:translateX(-50%)!important;width:calc(100vw - 14px)!important;
    max-width:calc(100vw - 14px)!important;padding:1px 6px 0!important;
    border-radius:13px!important;
  }}
  .st-key-sv_bottom_navigation iframe,
  .st-key-sv_bottom_navigation [data-testid="stCustomComponentV1"] {{
    width:100%!important;max-width:100%!important;height:48px!important;min-height:48px!important;
  }}
}}
@media (max-width: 420px) {{
  .block-container {{padding-left:.62rem!important;padding-right:.62rem!important;}}
  .sv-risk-metric-grid {{grid-template-columns:minmax(0,1fr)!important;}}
  .sv-etf-profile-grid {{grid-template-columns:minmax(0,1fr) minmax(0,1fr)!important;column-gap:9px!important;}}
  .sv-rec-main-card {{align-items:flex-start!important;}}
  .sv-rec-return-box {{flex:1 1 100%!important;text-align:left!important;}}
  .sv-rec-return,.sv-rec-return-label {{text-align:left!important;}}
  .sv-rec-price-row {{grid-template-columns:minmax(0,1fr)!important;gap:5px!important;}}
  .sv-rec-price-box:last-child {{text-align:left!important;}}
  .sv-trade-level {{align-items:flex-start!important;flex-direction:column!important;}}
  .sv-trade-level-value {{text-align:left!important;}}
  .sv-benchmark-label {{font-size:.57rem!important;}}
  .sv-benchmark-value {{font-size:1rem!important;}}
}}
@media (max-width: 360px) {{
  .block-container {{padding-left:.5rem!important;padding-right:.5rem!important;}}
  .sv-app-logo {{width:148px!important;}}
  .sv-tagline {{font-size:.47rem!important;letter-spacing:.045em!important;}}
  .sv-rec-action {{font-size:1.12rem!important;}}
  .sv-risk-card-value {{font-size:1rem!important;}}
  .sv-watch-quote-price {{font-size:.8rem!important;}}
  .sv-watch-quote-change {{font-size:.61rem!important;}}
}}
@media (orientation: landscape) and (max-height: 520px) {{
  .block-container {{padding-top:2.8rem!important;padding-bottom:5rem!important;}}
  .st-key-sv_bottom_navigation {{bottom:4px!important;}}
  div[data-testid="stDialog"] [role="dialog"] {{max-height:94dvh!important;}}
}}

/* Transparent page chrome: blend tab/search component hosts into the app canvas. */
[data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlock"],
[data-testid="stElementContainer"],
[data-testid="stCustomComponentV1"],
[data-testid="stTabs"],
[data-testid="stTabs"] [data-baseweb="tab-list"],
[data-testid="stTabs"] [data-baseweb="tab-panel"],
[data-baseweb="tab-list"] {{
  background:transparent!important;
  background-color:transparent!important;
}}
[data-testid="stCustomComponentV1"] {{
  border:0!important;box-shadow:none!important;outline:0!important;
}}
/* Global Search host and its iframe must not paint a separate dark rectangle. */
div[class*="st-key-sv_live_search_component"],
div[class*="st-key-sv_live_search_component"] > div,
div[class*="st-key-sv_live_search_component"] [data-testid="stElementContainer"],
div[class*="st-key-sv_live_search_component"] [data-testid="stCustomComponentV1"],
div[class*="st-key-sv_live_search_component"] iframe {{
  background:transparent!important;background-color:transparent!important;
  border-color:transparent!important;box-shadow:none!important;
}}
/* All tab-strip wrappers stay visually continuous with the page background. */
div[class*="st-key-sv_stock_detail_tabs_native"],
div[class*="st-key-sv_stock_detail_tabs_native"] > div,
div[class*="st-key-sv_watchlist_workspace_tabs"],
div[class*="st-key-sv_watchlist_workspace_tabs"] > div,
div[class*="st-key-sv_intrinsic_segment_"],
div[class*="st-key-sv_blue_segmented_"] {{
  background:transparent!important;background-color:transparent!important;
  border-color:transparent!important;box-shadow:none!important;
}}
div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stHorizontalBlock"],
div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stHorizontalBlock"],
div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stElementContainer"],
div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stElementContainer"] {{
  background:transparent!important;background-color:transparent!important;
}}
/* Search component body is transparent; preserve the input's own dark field. */
div[class*="st-key-sv_live_search_component"] input {{
  background:#24262a!important;
}}

footer {{ visibility:hidden; }}
#MainMenu {{ visibility:hidden; }}
</style>
""",
    unsafe_allow_html=True,
)

# 04. DATABASE / USER-SCOPED PERSISTENCE ------------------------------------
# Implementation is encapsulated in stockvision_database.py and imported above.

def ensure_database_initialized_for_session() -> None:
    """Initialize schema once per signed-in user and deployed app version."""
    user_id = _active_user_id()
    init_key = (APP_VERSION, user_id)
    if st.session_state.get("_sv_database_init_key") == init_key:
        return

    # Store the marker only after success, so failed initialization can retry.
    db_init()
    st.session_state["_sv_database_init_key"] = init_key


# Database setup is intentionally outside the rerun hot path after first load.
ensure_database_initialized_for_session()


@st.cache_data(ttl=3600, show_spinner=False)
def _get_nse_index_catalogue() -> dict[str, str]:
    """Fetch the provider's current index-name to index-id catalogue once per hour."""
    request = Request(
        "https://api.dharun.dev/v1/indices",
        headers={"User-Agent": "STOCKVISION-AI/4.7 (research dashboard)"},
    )
    with urlopen(request, timeout=8) as response:
        payload = json.loads(response.read(2_000_000).decode("utf-8"))
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    if isinstance(rows, dict):
        rows = rows.get("indices", [])
    result: dict[str, str] = {}
    for item in rows:
        if isinstance(item, dict) and item.get("id") and item.get("name"):
            key = re.sub(r"\s+", " ", str(item["name"]).strip().lower())
            result[key] = str(item["id"]).strip()
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def _get_nse_index_members(index_id: str) -> list[str]:
    request = Request(
        f"https://api.dharun.dev/v1/indices/{index_id}",
        headers={"User-Agent": "STOCKVISION-AI/4.7 (research dashboard)"},
    )
    with urlopen(request, timeout=8) as response:
        payload = json.loads(response.read(4_000_000).decode("utf-8"))
    data = payload.get("data", {}) if isinstance(payload, dict) else {}
    members = data.get("members", data.get("constituents", [])) if isinstance(data, dict) else []
    result = []
    for member in members:
        if isinstance(member, dict):
            symbol = str(member.get("symbol") or member.get("nse_symbol") or member.get("ticker") or "").strip()
            if symbol:
                result.append(symbol)
        elif isinstance(member, str) and member.strip():
            result.append(member.strip())
    return result


EXPECTED_INDEX_CONSTITUENTS = {
    "NIFTY 50": 50,
    "NIFTY NEXT 50": 50,
    "NIFTY 100": 100,
    "NIFTY 200": 200,
    "NIFTY 500": 500,
}


@st.cache_data(ttl=3600, show_spinner=False)
def get_index_constituents(index_name: str, index_symbol: str) -> list[str]:
    """Return the complete current constituent list, never a fixed sample.

    The main broad-market indices are returned only when the provider returns
    their complete known membership count. NIFTY 500 therefore means 500 names.
    """
    candidates: list[str] = []
    normalized_name = re.sub(
        r"\s+", " ", str(index_name).replace(" · ETF PROXY", "").replace(" · OFFICIAL INDEX", "")
    ).strip().lower()

    # ETF proxies and fund top-holdings are not complete index constituents.
    if "ETF PROXY" in str(index_name).upper() or "OFFICIAL INDEX" in str(index_name).upper():
        return []

    try:
        index_id = _get_nse_index_catalogue().get(normalized_name)
        if index_id:
            candidates = _get_nse_index_members(index_id)
    except Exception:
        candidates = []

    cleaned = []
    for value in candidates:
        if not value or str(value).lower() == "nan":
            continue
        symbol = str(value).strip().upper()
        if not symbol.endswith((".NS", ".BO")) and not symbol.startswith("^"):
            symbol += ".NS"
        cleaned.append(symbol)
    cleaned = list(dict.fromkeys(cleaned))

    expected = EXPECTED_INDEX_CONSTITUENTS.get(str(index_name).replace(" · ETF PROXY", "").replace(" · OFFICIAL INDEX", ""))
    if expected is not None and len(cleaned) != expected:
        return []
    return cleaned


@st.cache_data(ttl=3600, show_spinner=False)
def get_heatmap_available_indices(category: str) -> list[str]:
    """Only show indices with a retrievable complete constituent universe."""
    configured = INDEX_CATALOG.get(category, {})
    candidates = [(name, symbol) for name, symbol in configured.items() if symbol and "ETF PROXY" not in name.upper() and "OFFICIAL INDEX" not in name.upper()]
    available: list[str] = []
    # Check one category in parallel to avoid a long sequential first-load delay.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(get_index_constituents, name, symbol): name
            for name, symbol in candidates
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                members = future.result()
                expected = EXPECTED_INDEX_CONSTITUENTS.get(name)
                if members and (expected is None or len(members) == expected):
                    available.append(name)
            except Exception:
                continue
    return [name for name, _ in candidates if name in set(available)]


@st.cache_data(ttl=300, show_spinner=False)
def get_bulk_heatmap_closes(
    symbols: tuple[str, ...],
    period: str,
    interval: str = "1d",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Bulk constituent fallback. Kotak is used by get_history; this bulk endpoint has no multi-scrip Kotak equivalent."""
    if not symbols:
        return pd.DataFrame()
    try:
        download_args: dict[str, Any] = {
            "tickers": list(symbols), "interval": interval,
            "auto_adjust": False, "actions": False, "group_by": "ticker",
            "threads": True, "progress": False, "timeout": 50,
        }
        if start_date and end_date:
            custom_start = pd.Timestamp(start_date).normalize()
            custom_end_exclusive = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1)
            # Include preceding sessions for a valid baseline at the requested start.
            download_args["start"] = (custom_start - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            download_args["end"] = custom_end_exclusive.strftime("%Y-%m-%d")
        else:
            download_args["period"] = period

        # Secondary-provider exception: this feature retrieves bulk historical
        # closes for many constituents in one request. Kotak's documented
        # historical_data API is per instrument, so this bulk-only dataset uses
        # Yahoo rather than issuing hundreds of sequential Kotak requests.
        data = yf.download(**download_args)
        if data is None or data.empty:
            return pd.DataFrame()

        output: dict[str, pd.Series] = {}
        symbol_lookup = {str(symbol).upper(): str(symbol) for symbol in symbols}
        if isinstance(data.columns, pd.MultiIndex):
            # Accommodate both (Ticker, Field) and (Field, Ticker) column layouts.
            for column in data.columns:
                parts = [str(part) for part in column]
                if not any(part.strip().lower() == "close" for part in parts):
                    continue
                ticker_part = next(
                    (part.upper() for part in parts if part.upper() in symbol_lookup),
                    None,
                )
                if ticker_part:
                    symbol = symbol_lookup[ticker_part]
                    try:
                        output[symbol] = pd.to_numeric(data[column], errors="coerce")
                    except Exception:
                        continue
        elif len(symbols) == 1 and "Close" in data.columns:
            output[symbols[0]] = pd.to_numeric(data["Close"], errors="coerce")

        return pd.DataFrame(output).sort_index() if output else pd.DataFrame()
    except Exception:
        return pd.DataFrame()



def get_display_unit() -> str:
    """Return the active user's preferred financial display unit."""
    value = db_get_settings(["display_unit"]).get("display_unit", "Cr")
    return value if value in {"Cr", "Mn", "Bn"} else "Cr"


def save_display_unit(value: str) -> None:
    """Persist the display unit in the active user's private settings."""
    unit = value if value in {"Cr", "Mn", "Bn"} else "Cr"
    db_set_settings({"display_unit": unit})


DASHBOARD_INDEX_LIMIT = 8
DASHBOARD_INDEX_DEFAULTS = [
    "NIFTY 50", "NIFTY BANK", "NIFTY IT", "SENSEX",
    "NIFTY NEXT 50", "NIFTY MIDCAP 50", "NIFTY AUTO", "NIFTY PHARMA",
]
DASHBOARD_INDEX_MIGRATION_KEY = "dashboard_indices_v2_initialized"


def available_dashboard_indices() -> list[str]:
    """Return all named Indian and global index instruments with provider symbols."""
    return [
        name for name, symbol in INDEXES.items()
        if symbol and "ETF PROXY" not in name.upper() and "OFFICIAL INDEX" not in name.upper()
    ]


def get_dashboard_index_preferences() -> list[str]:
    """Load this user's ordered dashboard pins, with defaults for a new account."""
    available_list = available_dashboard_indices()
    available = set(available_list)
    settings = db_get_settings(["dashboard_indices", DASHBOARD_INDEX_MIGRATION_KEY])

    saved: list[str] = []
    try:
        decoded = json.loads(settings.get("dashboard_indices", "[]"))
        if isinstance(decoded, list):
            saved = [str(value) for value in decoded]
    except (TypeError, ValueError, json.JSONDecodeError):
        saved = []

    migration_done = settings.get(DASHBOARD_INDEX_MIGRATION_KEY) == "1"
    source = saved if saved else DASHBOARD_INDEX_DEFAULTS + available_list
    if not migration_done:
        source = saved + DASHBOARD_INDEX_DEFAULTS + available_list

    chosen: list[str] = []
    for name in source:
        if name in available and name not in chosen:
            chosen.append(name)
        if len(chosen) == DASHBOARD_INDEX_LIMIT:
            break
    if not chosen:
        chosen = [name for name in DASHBOARD_INDEX_DEFAULTS if name in available][:DASHBOARD_INDEX_LIMIT]

    if not migration_done:
        db_set_settings({
            "dashboard_indices": json.dumps(chosen),
            DASHBOARD_INDEX_MIGRATION_KEY: "1",
        })
    return chosen


def save_dashboard_index_preferences(names: list[str]) -> None:
    """Persist this user's ordered set of one to eight unique supported pins."""
    available = set(available_dashboard_indices())
    clean = [str(name) for name in names]
    if not clean or len(clean) > DASHBOARD_INDEX_LIMIT or len(set(clean)) != len(clean):
        raise ValueError("Pin between one and eight different indices.")
    if any(name not in available for name in clean):
        raise ValueError("One or more selected indices are no longer available.")
    db_set_settings({
        "dashboard_indices": json.dumps(clean),
        DASHBOARD_INDEX_MIGRATION_KEY: "1",
    })


def toggle_dashboard_index_pin(name: str) -> tuple[bool, str]:
    """Toggle an index pin; return (success, message)."""
    pinned = get_dashboard_index_preferences()
    if name in pinned:
        if len(pinned) == 1:
            return False, "Keep at least one index pinned to the dashboard."
        pinned.remove(name)
        save_dashboard_index_preferences(pinned)
        return True, f"{name} removed from dashboard pins."
    if len(pinned) >= DASHBOARD_INDEX_LIMIT:
        return False, "You can pin up to eight indices. Unpin one before adding another."
    pinned.append(name)
    save_dashboard_index_preferences(pinned)
    return True, f"{name} pinned to the dashboard."



if "sv_display_unit" not in st.session_state:
    st.session_state.sv_display_unit = get_display_unit()


# 05. DATA LAYER / MARKET PROVIDERS AND CACHING ------------------------------
def normalize_symbol(raw: Any) -> str:
    """Normalize an NSE/BSE cash-equity symbol; bare symbols default to NSE."""
    value = str(raw or "").strip().upper().replace(" ", "")
    if not value:
        raise ValueError("Enter an NSE or BSE ticker symbol.")
    if value.startswith("MCX:") or value.endswith(".MCX"):
        raise ValueError("This STOCKVISION build currently supports NSE and BSE cash equities only.")
    if value.startswith("NSE:"):
        value = value.split(":", 1)[1]
        return value if value.endswith(".NS") else f"{value}.NS"
    if value.startswith("BSE:"):
        value = value.split(":", 1)[1]
        return value if value.endswith(".BO") else f"{value}.BO"
    if not re.fullmatch(r"[A-Z0-9&_.^=-]{1,48}", value):
        raise ValueError("Ticker contains unsupported characters.")
    if value.startswith("^") or value.endswith((".NS", ".BO")) or "=" in value or "." in value:
        return value
    return f"{value}.NS"



def get_partner_api_key() -> str:
    """Read an optional MFAPIS key used for supplementary equity datasets."""
    value = str(os.getenv("MFAPIS_API_KEY", "")).strip()
    if value:
        return value
    try:
        return str(st.secrets.get("MFAPIS_API_KEY", "")).strip()
    except Exception:
        return ""


@st.cache_data(ttl=90, show_spinner=False)
def partner_api_get(endpoint: str, params_json: str = "{}") -> dict[str, Any]:
    """Optional authenticated data adapter; returns provider-supplied JSON only."""
    api_key = get_partner_api_key()
    if not api_key:
        return {}
    try:
        params = json.loads(params_json or "{}")
        query = urlencode({key: value for key, value in params.items() if value is not None})
        base = os.getenv("STOCKVISION_PARTNER_API_BASE", "https://app2.mfapis.club").rstrip("/")
        url = f"{base}/api/v2/public/{endpoint.lstrip('/')}"
        if query:
            url += "?" + query
        request = Request(url, headers={
            "x-api-key": api_key,
            "Accept": "application/json",
            "User-Agent": f"STOCKVISION-AI/{APP_VERSION}",
        })
        with urlopen(request, timeout=12) as response:
            payload = json.loads(response.read(3_000_000).decode("utf-8"))
        if not isinstance(payload, dict) or payload.get("success") is False:
            return {}
        data = payload.get("data", payload)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def partner_symbol_master(query: str) -> list[dict[str, Any]]:
    data = partner_api_get("stocks/symbol_master/search", json.dumps({"q": query, "limit": 30}))
    items = data.get("items", []) if isinstance(data, dict) else []
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def partner_company_records(symbol: str) -> dict[str, Any]:
    raw = str(symbol or "").upper().strip()
    base = raw.replace(".BO", "").replace(".NS", "")
    candidates = partner_symbol_master(base)
    for item in candidates:
        if base in {
            str(item.get("nseSymbol", "")).upper(),
            str(item.get("bseScripCode", "")).upper(),
        }:
            return item
    return candidates[0] if candidates else {}


@st.cache_data(ttl=300, show_spinner=False)
def partner_equity_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    base = str(symbol).replace(".BO", "").replace(".NS", "")
    exchange = "BSE" if str(symbol).endswith(".BO") else "NSE"
    days_map = {"1d": 5, "5d": 10, "1mo": 45, "3mo": 110, "6mo": 220,
                "1y": 380, "2y": 760, "3y": 1000, "5y": 1800, "10y": 3000}
    today = datetime.now().date()
    start = (today - pd.Timedelta(days=days_map.get(period, 380))).isoformat()
    data = partner_api_get("stocks/ohlcv/history", json.dumps({
        "symbol": base, "exchange": exchange, "from": start, "to": today.isoformat(), "limit": 5000
    }))
    items = data.get("items", []) if isinstance(data, dict) else []
    records = []
    for row in items if isinstance(items, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            records.append({
                "Date": pd.to_datetime(row.get("tradeDate") or row.get("date")),
                "Open": float(row.get("openPrice", row.get("open"))),
                "High": float(row.get("highPrice", row.get("high"))),
                "Low": float(row.get("lowPrice", row.get("low"))),
                "Close": float(row.get("closePrice", row.get("close"))),
                "Volume": float(row.get("volume") or 0),
            })
        except (TypeError, ValueError):
            continue
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records).dropna(subset=["Date"]).set_index("Date").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.attrs["data_source"] = f"Partner API · {exchange} OHLCV"
    return frame


@st.cache_data(ttl=60, show_spinner=False)
def partner_latest_ohlcv(symbol: str) -> dict[str, Any]:
    base = str(symbol).replace(".BO", "").replace(".NS", "")
    exchange = "BSE" if str(symbol).endswith(".BO") else "NSE"
    data = partner_api_get("stocks/ohlcv/latest", json.dumps({"symbol": base, "exchange": exchange}))
    return data if isinstance(data, dict) and data.get("tradeDate") else {}




@st.cache_data(ttl=900, show_spinner=False)
def partner_corporate_actions(symbol: str, action_type: str) -> list[dict[str, Any]]:
    record = partner_company_records(symbol)
    params: dict[str, Any] = {"action_type": action_type, "limit": 100, "sort": "desc"}
    isin = str(record.get("isin", "")).strip()
    if isin:
        params["isin"] = isin
    else:
        params["symbol"] = str(symbol).replace(".BO", "").replace(".NS", "")
    data = partner_api_get("stocks/corporate_actions", json.dumps(params))
    items = data.get("items", []) if isinstance(data, dict) else []
    return [row for row in items if isinstance(row, dict)] if isinstance(items, list) else []


@st.cache_data(ttl=900, show_spinner=False)
def partner_board_meetings(symbol: str) -> list[dict[str, Any]]:
    record = partner_company_records(symbol)
    params: dict[str, Any] = {"limit": 100}
    isin = str(record.get("isin", "")).strip()
    if isin:
        params["isin"] = isin
    else:
        params["from"] = (datetime.now().date() - pd.Timedelta(days=365)).isoformat()
        params["to"] = (datetime.now().date() + pd.Timedelta(days=30)).isoformat()
        params["purpose"] = "board"
    data = partner_api_get("stocks/earnings_calendar", json.dumps(params))
    items = data.get("items", []) if isinstance(data, dict) else []
    return [row for row in items if isinstance(row, dict)] if isinstance(items, list) else []



# -----------------------------------------------------------------------------
# NSE shareholding-pattern adapter
# -----------------------------------------------------------------------------
_NSE_SHAREHOLDING_PAGE = "https://www.nseindia.in/companies-listing/corporate-filings-shareholding-pattern"
_NSE_SHAREHOLDING_API_BASES = (
    "https://www.nseindia.in",
    "https://www.nseindia.com",
)
_NSE_SHAREHOLDING_ARCHIVE = "https://nsearchives.nseindia.com/"



# -----------------------------------------------------------------------------
# NSE corporate actions and board-meeting adapter
# -----------------------------------------------------------------------------
_NSE_CORPORATE_ACTIONS_PAGE = "https://www.nseindia.in/companies-listing/corporate-filings-actions"
_NSE_CORPORATE_ANNOUNCEMENTS_PAGE = "https://www.nseindia.in/companies-listing/corporate-filings-announcements"


def _corporate_pick(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    """Return the first non-empty value from provider field aliases."""
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() not in {"", "-", "—", "NA", "N/A", "null"}:
            return value
    return default


def _corporate_date(value: Any) -> str:
    """Normalise an exchange date into DD Mon YYYY without guessing absent dates."""
    if value is None or str(value).strip() in {"", "-", "—", "NA", "N/A", "null"}:
        return "—"
    stamp = pd.to_datetime(value, errors="coerce", dayfirst=True)
    if pd.isna(stamp):
        return str(value).strip()
    return pd.Timestamp(stamp).strftime("%d %b %Y")


def _corporate_classify_subject(value: Any) -> str:
    text = str(value or "").casefold()
    if "dividend" in text or "interim dividend" in text or "final dividend" in text:
        return "Dividend"
    if "bonus" in text:
        return "Bonus"
    if "right issue" in text or "rights issue" in text or "rights entitlement" in text:
        return "Rights"
    if "board meeting" in text or "meeting of board" in text or "board of directors" in text:
        return "Board Meetings"
    if "split" in text or "sub-division" in text or "sub division" in text:
        return "Stock Split"
    if "buyback" in text or "buy-back" in text:
        return "Buyback"
    return "Other"


def _corporate_ratio_text(row: dict[str, Any], subject: str = "") -> str:
    ratio = _corporate_pick(row, "ratio", "shareRatio", "bonusRatio", "rightsRatio")
    if ratio:
        return str(ratio)
    numerator = _corporate_pick(row, "ratioNumerator", "numerator", "bonusNumerator")
    denominator = _corporate_pick(row, "ratioDenominator", "denominator", "bonusDenominator")
    if numerator and denominator:
        return f"{numerator}:{denominator}"
    text = str(subject or _corporate_pick(row, "subject", "purpose", "description"))
    match = re.search(r"\b(\d+)\s*[:/]\s*(\d+)\b", text)
    return f"{match.group(1)}:{match.group(2)}" if match else "—"


def _corporate_amount_text(row: dict[str, Any], subject: str = "") -> str:
    amount = _corporate_pick(
        row, "dividendPerShare", "dividendAmount", "amount", "dividend", "cashAmount"
    )
    if amount:
        value = safe_num(amount)
        return inr(value) if np.isfinite(value) else str(amount)
    text = str(subject or _corporate_pick(row, "subject", "purpose", "description"))
    match = re.search(r"(?:rs\.?|inr|₹)\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
    return f"₹{match.group(1)} per share" if match else "—"


def _normalise_corporate_action_row(row: dict[str, Any], source_label: str = "NSE") -> dict[str, Any]:
    """Map NSE/partner feed aliases into a consistent display record."""
    subject = str(_corporate_pick(row, "subject", "purpose", "description", "remarks", "corpAction", "action", default="Corporate action"))
    event_type = _corporate_classify_subject(subject)
    announcement = _corporate_pick(row, "announcementDate", "broadcastDateTime", "broadcastDate", "announcement_date", "date")
    ex_date = _corporate_pick(row, "exDate", "ex_date", "exdate", "exDt")
    record_date = _corporate_pick(row, "recordDate", "recDate", "record_date", "rec_date")
    instrument = _corporate_pick(row, "instrumentType", "series", "securityType", default="Equity Share")
    detail = _corporate_pick(row, "details", "description", "remarks", "dividendType", "purpose", default=subject)
    ratio = _corporate_ratio_text(row, subject)
    amount = _corporate_amount_text(row, subject)
    if event_type == "Dividend":
        key_detail = amount if amount != "—" else str(detail)
    elif event_type in {"Bonus", "Rights", "Stock Split"}:
        key_detail = ratio if ratio != "—" else str(detail)
    else:
        key_detail = str(detail)
    return {
        "type": event_type,
        "subject": subject,
        "announcement_date": _corporate_date(announcement),
        "ex_date": _corporate_date(ex_date),
        "record_date": _corporate_date(record_date),
        "payment_date": _corporate_date(_corporate_pick(row, "paymentDate", "payDate", "payment_date")),
        "book_closure_start": _corporate_date(_corporate_pick(row, "bcStartDate", "bookClosureStartDate", "book_closure_start")),
        "book_closure_end": _corporate_date(_corporate_pick(row, "bcEndDate", "bookClosureEndDate", "book_closure_end")),
        "detail": key_detail,
        "instrument": str(instrument),
        "source": source_label,
    }


def _nse_event_feed_rows(endpoint: str, params: dict[str, Any], referer_page: str) -> tuple[list[dict[str, Any]], str]:
    """Fetch one public NSE JSON feed using the cookie-primed website session.

    NSE's website JSON routes are not a documented third-party developer API;
    this adapter reads the same public website feed and fails closed if its
    response schema or access rules change.
    """
    errors: list[str] = []
    for base_url in _NSE_SHAREHOLDING_API_BASES:
        try:
            opener, user_agent = _shareholding_open_nse_session(base_url)
            referer = base_url + referer_page
            query = urlencode({key: value for key, value in params.items() if value is not None and str(value) != ""})
            url = f"{base_url}/api/{endpoint}?{query}"
            body = _shareholding_download(opener, url, user_agent, referer, 8 * 1024 * 1024)
            payload = json.loads(body.decode("utf-8-sig", errors="replace"))
            rows = _shareholding_extract_rows(payload)
            if rows:
                return rows, "NSE website feed"
            if isinstance(payload, dict) and payload.get("message"):
                errors.append(str(payload.get("message"))[:180])
            else:
                errors.append("NSE returned no matching records")
        except Exception as exc:
            errors.append(f"{base_url}: {type(exc).__name__}")
    return [], "; ".join(errors[-2:]) or "NSE corporate feed unavailable"


def _corporate_date_window(years: int) -> tuple[str, str]:
    today = datetime.now().date()
    start = today - pd.Timedelta(days=max(365, int(years) * 365))
    return pd.Timestamp(start).strftime("%d-%m-%Y"), today.strftime("%d-%m-%Y")


@st.cache_data(ttl=900, max_entries=256, show_spinner=False)
def fetch_nse_corporate_actions(symbol: str, years: int = 5) -> tuple[list[dict[str, Any]], str]:
    """Fetch and normalise a company's NSE corporate-action records."""
    clean = re.sub(r"[^A-Z0-9&_-]", "", str(symbol or "").upper().replace(".NS", "").replace(".BO", ""))
    if not clean:
        return [], "A valid NSE symbol is required."
    from_date, to_date = _corporate_date_window(years)
    params = {"index": "equities", "symbol": clean, "from_date": from_date, "to_date": to_date}
    rows, status = _nse_event_feed_rows(
        "corporates-corporateActions", params, "/companies-listing/corporate-filings-actions"
    )
    output = []
    for row in rows:
        row_symbol = str(_corporate_pick(row, "symbol", "tradingSymbol", default=clean)).upper()
        if row_symbol and row_symbol != clean:
            continue
        normalised = _normalise_corporate_action_row(row, "NSE")
        if normalised["type"] in {"Dividend", "Bonus", "Rights", "Stock Split", "Buyback"}:
            normalised["symbol"] = row_symbol or clean
            output.append(normalised)
    output.sort(key=lambda item: pd.to_datetime(item["ex_date"], errors="coerce", dayfirst=True) if item["ex_date"] != "—" else pd.Timestamp.min, reverse=True)
    return output, status


@st.cache_data(ttl=900, max_entries=256, show_spinner=False)
def fetch_nse_board_meetings(symbol: str, years: int = 1) -> tuple[list[dict[str, Any]], str]:
    """Fetch and normalise a company's board-meeting calendar from NSE."""
    clean = re.sub(r"[^A-Z0-9&_-]", "", str(symbol or "").upper().replace(".NS", "").replace(".BO", ""))
    if not clean:
        return [], "A valid NSE symbol is required."
    from_date, to_date = _corporate_date_window(years)
    params = {"index": "equities", "symbol": clean, "from_date": from_date, "to_date": to_date}
    rows, status = _nse_event_feed_rows(
        "corporate-board-meetings", params, "/companies-listing/corporate-filings-board-meetings"
    )
    output = []
    for row in rows:
        row_symbol = str(_corporate_pick(row, "symbol", "tradingSymbol", default=clean)).upper()
        if row_symbol and row_symbol != clean:
            continue
        meeting_date = _corporate_pick(row, "meetingDate", "bm_date", "date", "meeting_date", "bmDate")
        purpose = str(_corporate_pick(row, "purpose", "bmPurpose", "meetingPurpose", "description", "subject", default="Board meeting"))
        outcome = str(_corporate_pick(row, "outcome", "outcomeOfMeeting", "details", "remarks", default="—"))
        announcement_date = _corporate_pick(row, "announcementDate", "broadcastDateTime", "broadcastDate")
        output.append({
            "symbol": row_symbol or clean,
            "meeting_date": _corporate_date(meeting_date),
            "announcement_date": _corporate_date(announcement_date),
            "purpose": purpose,
            "outcome": outcome,
            "source": "NSE",
        })
    output.sort(key=lambda item: pd.to_datetime(item["meeting_date"], errors="coerce", dayfirst=True) if item["meeting_date"] != "—" else pd.Timestamp.min, reverse=True)
    return output, status


@st.cache_data(ttl=900, max_entries=256, show_spinner=False)
def fetch_nse_company_announcements(symbol: str, years: int = 1) -> tuple[list[dict[str, Any]], str]:
    """Fetch official NSE company announcements, including board-meeting outcomes."""
    clean = re.sub(r"[^A-Z0-9&_-]", "", str(symbol or "").upper().replace(".NS", "").replace(".BO", ""))
    if not clean:
        return [], "A valid NSE symbol is required."
    from_date, to_date = _corporate_date_window(years)
    params = {"index": "equities", "symbol": clean, "from_date": from_date, "to_date": to_date}
    rows, status = _nse_event_feed_rows(
        "corporate-announcements", params, "/companies-listing/corporate-filings-announcements"
    )
    output = []
    for row in rows:
        row_symbol = str(_corporate_pick(row, "symbol", "tradingSymbol", default=clean)).upper()
        if row_symbol and row_symbol != clean:
            continue
        subject = str(_corporate_pick(row, "subject", "purpose", default="Company announcement"))
        details = str(_corporate_pick(row, "details", "desc", "description", "remarks", default="—"))
        broadcast = _corporate_pick(row, "broadcastDateTime", "an_dt", "broadcastDate", "date")
        attachment = str(_corporate_pick(row, "attchmntFile", "attachment", "attachmentUrl", "fileUrl", "url"))
        attachment_url = _shareholding_official_url(attachment)
        output.append({
            "symbol": row_symbol or clean,
            "subject": subject,
            "details": details,
            "broadcast_date": _corporate_date(broadcast),
            "attachment_url": attachment_url,
            "source": "NSE",
        })
    output.sort(key=lambda item: pd.to_datetime(item["broadcast_date"], errors="coerce", dayfirst=True) if item["broadcast_date"] != "—" else pd.Timestamp.min, reverse=True)
    return output, status


def _corporate_actions_fallback(symbol: str, event_type: str) -> list[dict[str, Any]]:
    """Use the configured partner feed only when NSE's website feed has no rows."""
    action_codes = {"Dividend": "DIVIDEND", "Bonus": "BONUS", "Rights": "RIGHTS"}
    if event_type not in action_codes:
        return []
    try:
        raw_rows = partner_corporate_actions(symbol, action_codes[event_type])
    except Exception:
        raw_rows = []
    return [_normalise_corporate_action_row(row, "Configured partner feed") for row in raw_rows if isinstance(row, dict)]


def _shareholding_local_name(tag: Any) -> str:
    """Return an XML element's local name, independent of its namespace prefix."""
    return str(tag or "").rsplit("}", 1)[-1].split(":")[-1]


def _shareholding_normalise_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", _shareholding_local_name(value).lower())


def _shareholding_number(value: Any) -> float:
    """Convert an exchange filing value to a finite float, otherwise NaN."""
    if value is None:
        return np.nan
    try:
        cleaned = str(value).strip().replace(",", "").replace("%", "")
        if not cleaned or cleaned.lower() in {"-", "—", "na", "n/a", "null", "none"}:
            return np.nan
        number = float(cleaned)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _shareholding_extract_rows(payload: Any) -> list[dict[str, Any]]:
    """Handle the list and nested-dict variants returned by NSE's filing feed."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("data", "records", "results", "items", "shareholdingPatterns"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            return [row for row in candidate if isinstance(row, dict)]
        if isinstance(candidate, dict):
            nested = _shareholding_extract_rows(candidate)
            if nested:
                return nested
    # Some API responses wrap the array in a single unlabelled object.
    for candidate in payload.values():
        if isinstance(candidate, list) and candidate and all(isinstance(row, dict) for row in candidate):
            return candidate
    return []


def _shareholding_official_url(value: Any) -> str:
    """Resolve NSE's absolute, root-relative or filename-only XBRL links."""
    raw = str(value or "").strip()
    if not raw or raw in {"-", "#"}:
        return ""
    if raw.startswith("//"):
        raw = "https:" + raw
    elif raw.lower().startswith("http://"):
        raw = "https://" + raw[7:]
    elif not re.match(r"^https?://", raw, re.I):
        if raw.startswith("/"):
            raw = urljoin(_NSE_SHAREHOLDING_ARCHIVE, raw)
        else:
            raw = urljoin(_NSE_SHAREHOLDING_ARCHIVE + "corporate/xbrl/", raw)
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    official = (
        host == "nseindia.com" or host.endswith(".nseindia.com")
        or host == "nseindia.in" or host.endswith(".nseindia.in")
    )
    return raw if parsed.scheme == "https" and official else ""


def _shareholding_category(members: list[str]) -> str | None:
    """Map filing taxonomy members to parent ownership roll-ups.

    NSE taxonomy member identifiers vary between filings. Use conservative
    keyword matching on the taxonomy member, not on a holder's display label.
    Mutual funds are resolved before DII because they are a DII subcategory.
    """
    normalized = {_shareholding_normalise_name(member) for member in members}
    if any("mutualfund" in member or member in {"mutualfundsoruti", "mutualfundanduti"} for member in normalized):
        return "mutual_funds"
    if any(
        "shareholdingofpromoterandpromotergroup" in member
        or "promoterandpromotergroup" in member
        or member in {"promotergroupmember", "promotermember"}
        for member in normalized
    ):
        return "promoter"
    if any(
        "foreignportfolioinvestor" in member
        or "foreigninstitutionalinvestor" in member
        or member in {"institutionsforeignmember", "foreigninstitutionmember", "fiimember", "fpimember"}
        for member in normalized
    ):
        return "fii"
    if any(
        "domesticinstitution" in member
        or "institutionaldomestic" in member
        or member in {"institutionsdomesticmember", "diimember"}
        for member in normalized
    ):
        return "dii"
    if any(
        "publicshareholding" in member
        or "publicshareholder" in member
        or member in {"publicmember", "publiccategorymember"}
        for member in normalized
    ):
        return "public"
    return None


def _shareholding_member_label(value: Any) -> str:
    """Turn an XBRL taxonomy member QName/local name into a readable label."""
    label = _shareholding_local_name(value)
    label = re.sub(r"Member$", "", label, flags=re.IGNORECASE)
    label = label.replace("_", " ").replace("-", " ")
    label = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", label)
    label = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", label)
    label = re.sub(r"\s+", " ", label).strip()
    return label or "Unknown shareholder"


def _parse_nse_shareholding_holder_details(xml_payload: bytes) -> list[dict[str, Any]]:
    """Extract named shareholder rows from XBRL dimensions and facts.

    NSE filings do not all expose the same taxonomy axis names. This parser
    therefore prefers an axis explicitly named for shareholders/holders, then
    falls back to non-category entity dimensions. It never derives a holder
    name from an aggregate category label.
    """
    try:
        root = ET.fromstring(xml_payload)
    except (ET.ParseError, ValueError, TypeError):
        return []

    contexts: dict[str, dict[str, Any]] = {}
    for context in root.iter():
        if _shareholding_local_name(context.tag).lower() != "context":
            continue
        context_id = str(context.attrib.get("id", "")).strip()
        if not context_id:
            continue
        dimensions: list[tuple[str, str]] = []
        for node in context.iter():
            if _shareholding_local_name(node.tag).lower() != "explicitmember" or not node.text:
                continue
            axis = _shareholding_local_name(node.attrib.get("dimension", ""))
            member = _shareholding_local_name(node.text.strip())
            if member:
                dimensions.append((axis, member))
        if not dimensions:
            continue

        non_holder_members = [
            member for axis, member in dimensions
            if not (
                "shareholder" in _shareholding_normalise_name(axis)
                and "category" not in _shareholding_normalise_name(axis)
            ) and not any(token in _shareholding_normalise_name(axis) for token in (
                "nameofholder", "holdername", "nameofentity", "entityname",
            ))
        ]
        category = _shareholding_category(non_holder_members)
        if category is None:
            # Some older filings use generic dimension names; only fall back
            # when a distinct category member is unambiguously recognised.
            category = _shareholding_category([
                member for _, member in dimensions
                if _shareholding_category([member]) is not None
            ])
        category_axis_values = {
            "promoter": "PROMOTER",
            "fii": "FII / FPI",
            "dii": "DII",
            "mutual_funds": "MUTUAL FUND",
            "public": "PUBLIC",
        }
        category_label = category_axis_values.get(category or "", "")

        holder_candidates = []
        for axis, member in dimensions:
            axis_norm = _shareholding_normalise_name(axis)
            member_norm = _shareholding_normalise_name(member)
            is_category_axis = any(token in axis_norm for token in (
                "category", "subcategory", "investortype", "shareholdertype", "promotergroup",
            ))
            # A real shareholder can itself be a mutual fund, so an axis that
            # explicitly names the shareholder takes precedence over a
            # keyword match in the member's company name.
            if not is_category_axis and (
                "shareholder" in axis_norm
                or any(token in axis_norm for token in (
                    "nameofholder", "holdername", "nameofentity", "entityname",
                ))
            ):
                holder_candidates.append((0, member))
                continue
            if _shareholding_category([member]) is not None:
                continue
            if not is_category_axis and any(token in axis_norm for token in ("holder", "shareholdingentity", "entity")):
                holder_candidates.append((1, member))
            elif axis_norm and not any(token in axis_norm for token in (
                "classofshare", "typeofshare", "categoryofshareholder", "shareholdercategory",
                "subcategory", "promotergroup", "country", "securitytype",
            )):
                holder_candidates.append((2, member))
            elif not axis_norm and member_norm not in {"equityshares", "equityshare", "total"}:
                holder_candidates.append((3, member))

        # Prefer a clear shareholder-name axis. If the taxonomy does not name
        # that axis, use the first remaining entity dimension conservatively.
        holder_candidates.sort(key=lambda item: item[0])
        holder_name = _shareholding_member_label(holder_candidates[0][1]) if holder_candidates else ""
        if not holder_name or _shareholding_normalise_name(holder_name) in {
            "promoter", "promoters", "promoterandpromotergroup", "public", "dii", "fii",
            "mutualfunds", "totalshareholders", "totalnumberofshareholders",
        }:
            continue
        if not category_label:
            # Do not label unknown dimensions as FII/DII by guessing from the
            # holder's company name. The filing must carry a recognised class.
            continue
        contexts[context_id] = {
            "name": holder_name,
            "category": category_label,
            "shares": np.nan,
            "shares_pct": np.nan,
        }

    share_fact_names = {
        "numberofshares", "numberofsharesheld", "numberofequityshares",
        "numberofequitysharesheld", "totalnumberofsharesheld", "noofshares",
        "noofequityshares", "sharesheld",
    }
    percentage_roots = (
        "shareholdingasapercentageoftotalnumberofshares",
        "shareholdingasapercentageoftotalnumberofsharescalculatedasperscrr1957",
    )
    for fact in root.iter():
        context_id = str(fact.attrib.get("contextRef", "")).strip()
        if context_id not in contexts:
            continue
        fact_name = _shareholding_normalise_name(fact.tag)
        value = _shareholding_number(fact.text)
        if not np.isfinite(value):
            continue
        if fact_name in share_fact_names or any(fact_name.startswith(name) for name in share_fact_names):
            contexts[context_id]["shares"] = value
        elif any(fact_name == root_name or fact_name.startswith(root_name) for root_name in percentage_roots):
            contexts[context_id]["shares_pct"] = value

    rows = [row for row in contexts.values() if np.isfinite(row["shares"]) or np.isfinite(row["shares_pct"])]
    if not rows:
        return []

    # A holder may be reported in multiple share-class contexts. Combine those
    # contexts only within the same category; do not combine categories.
    combined: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["name"], row["category"])
        if key not in combined:
            combined[key] = {**row, "shares": 0.0, "shares_pct": 0.0,
                             "_shares_seen": False, "_pct_seen": False}
        target = combined[key]
        if np.isfinite(row["shares"]):
            target["shares"] += float(row["shares"])
            target["_shares_seen"] = True
        if np.isfinite(row["shares_pct"]):
            target["shares_pct"] += float(row["shares_pct"])
            target["_pct_seen"] = True

    output = []
    for row in combined.values():
        output.append({
            "name": row["name"],
            "category": row["category"],
            "shares": row["shares"] if row["_shares_seen"] else np.nan,
            "shares_pct": row["shares_pct"] if row["_pct_seen"] else np.nan,
        })
    output.sort(key=lambda row: (
        -(row["shares_pct"] if np.isfinite(row["shares_pct"]) else -1),
        row["name"].casefold(),
    ))
    return output


def _parse_nse_shareholding_xbrl(
    xml_payload: bytes,
    promoter_reference: float = np.nan,
    public_reference: float = np.nan,
) -> dict[str, float]:
    """Read top-level percentage facts from an NSE shareholding XBRL filing."""
    result = {
        "promoter": np.nan, "public": np.nan, "fii": np.nan,
        "dii": np.nan, "mutual_funds": np.nan,
    }
    try:
        root = ET.fromstring(xml_payload)
    except (ET.ParseError, ValueError, TypeError):
        return result

    contexts: dict[str, list[str]] = {}
    for context in root.iter():
        if _shareholding_local_name(context.tag).lower() != "context":
            continue
        context_id = str(context.attrib.get("id", "")).strip()
        if not context_id:
            continue
        members = []
        for child in context.iter():
            if _shareholding_local_name(child.tag).lower() == "explicitmember" and child.text:
                members.append(child.text.strip())
        contexts[context_id] = members

    # Both the older NSE taxonomy and the post-2025 XBRL V1.1 filings use this
    # filed percentage fact (with occasional suffix variations).
    percentage_fact_roots = (
        "shareholdingasapercentageoftotalnumberofshares",
        "shareholdingasapercentageoftotalnumberofsharescalculatedasperscrr1957",
    )
    candidates: dict[str, list[tuple[int, float]]] = {key: [] for key in result}
    for fact in root.iter():
        fact_name = _shareholding_normalise_name(fact.tag)
        if not any(fact_name == root_name or fact_name.startswith(root_name) for root_name in percentage_fact_roots):
            continue
        value = _shareholding_number(fact.text)
        if not np.isfinite(value):
            continue
        context_id = str(fact.attrib.get("contextRef", "")).strip()
        category_members = contexts.get(context_id, [])
        category = _shareholding_category(category_members)
        if category is None:
            continue
        candidates[category].append((len(category_members), value))

    for category, entries in candidates.items():
        if entries:
            least_dimensions = min(item[0] for item in entries)
            values = [item[1] for item in entries if item[0] == least_dimensions]
            # Select the largest category roll-up at the broadest dimension
            # level. Do not sum named holders or nested subcategories.
            result[category] = max(values) if values else np.nan

    # Old NSE filings can encode percentages as fractions (0.50) or basis
    # points (5,000). Match the master-feed promoter/public values where they
    # exist; otherwise use the usual 0..100 ownership sanity range.
    reference_pairs = []
    if np.isfinite(result["promoter"]) and np.isfinite(promoter_reference):
        reference_pairs.append((result["promoter"], promoter_reference))
    if np.isfinite(result["public"]) and np.isfinite(public_reference):
        reference_pairs.append((result["public"], public_reference))
    scales = (1.0, 0.01, 100.0)
    if reference_pairs:
        scale = min(scales, key=lambda factor: sum(abs(raw * factor - reference) for raw, reference in reference_pairs))
    else:
        known = [value for value in (result["promoter"], result["public"]) if np.isfinite(value)]
        total = sum(known)
        scale = 0.01 if total > 1000 else (100.0 if 0 < total < 2 else 1.0)
    for key, value in list(result.items()):
        if np.isfinite(value):
            value = float(value * scale)
            result[key] = value if 0 <= value <= 100.5 else np.nan

    # Promoter pledge percentage is a separate field in the NSE shareholding
    # XBRL taxonomy. Extract only facts explicitly tagged as pledged/encumbered
    # and only contexts classified as promoter; do not infer zero from omission.
    pledged_candidates: list[tuple[int, float]] = []
    promoter_holding_candidates: list[tuple[int, float]] = []
    pledged_percent_candidates: list[tuple[int, float]] = []
    for fact in root.iter():
        value = _shareholding_number(fact.text)
        if not np.isfinite(value):
            continue
        context_id = str(fact.attrib.get("contextRef", "")).strip()
        members = contexts.get(context_id, [])
        if _shareholding_category(members) != "promoter":
            continue
        fact_name = _shareholding_normalise_name(fact.tag)
        dim_count = len(members)
        if "pledged" in fact_name or "encumbered" in fact_name:
            if "percent" in fact_name or "percentage" in fact_name:
                if 0 <= value <= 100.5:
                    pledged_percent_candidates.append((dim_count, value))
            elif "share" in fact_name:
                pledged_candidates.append((dim_count, value))
        elif any(token in fact_name for token in (
            "totalnumberofsharesheld", "totalnossharesheld", "numberofequitysharesheld",
            "numberofsharesheld", "totalnumberofequityshares",
        )):
            promoter_holding_candidates.append((dim_count, value))

    if pledged_percent_candidates:
        best_dim = min(row[0] for row in pledged_percent_candidates)
        result["promoter_pledged_pct"] = max(
            value for dim, value in pledged_percent_candidates if dim == best_dim
        )
    elif pledged_candidates and promoter_holding_candidates:
        pledged_dim = min(row[0] for row in pledged_candidates)
        holding_dim = min(row[0] for row in promoter_holding_candidates)
        pledged_shares = max(value for dim, value in pledged_candidates if dim == pledged_dim)
        promoter_shares = max(value for dim, value in promoter_holding_candidates if dim == holding_dim)
        if promoter_shares > 0 and pledged_shares >= 0:
            result["promoter_pledged_pct"] = min(100.0, pledged_shares / promoter_shares * 100.0)
        else:
            result["promoter_pledged_pct"] = np.nan
    else:
        result["promoter_pledged_pct"] = np.nan
    if not np.isfinite(result.get("promoter_pledged_pct", np.nan)):
        result["promoter_pledged_pct"] = np.nan
    elif not 0 <= result["promoter_pledged_pct"] <= 100.5:
        result["promoter_pledged_pct"] = np.nan
    return result


def _shareholding_open_nse_session(base_url: str):
    """Warm an NSE cookie session for the host being queried."""
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
    )
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en;q=0.9",
        "Cache-Control": "no-cache",
    }
    with opener.open(Request(base_url + "/", headers=headers), timeout=12) as response:
        response.read(64 * 1024)
    return opener, user_agent


def _shareholding_download(opener: Any, url: str, user_agent: str, referer: str, limit: int) -> bytes:
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json, application/xml, text/xml, text/plain, */*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": referer,
        "X-Requested-With": "XMLHttpRequest",
        "Cache-Control": "no-cache",
        "Accept-Encoding": "identity",
    }
    with opener.open(Request(url, headers=headers), timeout=20) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("The NSE response exceeded the supported download size.")
    return payload


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def fetch_shareholding_history(symbol: str) -> tuple[pd.DataFrame, str]:
    """Fetch quarterly NSE filing records and parse the original XBRL disclosures."""
    raw_symbol = str(symbol or "").strip().upper()
    if raw_symbol.endswith(".BO"):
        identity = _get_secondary_company_fundamentals(raw_symbol) or {}
        crosswalk = resolve_nse_security_for_stock(raw_symbol, identity)
        mapped = str(crosswalk.get("symbol") or "").strip().upper()
        if not mapped:
            return pd.DataFrame(), "No verified NSE ISIN/company cross-reference was found for this BSE listing."
        raw_symbol = mapped + ".NS"
    clean_symbol = raw_symbol.removesuffix(".NS").removesuffix(".BO")
    clean_symbol = re.sub(r"[^A-Z0-9&_-]", "", clean_symbol)
    if not clean_symbol:
        return pd.DataFrame(), "A valid NSE equity symbol is required."

    filings: list[dict[str, Any]] = []
    endpoint_errors: list[str] = []
    opener = None
    user_agent = ""
    referer = ""
    for base_url in _NSE_SHAREHOLDING_API_BASES:
        try:
            opener, user_agent = _shareholding_open_nse_session(base_url)
            referer = base_url + "/companies-listing/corporate-filings-shareholding-pattern"
            endpoint = base_url + "/api/corporate-share-holdings-master?" + urlencode({
                "index": "equities", "symbol": clean_symbol,
            })
            body = _shareholding_download(opener, endpoint, user_agent, referer, 3 * 1024 * 1024)
            payload = json.loads(body.decode("utf-8-sig", errors="replace"))
            filings = _shareholding_extract_rows(payload)
            if filings:
                break
            endpoint_errors.append(f"{base_url}: no filing rows returned")
        except Exception as exc:
            endpoint_errors.append(f"{base_url}: {type(exc).__name__}: {exc}")
            opener = None

    if not filings or opener is None:
        detail = "; ".join(endpoint_errors[-2:])
        return pd.DataFrame(), (
            f"NSE did not return shareholding filings for {clean_symbol}. "
            + (detail or "Open the official NSE filing page to check availability.")
        )

    records: list[dict[str, Any]] = []
    # The feed is newest-first. Limit XBRL downloads to the eight most recent
    # reporting periods to control latency while retaining useful history.
    for filing in filings[:8]:
        if not isinstance(filing, dict):
            continue
        as_on_raw = (
            filing.get("date") or filing.get("asOnDate") or filing.get("as_on_date")
            or filing.get("period") or filing.get("asOn")
        )
        as_on = pd.to_datetime(as_on_raw, dayfirst=True, errors="coerce")
        if pd.isna(as_on):
            continue
        promoter = _shareholding_number(
            filing.get("pr_and_prgrp", filing.get("promoterPercent", filing.get("promoter_pct")))
        )
        public = _shareholding_number(
            filing.get("public_val", filing.get("publicPercent", filing.get("public_pct")))
        )
        fii = _shareholding_number(filing.get("fii_pct", filing.get("fiiPercent")))
        dii = _shareholding_number(filing.get("dii_pct", filing.get("diiPercent")))
        mutual_funds = _shareholding_number(
            filing.get("mutual_fund_pct", filing.get("mutualFundsPercent", filing.get("mutual_funds_pct")))
        )
        xbrl_url = _shareholding_official_url(
            filing.get("xbrl") or filing.get("xbrlUrl") or filing.get("xbrlURL")
            or filing.get("xbrlFileLink") or filing.get("downloadUrl")
        )
        promoter_pledged_pct = np.nan
        if xbrl_url:
            try:
                xml_payload = _shareholding_download(
                    opener, xbrl_url, user_agent, referer, 12 * 1024 * 1024,
                )
                parsed = _parse_nse_shareholding_xbrl(xml_payload, promoter, public)
                promoter_pledged_pct = safe_num(parsed.get("promoter_pledged_pct"))
                holder_details = _parse_nse_shareholding_holder_details(xml_payload)
                if np.isfinite(parsed.get("promoter", np.nan)):
                    promoter = parsed["promoter"]
                if np.isfinite(parsed.get("public", np.nan)):
                    public = parsed["public"]
                if np.isfinite(parsed.get("fii", np.nan)):
                    fii = parsed["fii"]
                if np.isfinite(parsed.get("dii", np.nan)):
                    dii = parsed["dii"]
                if np.isfinite(parsed.get("mutual_funds", np.nan)):
                    mutual_funds = parsed["mutual_funds"]
            except Exception:
                # Keep verified summary fields even when the linked XBRL file
                # is temporarily unavailable or the taxonomy has changed.
                holder_details = []
        else:
            holder_details = []

        submission_date = str(
            filing.get("submissionDate") or filing.get("submission_date")
            or filing.get("broadcastDate") or filing.get("broadcast_date") or ""
        )
        revised_status = str(filing.get("revisedData") or filing.get("revisedStatus") or "")
        records.append({
            "as_on": pd.Timestamp(as_on).normalize(),
            "submission_date": submission_date,
            "submission_timestamp": pd.to_datetime(submission_date, dayfirst=True, errors="coerce"),
            "revised_rank": revised_status.strip().lower() in {"y", "yes", "true", "revised", "1"},
            "holders": holder_details,
            "promoter": promoter,
            "promoter_pledged_pct": promoter_pledged_pct,
            "fii": fii,
            "dii": dii,
            "mutual_funds": mutual_funds,
            "public": public,
            "revised": revised_status,
            "record_id": str(filing.get("recordId") or filing.get("record_id") or ""),
            "xbrl_url": xbrl_url,
        })

    if not records:
        return pd.DataFrame(), "NSE returned filings, but no usable reporting dates were found."

    history = pd.DataFrame(records)
    # Choose the latest submission for each reporting date. This prevents an
    # earlier filing from hiding a later revised submission for the same quarter.
    history["_feed_order"] = np.arange(len(history))
    history = history.sort_values(
        ["as_on", "submission_timestamp", "revised_rank", "_feed_order"],
        ascending=[False, False, False, True],
        na_position="last",
        kind="stable",
    )
    history = history.drop_duplicates(subset=["as_on"], keep="first").reset_index(drop=True)
    history = history.drop(columns=["_feed_order"])
    history["other_public"] = np.where(
        history["public"].notna() & history["fii"].notna() & history["dii"].notna(),
        history["public"] - history["fii"] - history["dii"],
        np.nan,
    )
    history.loc[history["other_public"] < -0.5, "other_public"] = np.nan
    history.loc[history["other_public"].between(-0.5, 0), "other_public"] = 0.0
    detailed_available = history[["fii", "dii"]].notna().to_numpy().any()
    status = (
        "NSE filing data loaded. Institutional categories are shown only where the linked XBRL filing supplied recognised roll-up percentages."
        if detailed_available else
        "NSE filing dates and promoter/public totals loaded. The retrieved XBRL files did not provide recognised FII, DII or mutual-fund roll-ups."
    )
    return history, status


# -----------------------------------------------------------------------------
# NSE public financial-results XBRL adapter for automated risk inputs
# -----------------------------------------------------------------------------
_NSE_FINANCIAL_RESULTS_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-financial-results"


def _financial_result_basis(row: dict[str, Any]) -> str:
    """Return standalone/consolidated only when the exchange row says so."""
    raw = str(_corporate_pick(
        row, "consolidated", "consolidatedNonConsolidated", "consolidated_non_consolidated",
        "consolidatedFlag", "reportingBasis", "reporting_basis", "basis", default="",
    )).strip().casefold()
    compact = re.sub(r"[^a-z]", "", raw)
    if "nonconsolidated" in compact or compact in {"standalone", "nonconsolidated", "nonconsol"}:
        return "standalone"
    if compact in {"consolidated", "consol", "yes", "true"}:
        return "consolidated"
    if compact in {"no", "false"}:
        return "standalone"
    return ""


def _financial_xbrl_xml(payload: bytes) -> bytes:
    """Unpack an NSE XBRL ZIP when needed; enforce a conservative size limit."""
    if not payload:
        raise ValueError("Empty NSE XBRL attachment.")
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            candidates = [
                item for item in archive.infolist()
                if item.filename.lower().endswith((".xml", ".xbrl")) and not item.is_dir()
            ]
            if not candidates:
                raise ValueError("NSE XBRL archive contains no XML instance.")
            candidates.sort(key=lambda item: ("instance" not in item.filename.lower(), item.file_size))
            selected = candidates[0]
            if selected.file_size > 20 * 1024 * 1024:
                raise ValueError("NSE XBRL instance exceeds the supported size limit.")
            return archive.read(selected)
    return payload


def _financial_xbrl_value(node: ET.Element) -> float:
    """Read a numeric XBRL/iXBRL fact, respecting sign and scale attributes."""
    raw = _shareholding_number(node.text)
    if not np.isfinite(raw):
        return np.nan
    try:
        scale = int(node.attrib.get("scale", "0"))
        raw *= 10.0 ** scale
    except (TypeError, ValueError, OverflowError):
        pass
    if str(node.attrib.get("sign", "")).strip() == "-":
        raw = -abs(raw)
    return float(raw) if np.isfinite(raw) else np.nan


def _parse_nse_financial_xbrl(payload: bytes, frequency: str) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Extract conservative headline financial facts from an NSE XBRL instance.

    Facts are selected from the least-dimensional context for each metric.
    Quarterly flow metrics use three-month contexts; annual metrics use
    approximately twelve-month contexts. Instant facts are used for balance
    sheet values. Unrecognised facts remain missing rather than being guessed.
    """
    xml_payload = _financial_xbrl_xml(payload)
    root = ET.fromstring(xml_payload)
    contexts: dict[str, dict[str, Any]] = {}
    for context in root.iter():
        if _shareholding_local_name(context.tag).lower() != "context":
            continue
        context_id = str(context.attrib.get("id", "")).strip()
        if not context_id:
            continue
        start = end = None
        for child in context.iter():
            local = _shareholding_local_name(child.tag).lower()
            if local == "startdate":
                start = pd.to_datetime(child.text, errors="coerce")
            elif local in {"enddate", "instant"}:
                end = pd.to_datetime(child.text, errors="coerce")
        dimension_count = sum(
            1 for child in context.iter()
            if _shareholding_local_name(child.tag).lower() in {"explicitmember", "typedmember"}
        )
        if pd.isna(end):
            continue
        duration_days = (pd.Timestamp(end) - pd.Timestamp(start)).days if not pd.isna(start) else None
        contexts[context_id] = {
            "start": None if pd.isna(start) else pd.Timestamp(start).normalize(),
            "end": pd.Timestamp(end).normalize(),
            "duration_days": duration_days,
            "dimensions": dimension_count,
        }

    mapping: dict[str, tuple[str, ...]] = {
        # Income statement
        "Total Revenue": ("revenuefromoperations", "totalrevenue", "revenue"),
        "Other Income": ("otherincome",),
        "Total Expenses": ("totalexpenses", "totalexpenditure"),
        "EBITDA": ("profitbeforedepreciationamortisationandtax", "profitbeforedepreciationandamortisationandtax", "ebitda"),
        "Depreciation And Amortization": ("depreciationandamortisationexpense", "depreciationamortisationexpense", "depreciationexpense"),
        "Interest Expense": ("financecosts", "interestexpense", "financecost"),
        "Profit Before Tax": ("profitbeforetax",),
        "Tax Provision": ("taxexpense", "taxexpenses", "totaltaxexpense"),
        "Net Income": ("profitforperiod", "profitfortheperiod", "profitaftertax", "netprofit"),
        "Basic EPS": ("earningspersharebasic", "basicearningspershare", "earningspershare"),
        "Diluted EPS": ("earningspersharediluted", "dilutedearningspershare"),
        "Operating Income": ("operatingprofit", "profitbeforefinancecosts", "profitfromoperations"),
        # Balance sheet
        "Total Assets": ("totalassets",),
        "Current Assets": ("totalcurrentassets", "currentassets"),
        "Current Liabilities": ("totalcurrentliabilities", "currentliabilities"),
        "Stockholders Equity": ("totalequity", "totalstockholdersequity", "equityattributabletoownersofparent", "total equity"),
        "Long Term Debt": ("noncurrentborrowings", "longtermborrowings", "longtermdebt"),
        "Current Debt": ("currentborrowings", "shorttermborrowings", "currentdebt"),
        "Total Debt": ("totalborrowings", "totaldebt"),
        "Cash And Cash Equivalents": ("cashandcashequivalents", "cashcash equivalents", "cashandcashequivalentsandbankbalances"),
        # Cash flow
        "Operating Cash Flow": ("cashflowsfromusedinoperatingactivities", "netcashfromoperatingactivities", "cashgeneratedfromoperations"),
        "Capital Expenditure": ("purchaseofpropertyplantandequipment", "capitalexpenditure", "purchaseofpropertyplantandequipmentintangibleassets"),
        "Free Cash Flow": ("freecashflow",),
    }
    statement_groups = {
        "Income statement": {
            "Total Revenue", "Other Income", "Total Expenses", "EBITDA",
            "Depreciation And Amortization", "Interest Expense", "Profit Before Tax",
            "Tax Provision", "Net Income", "Basic EPS", "Diluted EPS", "Operating Income",
        },
        "Balance sheet": {
            "Total Assets", "Current Assets", "Current Liabilities", "Stockholders Equity",
            "Long Term Debt", "Current Debt", "Total Debt", "Cash And Cash Equivalents",
        },
        "Cash flow": {"Operating Cash Flow", "Capital Expenditure", "Free Cash Flow"},
    }
    output: dict[str, dict[str, float]] = {name: {} for name in statement_groups}
    frequency_key = str(frequency or "quarterly").casefold()

    facts_by_metric: dict[str, list[tuple[pd.Timestamp, int, int, float]]] = {name: [] for name in mapping}
    for fact in root.iter():
        context_id = str(fact.attrib.get("contextRef", "")).strip()
        context = contexts.get(context_id)
        if not context:
            continue
        fact_name = _shareholding_normalise_name(fact.tag)
        value = _financial_xbrl_value(fact)
        if not np.isfinite(value):
            continue
        for metric, aliases in mapping.items():
            if any(fact_name == alias or fact_name.startswith(alias) for alias in aliases):
                duration = context["duration_days"]
                facts_by_metric[metric].append((
                    context["end"], int(context["dimensions"]),
                    int(duration) if duration is not None else 0, float(value),
                ))
                break

    for metric, facts in facts_by_metric.items():
        if not facts:
            continue
        is_balance = metric in statement_groups["Balance sheet"]
        if is_balance:
            candidates = [row for row in facts if row[2] == 0]
        else:
            if frequency_key.startswith("q"):
                # Three-month reporting periods only. Half-year / nine-month
                # cumulative contexts are deliberately excluded; summing those
                # across four filings would double-count earlier quarters.
                candidates = [row for row in facts if 70 <= row[2] <= 120]
            else:
                candidates = [row for row in facts if 250 <= row[2] <= 430]
        if not candidates:
            continue
        # For a given period-end, favour contexts with fewer explicit dimensions.
        by_end: dict[pd.Timestamp, list[tuple[pd.Timestamp, int, int, float]]] = {}
        for row in candidates:
            by_end.setdefault(row[0], []).append(row)
        for period_end, rows in by_end.items():
            min_dimensions = min(row[1] for row in rows)
            best = [row for row in rows if row[1] == min_dimensions]
            # Multiple facts can remain at the same dimensional depth. The
            # largest-magnitude fact is selected only among matching aliases;
            # no aggregation across segments or duplicate contexts is made.
            chosen = max(best, key=lambda row: abs(row[3]))
            group = next(name for name, metrics in statement_groups.items() if metric in metrics)
            output[group].setdefault(metric, {})[str(period_end.date())] = chosen[3]

    for group in output:
        # Convert nested metric->period values into a consistent row->period frame.
        output[group] = {
            metric: values for metric, values in output[group].items()
            if isinstance(values, dict)
        }
    seen_periods = sorted({period for group in output.values() for values in group.values() for period in values})
    return output, seen_periods


def _nse_financial_results_rows(opener: Any, base_url: str, user_agent: str, symbol: str, frequency: str) -> list[dict[str, Any]]:
    from_date, to_date = _corporate_date_window(5 if str(frequency).lower().startswith("a") else 3)
    params = {
        "index": "equities",
        "period": "Annual" if str(frequency).lower().startswith("a") else "Quarterly",
        "symbol": symbol,
        "from_date": from_date,
        "to_date": to_date,
    }
    query = urlencode({key: value for key, value in params.items() if value})
    url = f"{base_url}/api/corporates-financial-results?{query}"
    page = base_url + "/companies-listing/corporate-filings-financial-results"
    body = _shareholding_download(opener, url, user_agent, page, 8 * 1024 * 1024)
    rows = _shareholding_extract_rows(json.loads(body.decode("utf-8-sig", errors="replace")))
    output = []
    for row in rows:
        row_symbol = str(_corporate_pick(row, "symbol", "tradingSymbol", "companySymbol", default="")).upper()
        if row_symbol and row_symbol != symbol.upper():
            continue
        output.append(row)
    return output


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def fetch_nse_financial_statements(symbol: str, frequency: str = "quarterly", reporting_basis: str = "standalone") -> dict[str, pd.DataFrame]:
    """Fetch official NSE results filings and extract a same-basis statement set.

    This reads public NSE website filing feeds/XBRL links, not a guaranteed
    third-party API. If NSE changes its website response format, the adapter
    fails closed and the risk pipeline can use Yahoo Finance as a fallback.
    """
    raw_symbol = str(symbol or "").strip().upper()
    if not raw_symbol:
        return {label: pd.DataFrame() for label in ("Income statement", "Balance sheet", "Cash flow")}
    clean = raw_symbol.removesuffix(".NS").removesuffix(".BO")
    if raw_symbol.endswith(".BO"):
        identity = _get_secondary_company_fundamentals(raw_symbol) or {}
        crosswalk = resolve_nse_security_for_stock(raw_symbol, identity)
        clean = str(crosswalk.get("symbol") or "").strip().upper()
    clean = re.sub(r"[^A-Z0-9&_-]", "", clean)
    empty = {label: pd.DataFrame() for label in ("Income statement", "Balance sheet", "Cash flow")}
    if not clean:
        return empty

    desired_basis = "consolidated" if str(reporting_basis).lower().startswith("c") else "standalone"
    endpoint_errors: list[str] = []
    for base_url in _NSE_SHAREHOLDING_API_BASES:
        try:
            opener, user_agent = _shareholding_open_nse_session(base_url)
            filings = _nse_financial_results_rows(opener, base_url, user_agent, clean, frequency)
            if not filings:
                endpoint_errors.append(f"{base_url}: no filing rows")
                continue
            prepared = []
            for row in filings:
                basis = _financial_result_basis(row)
                if basis != desired_basis:
                    continue
                period_end_raw = _corporate_pick(
                    row, "periodEnd", "periodEnded", "period_ended", "periodEndDate", "date",
                )
                period_end = pd.to_datetime(period_end_raw, errors="coerce", dayfirst=True)
                if pd.isna(period_end):
                    continue
                filing_date_raw = _corporate_pick(
                    row, "broadcastDateTime", "broadcastDate", "broadcast_date",
                    "submissionDate", "filingDate", "dateTime",
                )
                filing_date = pd.to_datetime(filing_date_raw, errors="coerce", dayfirst=True)
                xbrl_value = _corporate_pick(
                    row, "xbrl", "xbrlUrl", "xbrlURL", "xbrlFileLink", "xbrlFileUrl", "downloadUrl", "attachment",
                )
                xbrl_url = _shareholding_official_url(xbrl_value)
                if not xbrl_url:
                    continue
                prepared.append((
                    pd.Timestamp(period_end).normalize(),
                    pd.Timestamp(filing_date) if not pd.isna(filing_date) else pd.NaT,
                    xbrl_url, row,
                ))
            prepared.sort(key=lambda item: (item[0], item[1]), reverse=True)
            if not prepared:
                endpoint_errors.append(f"{base_url}: no XBRL filings for {desired_basis}")
                continue

            collected: dict[str, dict[str, dict[str, float]]] = {
                "Income statement": {}, "Balance sheet": {}, "Cash flow": {},
            }
            filing_records = []
            # Keep the most recent 12 filings, enough for 3 years of quarterly
            # TTM checks or 5 years of annual fallback without hammering NSE.
            limit = 12 if str(frequency).lower().startswith("q") else 6
            seen_periods: set[str] = set()
            for period_end, filing_date, xbrl_url, row in prepared:
                period_key = str(period_end.date())
                if period_key in seen_periods:
                    continue
                seen_periods.add(period_key)
                try:
                    blob = _shareholding_download(opener, xbrl_url, user_agent,
                        base_url + "/companies-listing/corporate-filings-financial-results", 20 * 1024 * 1024)
                    parsed, parsed_periods = _parse_nse_financial_xbrl(blob, frequency)
                except Exception:
                    continue
                for group, metrics in parsed.items():
                    for metric, values in metrics.items():
                        value = values.get(period_key)
                        # XBRL report contexts can have an end date different
                        # from the filing row; keep only facts for this report.
                        if value is None and values:
                            closest = min(values, key=lambda key: abs((pd.Timestamp(key) - period_end).days))
                            if abs((pd.Timestamp(closest) - period_end).days) <= 4:
                                value = values[closest]
                        if value is not None:
                            collected[group].setdefault(metric, {})[period_key] = float(value)
                extracted_values: dict[str, dict[str, float]] = {}
                for group, metrics in parsed.items():
                    for metric, values in metrics.items():
                        if period_key in values:
                            extracted_values.setdefault(group, {})[metric] = float(values[period_key])
                filing_records.append({
                    "period_end": period_key,
                    "filing_date": None if pd.isna(filing_date) else pd.Timestamp(filing_date).isoformat(),
                    "source": "NSE",
                    "basis": desired_basis,
                    "frequency": "annual" if str(frequency).lower().startswith("a") else "quarterly",
                    "source_url": xbrl_url,
                    "record_id": str(_corporate_pick(row, "recordId", "record_id", "id", default="")),
                    # Hash the actual XBRL payload, not only the exchange-list row:
                    # revised filings can retain the same record id and URL.
                    "content_sha256": hashlib.sha256(blob).hexdigest(),
                    "extracted_values": extracted_values,
                })
                if len(filing_records) >= limit:
                    break

            output = {}
            for group, metric_map in collected.items():
                frame = pd.DataFrame.from_dict(metric_map, orient="index")
                if not frame.empty:
                    frame.columns = pd.to_datetime(frame.columns, errors="coerce")
                    frame = frame.loc[:, ~pd.isna(frame.columns)].sort_index(axis=1, ascending=False)
                    frame.attrs.update({
                        "source": "NSE official corporate financial-results filing",
                        "reporting_basis": desired_basis,
                        "frequency": "annual" if str(frequency).lower().startswith("a") else "quarterly",
                        "source_url": _NSE_FINANCIAL_RESULTS_PAGE,
                        "filing_records": filing_records,
                        "latest_period_end": str(max(pd.Timestamp(col) for col in frame.columns).date()),
                    })
                output[group] = frame
            if statement_bundle_complete(output):
                return output
            # Keep a partial official set for diagnostics, but the caller will
            # refuse to mix it with another accounting basis and may fall back.
            if any(not frame.empty for frame in output.values()):
                return output
        except Exception as exc:
            endpoint_errors.append(f"{base_url}: {type(exc).__name__}")
    return empty


@st.cache_data(ttl=1800, max_entries=256, show_spinner=False)
def _get_yahoo_statement_bundle(symbol: str, frequency: str = "quarterly") -> dict[str, pd.DataFrame]:
    """Free fallback statements from Yahoo; Yahoo does not reliably label basis."""
    raw_symbol = str(symbol or "").strip().upper()
    candidates = [raw_symbol]
    if raw_symbol.endswith(".BO"):
        identity = _get_secondary_company_fundamentals(raw_symbol) or {}
        crosswalk = resolve_nse_security_for_stock(raw_symbol, identity)
        nse_symbol = str(crosswalk.get("symbol") or "").strip().upper()
        if nse_symbol:
            candidates.append(nse_symbol + ".NS")
    quarterly = str(frequency).lower().startswith("q")
    attrs = {
        "Income statement": "quarterly_income_stmt" if quarterly else "income_stmt",
        "Balance sheet": "quarterly_balance_sheet" if quarterly else "balance_sheet",
        "Cash flow": "quarterly_cashflow" if quarterly else "cashflow",
    }
    for candidate in candidates:
        output = {}
        try:
            ticker = yf.Ticker(candidate)
        except Exception:
            continue
        for label, attr in attrs.items():
            try:
                frame = getattr(ticker, attr)
                if not isinstance(frame, pd.DataFrame):
                    frame = pd.DataFrame()
            except Exception:
                frame = pd.DataFrame()
            if not frame.empty:
                frame = frame.copy()
                frame.attrs.update({
                    "source": "Yahoo Finance (secondary fallback)",
                    "reporting_basis": "provider-unspecified",
                    "frequency": "quarterly" if quarterly else "annual",
                    "source_url": f"https://finance.yahoo.com/quote/{candidate}/financials/",
                    "filing_date_status": "not exposed by Yahoo Finance",
                })
            output[label] = frame
        if statement_bundle_risk_usable(output):
            return output
    return {label: pd.DataFrame() for label in attrs}


def get_risk_statement_bundle(symbol: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, pd.DataFrame]]:
    """NSE-first, whole-basis selection, strict four-quarter TTM and free Yahoo fallback.

    A dated income statement is the minimum needed to calculate income-based risk
    metrics. Balance-sheet data is required for balance-sheet ratios when available;
    cash-flow is optional and its metrics remain missing if four valid quarters are
    not present. This avoids rejecting usable NSE results solely because their XBRL
    cash-flow section is absent or reported on a different cumulative basis.
    """
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    selected_quarterly: dict[str, pd.DataFrame] = {}
    selected_annual: dict[str, pd.DataFrame] = {}
    basis_meta: dict[str, Any] = {}

    for frequency in ("quarterly", "annual"):
        standalone = fetch_nse_financial_statements(symbol, frequency, "standalone")
        consolidated = fetch_nse_financial_statements(symbol, frequency, "consolidated")
        chosen, basis, status = choose_reporting_basis(
            standalone, consolidated,
            max_age_days=DEFAULT_FRESHNESS_DAYS,
            materially_newer_days=30,
            today=today,
        )
        # Fall back to Yahoo only if the selected official basis is unavailable or
        # stale. Accept an income-led Yahoo bundle even if its cash-flow frame is empty.
        if basis == "unavailable" or not statement_bundle_risk_usable(chosen) or bool(status.get("stale")):
            yahoo = _get_yahoo_statement_bundle(symbol, frequency)
            if statement_bundle_risk_usable(yahoo):
                latest = latest_risk_statement_period(yahoo)
                age = (today - latest).days if latest is not None else float("inf")
                yahoo_is_fresh = age <= DEFAULT_FRESHNESS_DAYS
                if yahoo_is_fresh and (
                    not statement_bundle_risk_usable(chosen) or bool(status.get("stale"))
                ):
                    chosen = yahoo
                    basis = "provider-unspecified"
                    status = {
                        "complete": statement_bundle_complete(yahoo),
                        "risk_usable": True,
                        "stale": False,
                        "period_end": str(latest.date()) if latest is not None else None,
                        "age_days": age,
                        "cash_flow_available": isinstance(yahoo.get("Cash flow"), pd.DataFrame) and not yahoo.get("Cash flow").empty,
                        "reason": "NSE statements unavailable/stale; fresher free Yahoo income-led fallback selected. Yahoo does not expose a dependable accounting-basis or filing-date field.",
                    }
        if frequency == "quarterly":
            selected_quarterly = chosen
        else:
            selected_annual = chosen
        basis_meta[frequency] = {**status, "reporting_basis": basis}

    ttm_bundle, ttm_meta = build_ttm_statement_bundle(selected_quarterly)
    quarterly_status = basis_meta.get("quarterly", {})
    if ttm_meta.get("complete") and not quarterly_status.get("stale", True):
        source = next((str(frame.attrs.get("source")) for frame in ttm_bundle.values() if frame.attrs.get("source")), "NSE/Yahoo source")
        period_end = ttm_meta.get("period_end")
        filing_date = next((
            record.get("filing_date")
            for frame in selected_quarterly.values()
            for record in frame.attrs.get("filing_records", [])
            if record.get("period_end") == period_end
        ), None)
        return ttm_bundle, {
            "source": source,
            "frequency": "TTM from quarterly filings",
            "reporting_basis": quarterly_status.get("reporting_basis", "unavailable"),
            "period_end": period_end,
            "filing_date": filing_date,
            "freshness_days": quarterly_status.get("age_days"),
            "stale": False,
            "ttm": ttm_meta,
            "basis_selection": basis_meta,
            "filing_records": next((frame.attrs.get("filing_records", []) for frame in selected_quarterly.values() if frame.attrs.get("filing_records")), []),
            "source_url": next((frame.attrs.get("source_url") for frame in selected_quarterly.values() if frame.attrs.get("source_url")), ""),
            "filing_date_status": next((frame.attrs.get("filing_date_status") for frame in selected_quarterly.values() if frame.attrs.get("filing_date_status")), "available on official filing records"),
            "statement_completeness": {
                "income": not ttm_bundle["Income statement"].empty,
                "balance_sheet": not ttm_bundle["Balance sheet"].empty,
                "cash_flow": not ttm_bundle["Cash flow"].empty,
            },
        }, selected_quarterly

    annual_meta = basis_meta.get("annual", {})
    if statement_bundle_risk_usable(selected_annual) and not annual_meta.get("stale", True):
        selected_annual = align_balance_sheet_to_income_period(selected_annual)
        return selected_annual, {
            "source": next((str(frame.attrs.get("source")) for frame in selected_annual.values() if frame.attrs.get("source")), "NSE/Yahoo source"),
            "frequency": "annual fallback",
            "reporting_basis": annual_meta.get("reporting_basis", "unavailable"),
            "period_end": annual_meta.get("period_end"),
            "filing_date": next((record.get("filing_date") for frame in selected_annual.values() for record in frame.attrs.get("filing_records", []) if record.get("period_end") == annual_meta.get("period_end")), None),
            "freshness_days": annual_meta.get("age_days"),
            "stale": False,
            "ttm": ttm_meta,
            "basis_selection": basis_meta,
            "filing_records": next((frame.attrs.get("filing_records", []) for frame in selected_annual.values() if frame.attrs.get("filing_records")), []),
            "source_url": next((frame.attrs.get("source_url") for frame in selected_annual.values() if frame.attrs.get("source_url")), ""),
            "filing_date_status": next((frame.attrs.get("filing_date_status") for frame in selected_annual.values() if frame.attrs.get("filing_date_status")), "available on official filing records"),
            "statement_completeness": {
                "income": not selected_annual.get("Income statement", pd.DataFrame()).empty,
                "balance_sheet": not selected_annual.get("Balance sheet", pd.DataFrame()).empty,
                "cash_flow": not selected_annual.get("Cash flow", pd.DataFrame()).empty,
            },
        }, selected_quarterly

    quarterly_end = latest_risk_statement_period(selected_quarterly)
    annual_end = latest_risk_statement_period(selected_annual)
    diagnostic_candidates = []
    for label, end, meta in (
        ("quarterly", quarterly_end, quarterly_status),
        ("annual", annual_end, annual_meta),
    ):
        if end is not None:
            diagnostic_candidates.append((end, label, meta))
    if diagnostic_candidates:
        diagnostic_end, diagnostic_frequency, diagnostic_meta = max(diagnostic_candidates, key=lambda row: row[0])
        diagnostic_period_end = str(diagnostic_end.date())
        diagnostic_age = period_age_days(diagnostic_end, today)
        diagnostic_basis = str(diagnostic_meta.get("reporting_basis", "unavailable"))
    else:
        diagnostic_frequency = "unavailable"
        diagnostic_period_end = None
        diagnostic_age = None
        diagnostic_basis = "unavailable"
    if quarterly_status.get("risk_usable") and not quarterly_status.get("stale") and not ttm_meta.get("complete"):
        unavailable_reason = (
            "Fresh quarterly income data exists, but four consecutive quarters are not available for strict TTM. "
            "The annual fallback is not fresh enough to use within the 120-day reporting-period limit."
        )
    else:
        unavailable_reason = (
            "No fresh dated income-statement set was available within 120 days from NSE or free Yahoo fallback. "
            "Unmatched balance sheets are omitted; cash-flow statements are optional."
        )
    return {label: pd.DataFrame() for label in STATEMENT_LABELS}, {
        "source": "No fresh risk-usable statement set",
        "frequency": diagnostic_frequency if diagnostic_frequency != "unavailable" else "unavailable",
        "reporting_basis": diagnostic_basis,
        "period_end": diagnostic_period_end,
        "filing_date": None,
        "freshness_days": diagnostic_age,
        "stale": True,
        "ttm": ttm_meta,
        "basis_selection": basis_meta,
        "diagnostics": {
            "quarterly_period_end": str(quarterly_end.date()) if quarterly_end is not None else None,
            "annual_period_end": str(annual_end.date()) if annual_end is not None else None,
            "quarterly_reason": ttm_meta.get("reason"),
            "quarterly_basis_reason": quarterly_status.get("reason"),
            "annual_basis_reason": annual_meta.get("reason"),
        },
        "warning": unavailable_reason,
    }, selected_quarterly



def clean_ohlcv_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize and validate OHLCV bars before any chart or calculation uses them.

    Invalid candle geometry (for example High below Open/Close) creates long
    vertical wicks and distorted axes. Such rows are dropped, never repaired by
    forward-filling or inventing prices.
    """
    required = ["Open", "High", "Low", "Close", "Volume"]
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame(columns=required)
    data = frame.copy()
    data = data.rename(columns={column: str(column).title() for column in data.columns})
    if not set(required).issubset(data.columns):
        return pd.DataFrame(columns=required)
    try:
        data.index = pd.to_datetime(data.index, errors="coerce")
        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_localize(None)
    except Exception:
        return pd.DataFrame(columns=required)
    data = data.loc[~pd.isna(data.index), required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data = data.loc[(data[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if data.empty:
        return pd.DataFrame(columns=required)
    body_high = data[["Open", "Close"]].max(axis=1)
    body_low = data[["Open", "Close"]].min(axis=1)
    valid_geometry = (
        (data["High"] >= body_high)
        & (data["Low"] <= body_low)
        & (data["High"] >= data["Low"])
        & (data["Volume"].fillna(0) >= 0)
    )
    data = data.loc[valid_geometry]
    data["Volume"] = data["Volume"].fillna(0)
    data = data.loc[~data.index.duplicated(keep="last")].sort_index()
    return data[required]


def _history_from_yfinance_download(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Fallback to yf.download and normalize either flat or MultiIndex columns."""
    try:
        downloaded = yf.download(
            tickers=[str(symbol)], period=period, interval=interval,
            auto_adjust=False, actions=False, progress=False, threads=False,
            group_by="column", timeout=25,
        )
        if downloaded is None or downloaded.empty:
            return pd.DataFrame()
        frame = downloaded.copy()
        if isinstance(frame.columns, pd.MultiIndex):
            extracted: dict[str, pd.Series] = {}
            for field in ("Open", "High", "Low", "Close", "Volume"):
                matches = [
                    column for column in frame.columns
                    if any(str(part).strip().lower() == field.lower() for part in column)
                ]
                if matches:
                    series = frame[matches[0]]
                    if isinstance(series, pd.DataFrame):
                        series = series.iloc[:, 0]
                    extracted[field] = series
            frame = pd.DataFrame(extracted, index=downloaded.index)
        return clean_ohlcv_frame(frame)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_kotak_equity_master(consumer_key: str) -> pd.DataFrame:
    """Cache Kotak NSE/BSE cash instrument masters for search, quotes and candles."""
    if not str(consumer_key or "").strip():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for segment in kotak_neo_equity.CASH_SEGMENTS:
        try:
            frame = kotak_neo_equity.download_master_csv(consumer_key, segment)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                frames.append(frame)
        except Exception as exc:
            failures.append(f"{segment}: {exc.__class__.__name__}: {exc}")
    master = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not master.empty:
        master = master.drop_duplicates(["exchange_segment", "instrument_token"], keep="last")
        master.attrs["provider_warnings"] = failures
        return master.reset_index(drop=True)
    raise kotak_neo_equity.KotakNeoEquityError(
        "Kotak Neo returned no NSE/BSE cash instrument master. " + "; ".join(failures[:2])
    )


@st.cache_data(ttl=15, show_spinner=False)
def _cached_kotak_equity_quote(consumer_key: str, symbol: str) -> dict[str, Any]:
    """Read a single latest quote from Kotak Neo; never places an order."""
    if not consumer_key:
        return {}
    try:
        master = _cached_kotak_equity_master(consumer_key)
        return kotak_neo_equity.quote_for_symbol(consumer_key, master, symbol)
    except Exception:
        return {}


def get_market_quote(symbol: str) -> dict[str, Any]:
    """Kotak live quote first, Yahoo Ticker.info as a secondary fallback."""
    try:
        canonical = normalize_symbol(symbol)
    except ValueError:
        return {}

    key = get_kotak_neo_consumer_key()
    if key:
        try:
            quote = _cached_kotak_equity_quote(key, canonical)
            if quote and quote.get("ltp") is not None:
                return quote
        except Exception:
            # Kotak unavailable / symbol not in cash master: try the secondary provider.
            pass

    try:
        info = yf.Ticker(canonical).info
        if isinstance(info, dict):
            return {
                "canonical_symbol": canonical,
                "ltp": safe_num(info.get("currentPrice") or info.get("regularMarketPrice")),
                "change_pct": safe_num(info.get("regularMarketChangePercent")),
                "open": safe_num(info.get("open")),
                "high": safe_num(info.get("dayHigh")),
                "low": safe_num(info.get("dayLow")),
                "close": safe_num(info.get("previousClose")),
                "volume": safe_num(info.get("volume")),
                "data_source": "Yahoo Finance (secondary fallback)",
            }
    except Exception:
        pass
    return {}


# Long-range chart windows deliberately use Yahoo Finance directly. Kotak Neo
# remains primary for short/medium-range quotes and candles, while Yahoo is the
# designated source for 3Y, 5Y, All and Custom Range chart requests.
YAHOO_LONG_RANGE_PERIODS = frozenset({"3y", "5y", "max", "all", "custom", "custom range"})


def history_period_uses_yahoo(period: str) -> bool:
    """Return True for chart windows that are explicitly assigned to Yahoo."""
    return str(period or "").strip().lower() in YAHOO_LONG_RANGE_PERIODS


@st.cache_data(ttl=300, show_spinner=False)
def _get_equity_history_cached(symbol: str, period: str, interval: str, consumer_key: str = "") -> pd.DataFrame:
    """Kotak Neo for regular windows; Yahoo is primary for 3Y/5Y/All/custom ranges and fallback otherwise."""
    yahoo_long_range = history_period_uses_yahoo(period)

    # Do not call Kotak at all for long-range windows explicitly assigned to Yahoo.
    if consumer_key and not yahoo_long_range:
        try:
            master = _cached_kotak_equity_master(consumer_key)
            instrument = kotak_neo_equity.find_instrument(master, symbol)
            if instrument:
                kotak_frame = kotak_neo_equity.fetch_historical(
                    consumer_key, instrument, period=period, interval=interval
                )
                cleaned_kotak = clean_ohlcv_frame(kotak_frame)
                if not cleaned_kotak.empty:
                    cleaned_kotak.attrs["data_source"] = "Kotak Neo (primary)"
                    return cleaned_kotak
        except Exception:
            # A provider outage, unsupported index token or missing entitlement
            # falls through to Yahoo. Diagnostics remain available in Settings.
            pass

    # Yahoo is deliberately primary for long-range chart windows; otherwise it
    # is only a secondary fallback when Kotak has no usable result.
    yahoo_source = (
        "Yahoo Finance (long-range chart provider)"
        if yahoo_long_range else "Yahoo Finance (secondary fallback)"
    )
    try:
        frame = yf.Ticker(symbol).history(
            period=period, interval=interval, auto_adjust=False, actions=False,
        )
        cleaned = clean_ohlcv_frame(frame)
        if not cleaned.empty:
            cleaned.attrs["data_source"] = yahoo_source
            return cleaned
    except Exception:
        pass
    fallback = _history_from_yfinance_download(symbol, period, interval)
    if not fallback.empty:
        fallback.attrs["data_source"] = yahoo_source
    return fallback



def get_history(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Fetch NSE/BSE OHLCV: Kotak for normal windows, Yahoo for 3Y/5Y/All/custom."""
    if not symbol or not str(symbol).strip():
        return pd.DataFrame()
    try:
        canonical = normalize_symbol(symbol)
    except ValueError:
        return pd.DataFrame()
    normalized_period = str(period or "2y").strip()
    if normalized_period.lower() in {"all", "custom", "custom range"}:
        normalized_period = "max"
    consumer_key = get_kotak_neo_consumer_key()
    return _get_equity_history_cached(canonical, normalized_period, str(interval), consumer_key)



@st.cache_data(ttl=120, show_spinner=False)
def get_index_quote_summary(symbol: str) -> tuple[float | None, float | None, float | None]:
    """Return provider-sourced latest level, point change and percent change."""
    if not symbol:
        return None, None, None
    try:
        frame = get_history(symbol, "5d")
        if frame is None or frame.empty or "Close" not in frame:
            return None, None, None
        close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if close.empty:
            return None, None, None
        latest = float(close.iloc[-1])
        if len(close) < 2 or float(close.iloc[-2]) == 0:
            return latest, None, None
        change = latest - float(close.iloc[-2])
        percent = change / float(close.iloc[-2]) * 100.0
        return latest, change, percent
    except Exception:
        return None, None, None


def render_market_index_ticker_ribbon() -> None:
    """Render a crisp, fixed top ribbon on every app page using the first four homepage pins."""
    pinned_names = get_dashboard_index_preferences()
    items = pinned_names[:4]
    if not items:
        items = DASHBOARD_INDEX_DEFAULTS[:4]

    ticker_items: list[str] = []
    for name in items:
        symbol = INDEXES.get(name)
        latest, change, percent = get_index_quote_summary(symbol or "")
        safe_name = (str(name).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        if latest is None:
            value_text, change_text, change_class = "—", "Quote unavailable", "neutral"
        else:
            value_text = f"{latest:,.2f}"
            if change is None or percent is None:
                change_text, change_class = "Change unavailable", "neutral"
            else:
                change_text = f"{change:+,.2f} ({percent:+.2f}%)"
                change_class = "positive" if change >= 0 else "negative"
        ticker_items.append(
            f"<div class='sv-ticker-item'>"
            f"<span class='sv-ticker-name'>{safe_name}</span>"
            f"<strong class='sv-ticker-value {change_class}'>{value_text}</strong>"
            f"<span class='sv-ticker-change {change_class}'>{change_text}</span>"
            f"</div>"
        )

    track = "".join(ticker_items)
    st.markdown(
        "<style>"
        ".block-container{padding-top:3.8rem!important;}"
        ".sv-market-ticker{height:36px;width:100vw;position:fixed;top:0;left:0;right:0;z-index:999999;"
        "overflow:hidden;border:1px solid #2c394b;border-left:0;border-right:0;border-radius:0;"
        "background:#111a26;box-shadow:0 2px 8px rgba(0,0,0,.28);opacity:1;filter:none;backdrop-filter:none;margin:0;padding:0;}"
        ".sv-market-ticker-track{display:flex;align-items:center;height:100%;width:max-content;animation:svTickerMove 68s linear infinite;}"
        ".sv-market-ticker:hover .sv-market-ticker-track{animation-play-state:paused;}"
        ".sv-ticker-item{height:100%;display:flex;align-items:center;gap:12px;white-space:nowrap;padding:0 20px;"
        "border-right:1px solid #2c394b;min-width:245px;}"
        ".sv-ticker-name{font-size:.69rem;font-weight:850;letter-spacing:.055em;color:#c0ccda;text-transform:uppercase;}"
        ".sv-ticker-value{font-family:'DM Mono',monospace;font-size:.78rem;font-weight:750;}"
        ".sv-ticker-value.positive{color:#32B58D}.sv-ticker-value.negative{color:#EF777D}.sv-ticker-value.neutral{color:#91A0B4}"
        ".sv-ticker-change{font-family:'DM Mono',monospace;font-size:.69rem;font-weight:650;}"
        ".sv-ticker-change.positive{color:#32B58D}.sv-ticker-change.negative{color:#EF777D}.sv-ticker-change.neutral{color:#91A0B4}"
        "@keyframes svTickerMove{0%{transform:translateX(0)}100%{transform:translateX(-50%)}}"
        "@media(prefers-reduced-motion:reduce){.sv-market-ticker-track{animation:none;}}"
        "</style>"
        f"<div class='sv-market-ticker sv-market-ticker-fixed' aria-label='Market index ticker'><div class='sv-market-ticker-track'>{track}{track}</div></div>",
        unsafe_allow_html=True,
    )


def render_index_quote_selector(options: list[dict[str, str]], selected: str, key: str) -> str:
    """Render quote dropdown whose gains/losses remain individually colour-coded."""
    result = sv_index_quote_select_component(
        options=options, selected=selected, key=key, default=selected, height=54,
    )
    names = {str(item.get("name", "")) for item in options}
    return str(result) if isinstance(result, str) and result in names else selected


def process_dashboard_pin_order_event(event: Any, current_pins: list[str]) -> bool:
    """Apply one drag/drop or remove event, with duplicate-event protection."""
    if not isinstance(event, dict):
        return False
    event_id = str(event.get("event_id", ""))
    if not event_id or st.session_state.get("sv_pin_order_last_event_id") == event_id:
        return False
    st.session_state["sv_pin_order_last_event_id"] = event_id
    action = event.get("action")
    if action == "reorder":
        candidate = [str(name) for name in event.get("items", [])]
        if len(candidate) == len(current_pins) and len(set(candidate)) == len(candidate) and set(candidate) == set(current_pins):
            if candidate != current_pins:
                save_dashboard_index_preferences(candidate)
                return True
    elif action == "remove":
        name = str(event.get("name", ""))
        if name in current_pins:
            ok, _message = toggle_dashboard_index_pin(name)
            return bool(ok)
    return False


def render_market_performance_comparison() -> None:
    """Render three premium index comparison selectors and the comparison chart."""
    panel("Market performance", "Compare up to three indices. The chart shows percentage change and actual index points on hover.")
    all_comparable = [
        name for group in INDEX_CATALOG.values() for name, symbol in group.items()
        if symbol and "OFFICIAL INDEX" not in name.upper()
    ]
    defaults = [name for name in ["NIFTY 50", "NIFTY BANK", "NIFTY IT"] if name in all_comparable]
    legacy = st.session_state.get("sv_overview_selected_indices", defaults)
    if not isinstance(legacy, list):
        legacy = defaults
    slot_keys = [f"sv_index_compare_slot_{i}" for i in range(1, 4)]
    for i, key in enumerate(slot_keys):
        if key not in st.session_state:
            st.session_state[key] = legacy[i] if i < len(legacy) and legacy[i] in all_comparable else (defaults[i] if i < len(defaults) else "")

    compare_columns = st.columns(3, gap="small")
    selected_slots: list[str] = []
    for i, (column, key) in enumerate(zip(compare_columns, slot_keys)):
        current_value = st.session_state.get(key, "")
        other_values = {
            st.session_state.get(other_key)
            for other_key in slot_keys if other_key != key
            and st.session_state.get(other_key) in all_comparable
        }
        options = [""] + [name for name in all_comparable if name not in other_values]
        if current_value not in options:
            current_value = ""
            st.session_state[key] = ""
        with column:
            with st.container(border=True):
                st.markdown(f"<div class='sv-compare-heading'>Comparison {i + 1}</div>", unsafe_allow_html=True)
                value = st.selectbox(
                    f"Comparison index {i + 1}", options=options,
                    index=options.index(current_value), key=key,
                    format_func=lambda item: "Select an index" if not item else item,
                    label_visibility="collapsed",
                )
                selected_slots.append(value)

    selected_indexes = [name for name in selected_slots if name in all_comparable]
    st.session_state["sv_overview_selected_indices"] = selected_indexes
    overview_period = segmented_choice(
        "Comparison period", ["1M", "3M", "6M", "1Y", "3Y", "5Y"], "1Y",
        "sv_index_performance_period",
    )
    overview_period_map = {"1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y", "3Y": "3y", "5Y": "5y"}
    overview_returns: dict[str, pd.Series] = {}
    overview_points: dict[str, pd.Series] = {}
    for index_name in selected_indexes:
        index_ticker = INDEXES.get(index_name)
        if not index_ticker:
            continue
        index_history = get_history(index_ticker, overview_period_map[overview_period])
        if index_history is None or index_history.empty or "Close" not in index_history:
            continue
        close_points = pd.to_numeric(index_history["Close"], errors="coerce").dropna()
        if len(close_points) > 1 and float(close_points.iloc[0]) != 0:
            overview_points[index_name] = close_points
            overview_returns[index_name] = (close_points / float(close_points.iloc[0]) - 1.0) * 100.0

    if overview_returns:
        comparison_fig = go.Figure()
        palette = [C["blue"], C["red"], C["accent"]]
        for trace_no, (index_name, return_series) in enumerate(overview_returns.items()):
            points = overview_points[index_name].reindex(return_series.index)
            comparison_fig.add_trace(go.Scatter(
                x=return_series.index, y=return_series.values, customdata=points.to_numpy(),
                name=index_name, mode="lines",
                line=dict(color=palette[trace_no % len(palette)], width=2.5), connectgaps=False,
                hovertemplate=("<b>%{fullData.name}</b><br>Date: %{x|%d %b %Y}<br>"
                               "Index points: %{customdata:,.2f}<br>"
                               "Period change: %{y:+.2f}%<extra></extra>"),
            ))
        comparison_fig.update_layout(
            title=f"Index comparison · {overview_period} · actual index points + period change",
            yaxis_title="Change from period start (%)", hovermode="x unified",
            legend=dict(orientation="h", y=1.04, x=0),
        )
        comparison_fig.add_hline(y=0, line_dash="dot", line_color=C["muted"], opacity=0.65)
        comparison_fig.update_yaxes(ticksuffix="%", zeroline=False, gridcolor=C["grid"])
        render_chart(chart_layout(comparison_fig), width="stretch")
        latest_rows = []
        for index_name, values in overview_returns.items():
            point_values = overview_points[index_name]
            latest_rows.append({
                "Index": index_name,
                "Latest index points": float(point_values.iloc[-1]),
                "Period change": float(values.iloc[-1]),
                "Latest observation": pd.Timestamp(point_values.index[-1]).strftime("%d %b %Y"),
            })
        latest_summary = pd.DataFrame(latest_rows).sort_values("Period change", ascending=False)
        sv_dataframe(latest_summary, width="stretch", hide_index=True, column_config={
            "Latest index points": st.column_config.NumberColumn(format="%,.2f"),
            "Period change": st.column_config.NumberColumn(format="%+.2f%%"),
        })
    elif selected_indexes:
        st.info("No price history was returned for the selected indices and period.")
    else:
        st.info("Choose up to three indices above to compare their performance.")


def selected_period_return(frame: pd.DataFrame, period_label: str, previous_close: Any = np.nan) -> float:
    """Return for the selected chart window; 1D is measured against prior close."""
    if frame is None or frame.empty:
        return np.nan
    last = safe_num(frame["Close"].iloc[-1])
    if not np.isfinite(last) or last <= 0:
        return np.nan
    if period_label == "1D":
        base = safe_num(previous_close)
        if not np.isfinite(base) or base <= 0:
            base = safe_num(frame["Open"].iloc[0])
    else:
        base = safe_num(frame["Close"].iloc[0])
    return float(last / base - 1) if np.isfinite(base) and base > 0 else np.nan


def _open_searched_index_detailed_chart(index_name: str) -> None:
    """Callback: expand the detailed index chart inline without changing dashboard view."""
    index_name = str(index_name or "").strip()
    if index_name not in INDEXES:
        return
    st.session_state["sv_dashboard_index_search_name"] = index_name
    st.session_state["sv_searched_index_detail_open"] = True


def _close_searched_index_detailed_chart() -> None:
    """Callback: collapse the detailed index chart and remain on Market Overview."""
    st.session_state["sv_searched_index_detail_open"] = False


def render_searched_index_detailed_chart(index_name: str) -> None:
    """Render the index detail chart with the same controls and overlays as stock detail."""
    index_name = str(index_name or "").strip()
    ticker = INDEXES.get(index_name)
    if not ticker:
        st.warning("The selected index does not have a supported chart symbol.")
        return

    # Set alert remains above the chart.
    alert_spacer, alert_col = st.columns([5.4, 1.0], vertical_alignment="center")
    with alert_col:
        with st.popover("Set alert", use_container_width=False, icon=":material/notifications_active:"):
            latest, _point_change, _percent_change = get_index_quote_summary(ticker)
            alert_default = (
                float(latest)
                if latest is not None and np.isfinite(latest) and latest > 0 else 100.0
            )
            st.markdown(f"**{index_name}**")
            st.caption(
                f"Latest index level: {nfmt(latest)}"
                if latest is not None and np.isfinite(latest)
                else "Latest index level is currently unavailable."
            )
            with st.form(f"sv_searched_index_alert_form_{_slug(index_name)}"):
                alert_condition = st.selectbox(
                    "Notify me when", ["Moves above", "Moves below", "Hits"],
                    key=f"sv_searched_index_alert_condition_{_slug(index_name)}",
                )
                alert_threshold = st.number_input(
                    "Index level", min_value=0.01, value=alert_default,
                    step=0.05, format="%.2f",
                    key=f"sv_searched_index_alert_threshold_{_slug(index_name)}",
                )
                alert_note = st.text_input(
                    "Add a note (optional)", max_chars=42,
                    key=f"sv_searched_index_alert_note_{_slug(index_name)}",
                )
                alert_submitted = st.form_submit_button(
                    "Create alert", type="primary", use_container_width=True,
                )
            if alert_submitted:
                operator = {
                    "Moves above": "above",
                    "Moves below": "below",
                    "Hits": "hits",
                }[alert_condition]
                db_create_alert(ticker, "price", operator, float(alert_threshold), note=alert_note)
                st.success(f"Price alert saved for {index_name}.")
                st.caption("The alert is evaluated when index market data is refreshed in Watchlist & Alerts.")

    # Chart type matches the regular stock detailed chart.
    chart_type_key = f"sv_search_index_detail_type_{_slug(index_name)}"
    chart_type = segmented_choice(
        "Chart type", ["Candlestick", "Line"], "Candlestick", chart_type_key,
    )

    period_options = ["1D", "1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom Range"]
    period_key = f"sv_search_index_detail_period_{_slug(index_name)}"
    custom_dates_key = f"sv_search_index_detail_custom_dates_{_slug(index_name)}"
    period = st.session_state.get(period_key, "6M")
    if period not in period_options:
        period = "6M"
        st.session_state[period_key] = period

    period_map = {
        "1D": ("1d", "5m"), "1W": ("5d", "15m"),
        "1M": ("1mo", "1d"), "3M": ("3mo", "1d"),
        "6M": ("6mo", "1d"), "1Y": ("1y", "1d"),
        "3Y": ("3y", "1wk"), "5Y": ("5y", "1wk"), "All": ("max", "1wk"),
    }
    history_range, interval = (
        ("max", "1d") if period == "Custom Range"
        else period_map.get(period, period_map["6M"])
    )
    frame = get_history(ticker, history_range, interval)
    st.caption(f"Chart data source: {frame.attrs.get('data_source', 'Unavailable')}")

    default_custom_end = datetime.now().date()
    default_custom_start = default_custom_end - timedelta(days=365)
    st.session_state.setdefault(custom_dates_key, (default_custom_start, default_custom_end))
    custom_start = custom_end = None
    if period == "Custom Range":
        custom_dates = st.session_state.get(
            custom_dates_key, (default_custom_start, default_custom_end)
        )
        if isinstance(custom_dates, (tuple, list)) and len(custom_dates) == 2:
            custom_start, custom_end = custom_dates

    if frame is None or frame.empty or "Close" not in frame:
        st.info(f"Historical index data is currently unavailable for {index_name}.")
    else:
        chart_frame = prepare_chart_bars(frame.copy())
        if chart_frame is None or chart_frame.empty:
            st.info(f"OHLC history is not available for {index_name} in this period.")
        else:
            _chart_index = pd.DatetimeIndex(pd.to_datetime(chart_frame.index, errors="coerce"))
            if _chart_index.tz is not None:
                _chart_index = _chart_index.tz_localize(None)
            chart_frame.index = _chart_index
            chart_frame = chart_frame.loc[
                ~chart_frame.index.isna()
            ].loc[lambda df: ~df.index.duplicated(keep="last")].sort_index()

            if period == "Custom Range":
                if custom_start is not None and custom_end is not None and custom_start <= custom_end:
                    chart_frame = chart_frame.loc[
                        (chart_frame.index.date >= custom_start)
                        & (chart_frame.index.date <= custom_end)
                    ]
                else:
                    chart_frame = chart_frame.iloc[0:0]

            chart_frame = chart_frame.dropna(subset=["Open", "High", "Low", "Close"])
            chart_frame = chart_frame.loc[
                (chart_frame["High"] >= chart_frame[["Open", "Close", "Low"]].max(axis=1))
                & (chart_frame["Low"] <= chart_frame[["Open", "Close", "High"]].min(axis=1))
            ]

            if chart_frame.empty:
                st.info(f"No valid OHLC candles were returned for {index_name} in the selected range.")
            else:
                chart_frame = chart_frame.copy()
                chart_data = add_indicators(chart_frame)
                _chart_x_values = [
                    pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%S")
                    for value in chart_frame.index
                ]

                period_return = selected_period_return(chart_frame, period)
                trend_colour = C["green"] if not np.isfinite(period_return) or period_return >= 0 else C["red"]

                if chart_type == "Candlestick":
                    detail_fig = go.Figure()
                    # A faint close trace is retained behind the candles as a
                    # fallback for browsers that occasionally omit candlestick glyphs.
                    detail_fig.add_trace(go.Scatter(
                        x=_chart_x_values,
                        y=chart_frame["Close"].astype(float).to_numpy(),
                        mode="lines",
                        name="Close trend",
                        showlegend=False,
                        hoverinfo="skip",
                        line=dict(width=1.0, color=C["muted"]),
                        opacity=0.45,
                        connectgaps=False,
                    ))
                    detail_fig.add_trace(go.Candlestick(
                        x=_chart_x_values,
                        open=chart_frame["Open"].astype(float).to_numpy(),
                        high=chart_frame["High"].astype(float).to_numpy(),
                        low=chart_frame["Low"].astype(float).to_numpy(),
                        close=chart_frame["Close"].astype(float).to_numpy(),
                        name=index_name,
                        increasing_line_color=C["green"],
                        decreasing_line_color=C["red"],
                        increasing_fillcolor=C["green"],
                        decreasing_fillcolor=C["red"],
                        whiskerwidth=0.5,
                    ))
                    detail_values = pd.concat([chart_frame["Low"], chart_frame["High"]], axis=0)
                    detail_fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified")
                else:
                    _line_colour = C["green"] if chart_frame["Close"].iloc[-1] >= chart_frame["Close"].iloc[0] else C["red"]
                    detail_fig = go.Figure(go.Scatter(
                        x=_chart_x_values,
                        y=chart_frame["Close"].astype(float).to_numpy(),
                        mode="lines",
                        name=index_name,
                        line=dict(color=_line_colour, width=2.2),
                        connectgaps=False,
                        fill="tozeroy",
                        fillcolor="rgba(67,201,156,0.12)" if _line_colour == C["green"] else "rgba(239,119,125,0.12)",
                    ))
                    detail_values = chart_frame["Close"].copy()
                    detail_fig.update_layout(title=None, hovermode="x unified")

                # Same SMA legend behavior as stock detailed chart: 20/50 on,
                # 100 available in the legend but initially muted.
                moving_average_configs = [
                    ("SMA 20", "SMA20", C["gold"], True),
                    ("SMA 50", "SMA50", C["blue"], True),
                    ("SMA 100", "SMA100", C["purple"], False),
                ]
                visible_mas = []
                for label, column, colour, initially_visible in moving_average_configs:
                    if column in chart_data and chart_data[column].notna().any():
                        detail_fig.add_trace(go.Scatter(
                            x=_chart_x_values,
                            y=chart_data[column].astype(float).to_numpy(),
                            mode="lines",
                            name=label,
                            line=dict(width=1.6, color=colour),
                            connectgaps=False,
                            visible=True if initially_visible else "legendonly",
                            legendgroup="moving-averages",
                            legendrank=20 + int(column.replace("SMA", "")),
                        ))
                        if initially_visible:
                            visible_mas.append(chart_data[column])

                if visible_mas:
                    detail_values = pd.concat([detail_values, *visible_mas], axis=0)

                detail_fig.add_annotation(
                    x=0.99, y=1.10, xref="paper", yref="paper",
                    xanchor="right", yanchor="bottom",
                    text=f"<b>{period} CHANGE&nbsp; {pct(period_return)}</b>",
                    showarrow=False,
                    font=dict(size=12, color=trend_colour),
                    bgcolor="rgba(12,18,28,0.72)",
                    borderpad=4,
                )
                detail_range = _dynamic_price_range(detail_values, pad_fraction=0.045)
                if detail_range:
                    detail_fig.update_yaxes(range=detail_range, autorange=False, rangemode="normal")
                detail_fig.update_layout(
                    title=None,
                    height=560,
                    margin=dict(l=56, r=28, t=64, b=44),
                    showlegend=True,
                    legend=dict(
                        orientation="h", y=1.02, x=0, yanchor="bottom",
                        itemclick="toggle", itemdoubleclick="toggleothers",
                        font=dict(size=11, color=C["text"]),
                    ),
                    xaxis_rangeslider_visible=False,
                    uirevision=f"index-detail-{_slug(index_name)}-{period}-{chart_type}-{len(chart_frame)}",
                )
                detail_fig.update_xaxes(
                    type="date", autorange=True, rangeslider_visible=False, showgrid=False,
                )
                detail_fig.update_yaxes(autorange=False if detail_range else True, zeroline=False)
                detail_fig = chart_layout(detail_fig, 560, True)
                detail_fig.update_xaxes(type="date", autorange=True, rangeslider_visible=False, showgrid=False)
                render_chart(
                    detail_fig,
                    width="stretch",
                    key=f"sv_searched_index_detail_chart_{_slug(index_name)}_{period}_{chart_type}",
                )

    # One compact period strip appears after the chart, including All and Custom Range.
    selected_period = _render_intrinsic_tabs(
        options=period_options,
        selected=st.session_state.get(period_key, period),
        key=period_key,
        tab_height=32,
    )
    if selected_period in period_options and selected_period != st.session_state.get(period_key, period):
        st.session_state[period_key] = selected_period
        st.rerun()

    if st.session_state.get(period_key, period) == "Custom Range":
        st.date_input(
            "Custom chart range",
            value=st.session_state.get(
                custom_dates_key, (default_custom_start, default_custom_end)
            ),
            key=custom_dates_key,
        )

    st.button(
        "← Back to overview chart",
        key=f"sv_searched_index_detail_close_{_slug(index_name)}",
        on_click=_close_searched_index_detailed_chart,
        width="content",
        type="secondary",
    )



def render_searched_index_overview_chart(index_name: str) -> None:
    """Show one selected-index chart at a time on Market Overview."""
    index_name = str(index_name or "").strip()
    ticker = INDEXES.get(index_name)
    if not ticker:
        st.warning("The selected index does not have a supported chart symbol.")
        return

    _index_anchor_id = f"sv-searched-index-{_slug(index_name)}"
    st.markdown(f"<div id='{_index_anchor_id}'></div>", unsafe_allow_html=True)
    if st.session_state.pop("sv_scroll_to_searched_index", False):
        components.html(
            f"""
            <script>
            (() => {{
                const parentWindow = window.parent;
                const parentDoc = parentWindow.document;
                const targetId = "{_index_anchor_id}";
                let attempts = 0;

                function scrollToIndexChart() {{
                    const target = parentDoc.getElementById(targetId);
                    if (!target) {{
                        if (attempts++ < 12) parentWindow.setTimeout(scrollToIndexChart, 150);
                        return;
                    }}

                    // Leave a little breathing room below the Streamlit header.
                    target.style.scrollMarginTop = "105px";
                    const targetTop = target.getBoundingClientRect().top;

                    // Streamlit often scrolls its own app container, not window.
                    // Find the nearest ancestor that actually has vertical overflow.
                    let node = target.parentElement;
                    let scroller = null;
                    while (node && node !== parentDoc.body) {{
                        const style = parentWindow.getComputedStyle(node);
                        const canScroll = /(auto|scroll)/.test(style.overflowY)
                            && node.scrollHeight > node.clientHeight + 4;
                        if (canScroll) {{
                            scroller = node;
                            break;
                        }}
                        node = node.parentElement;
                    }}

                    if (!scroller) {{
                        const candidates = [
                            parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
                            parentDoc.querySelector('[data-testid="stMain"]'),
                            parentDoc.querySelector("section.main"),
                            parentDoc.scrollingElement
                        ].filter(Boolean);
                        scroller = candidates.find(el => {{
                            const style = parentWindow.getComputedStyle(el);
                            return (/(auto|scroll)/.test(style.overflowY)
                                && el.scrollHeight > el.clientHeight + 4)
                                || el === parentDoc.scrollingElement;
                        }}) || parentDoc.scrollingElement;
                    }}

                    if (scroller && scroller !== parentDoc.scrollingElement) {{
                        const scrollerTop = scroller.getBoundingClientRect().top;
                        const nextTop = scroller.scrollTop + targetTop - scrollerTop - 105;
                        scroller.scrollTo({{top: Math.max(0, nextTop), behavior: "smooth"}});
                    }} else {{
                        const nextTop = parentWindow.scrollY + targetTop - 105;
                        parentWindow.scrollTo({{top: Math.max(0, nextTop), behavior: "smooth"}});
                    }}
                }}

                // Retry after Streamlit has switched pages and completed layout.
                parentWindow.requestAnimationFrame(() => {{
                    parentWindow.setTimeout(scrollToIndexChart, 120);
                }});
                parentWindow.setTimeout(scrollToIndexChart, 420);
                parentWindow.setTimeout(scrollToIndexChart, 850);
            }})();
            </script>
            """,
            height=0,
        )

    # Detailed mode replaces the overview chart instead of rendering beneath it.
    if bool(st.session_state.get("sv_searched_index_detail_open", False)):
        st.markdown(f"### {index_name} · Detailed chart")
        render_searched_index_detailed_chart(index_name)
        return

    st.markdown("---")
    section(f"{index_name} · Index chart")
    chart_placeholder = st.empty()
    controls_placeholder = st.empty()
    period_options = ["1D", "1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom Range"]
    period_key = f"sv_search_index_chart_period_{_slug(index_name)}"
    custom_dates_key = f"sv_search_index_chart_custom_dates_{_slug(index_name)}"
    period = st.session_state.get(period_key, "1Y")
    if period not in period_options:
        period = "1Y"
        st.session_state[period_key] = period

    period_map = {
        "1D": ("1d", "5m"), "1W": ("5d", "15m"), "1M": ("1mo", "1d"),
        "3M": ("3mo", "1d"), "6M": ("6mo", "1d"), "1Y": ("1y", "1d"),
        "3Y": ("3y", "1wk"), "5Y": ("5y", "1wk"), "All": ("max", "1wk"),
    }
    history_range, interval = (
        ("max", "1d") if period == "Custom Range"
        else period_map.get(period, period_map["1Y"])
    )
    frame = get_history(ticker, history_range, interval)
    st.caption(f"Chart data source: {frame.attrs.get('data_source', 'Unavailable')}")
    default_custom_end = datetime.now().date()
    default_custom_start = default_custom_end - timedelta(days=365)
    st.session_state.setdefault(custom_dates_key, (default_custom_start, default_custom_end))
    custom_dates = st.session_state.get(custom_dates_key, (default_custom_start, default_custom_end))

    if frame is None or frame.empty or "Close" not in frame:
        with chart_placeholder.container():
            st.info(f"Historical index data is currently unavailable for {index_name}.")
    else:
        chart_frame = frame.copy()
        if period == "Custom Range":
            if isinstance(custom_dates, (tuple, list)) and len(custom_dates) == 2:
                _custom_start, _custom_end = custom_dates
                _chart_dates = pd.DatetimeIndex(pd.to_datetime(chart_frame.index, errors="coerce"))
                if _chart_dates.tz is not None:
                    _chart_dates = _chart_dates.tz_localize(None)
                chart_frame.index = _chart_dates
                chart_frame = chart_frame.loc[
                    ~chart_frame.index.isna()
                    & (chart_frame.index.date >= _custom_start)
                    & (chart_frame.index.date <= _custom_end)
                ]
            else:
                chart_frame = chart_frame.iloc[0:0]
        close = pd.to_numeric(chart_frame["Close"], errors="coerce")
        valid = close.notna() & np.isfinite(close.to_numpy(dtype=float)) & (close > 0)
        chart_frame = chart_frame.loc[valid].copy()
        close = close.loc[valid]

        with chart_placeholder.container():
            if chart_frame.empty:
                st.info(f"No valid index observations were returned for {index_name}.")
            else:
                close_values = close.to_numpy(dtype=float)
                period_return = float(close_values[-1] / close_values[0] - 1.0) if len(close_values) > 1 and close_values[0] > 0 else np.nan
                trend_colour = "#32B58D" if not np.isfinite(period_return) or period_return >= 0 else "#EF777D"
                fill_colour = "rgba(50,181,141,0.15)" if trend_colour == "#32B58D" else "rgba(239,119,125,0.14)"
                fig = go.Figure(go.Scatter(
                    x=chart_frame.index,
                    y=close_values,
                    mode="lines",
                    name=index_name,
                    line=dict(color=trend_colour, width=2.25),
                    fill="tozeroy",
                    fillcolor=fill_colour,
                    connectgaps=False,
                    hovertemplate=f"<b>{index_name}</b><br>%{{x|%d %b %Y %H:%M}}<br>Index level: %{{y:,.2f}}<extra></extra>",
                ))
                fig.add_annotation(
                    x=0.99, y=1.08, xref="paper", yref="paper",
                    xanchor="right", yanchor="bottom",
                    text=f"<b>{period} CHANGE&nbsp; {pct(period_return)}</b>",
                    showarrow=False,
                    font=dict(size=12, color=trend_colour),
                    bgcolor="rgba(12,18,28,0.72)",
                    borderpad=4,
                )
                fig.update_layout(
                    title=None, height=330, showlegend=False,
                    margin=dict(l=12, r=14, t=42, b=18),
                    xaxis_title=None, yaxis_title=None, hovermode="x unified",
                )
                y_range = _dynamic_price_range(close_values, pad_fraction=0.06)
                fig.update_yaxes(
                    tickformat=",.0f", gridcolor=C["grid"], zeroline=False,
                    range=y_range, autorange=False if y_range else True,
                    rangemode="normal",
                )
                fig.update_xaxes(gridcolor="rgba(0,0,0,0)", zeroline=False)
                render_chart(chart_layout(fig, 330, False), width="stretch", config={"displayModeBar": False})

    with controls_placeholder.container():
        selected_period = segmented_choice(
            "Index chart period", period_options, period, period_key,
        )
        if selected_period == "Custom Range":
            st.date_input(
                "Custom chart range",
                value=st.session_state.get(custom_dates_key, (default_custom_start, default_custom_end)),
                key=custom_dates_key,
            )

    st.button(
        "Detailed chart",
        key=f"sv_searched_index_detailed_{_slug(index_name)}",
        width="content",
        type="secondary",
        on_click=_open_searched_index_detailed_chart,
        args=(index_name,),
    )



def heatmap_period_return(
    close_series: pd.Series,
    period_label: str,
    custom_start: Any = None,
    custom_end: Any = None,
) -> float:
    """Return the cumulative price change for the actual selected heatmap range.

    A baseline must exist on or before the requested lookback boundary. Missing
    history is reported as unavailable instead of substituting an unrelated row
    and displaying a misleading short-period return.
    """
    if close_series is None or close_series.empty:
        return np.nan

    series = pd.to_numeric(close_series, errors="coerce").dropna().sort_index()
    if series.empty:
        return np.nan
    series = series[np.isfinite(series.to_numpy(dtype=float)) & (series > 0)]
    if len(series) < 2:
        return np.nan

    try:
        idx = pd.DatetimeIndex(pd.to_datetime(series.index, errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
    except Exception:
        return np.nan

    series.index = idx
    series = series.loc[~series.index.isna()].sort_index()
    series = series.loc[~series.index.duplicated(keep="last")]
    if len(series) < 2:
        return np.nan

    last = safe_num(series.iloc[-1])
    if not np.isfinite(last) or last <= 0:
        return np.nan

    if period_label == "1D":
        base = safe_num(series.iloc[-2])
    elif period_label == "All":
        base = safe_num(series.iloc[0])
    elif period_label == "Custom":
        if custom_start is None or custom_end is None:
            return np.nan
        try:
            start_ts = pd.Timestamp(custom_start).normalize()
            end_exclusive = pd.Timestamp(custom_end).normalize() + pd.Timedelta(days=1)
        except Exception:
            return np.nan
        selected = series.loc[series.index < end_exclusive]
        if len(selected) < 2:
            return np.nan
        baseline_rows = selected.loc[selected.index <= start_ts]
        if baseline_rows.empty:
            return np.nan
        base = safe_num(baseline_rows.iloc[-1])
        last = safe_num(selected.iloc[-1])
    else:
        offsets = {
            "1W": pd.offsets.BDay(5),
            "1M": pd.DateOffset(months=1),
            "3M": pd.DateOffset(months=3),
            "6M": pd.DateOffset(months=6),
            "1Y": pd.DateOffset(years=1),
            "3Y": pd.DateOffset(years=3),
            "5Y": pd.DateOffset(years=5),
        }
        offset = offsets.get(period_label)
        if offset is None:
            return np.nan
        target_date = pd.Timestamp(series.index[-1]) - offset
        eligible = series.loc[series.index <= target_date]
        if eligible.empty:
            return np.nan
        base = safe_num(eligible.iloc[-1])

    return float(last / base - 1.0) if np.isfinite(base) and base > 0 and np.isfinite(last) else np.nan


def add_intraday_gap_breaks(frame: pd.DataFrame, max_gap_minutes: int = 45) -> pd.DataFrame:
    """Insert NaN separators for unusually long intraday gaps within one session."""
    if frame is None or frame.empty or len(frame) < 3:
        return frame
    ordered = frame.sort_index().copy()
    pieces = []
    previous = None
    for timestamp, row in ordered.iterrows():
        if previous is not None:
            gap = (pd.Timestamp(timestamp) - pd.Timestamp(previous)).total_seconds() / 60
            same_day = pd.Timestamp(timestamp).date() == pd.Timestamp(previous).date()
            if same_day and gap > max_gap_minutes:
                gap_row = pd.DataFrame([[np.nan] * len(ordered.columns)], index=[pd.Timestamp(timestamp) - pd.Timedelta(seconds=1)], columns=ordered.columns)
                pieces.append(gap_row)
        pieces.append(pd.DataFrame([row], index=[timestamp]))
        previous = timestamp
    return pd.concat(pieces).sort_index()


@st.cache_data(ttl=1800, show_spinner=False)
def partner_fundamentals(symbol: str) -> dict[str, Any]:
    """Map the optional partner fundamentals payload to familiar app field names."""
    raw = str(symbol or "").upper()
    exchange = "BSE" if raw.endswith(".BO") else "NSE"
    base = raw.replace(".BO", "").replace(".NS", "")
    data = partner_api_get("stocks/fundamentals/latest", json.dumps({"symbol": base, "exchange": exchange}))
    if not data:
        return {}
    company_record = partner_company_records(symbol)
    latest_quote = partner_latest_ohlcv(symbol)
    result: dict[str, Any] = {
        "longName": data.get("companyName") or data.get("name") or company_record.get("companyName") or base,
        "sector": data.get("sector") or company_record.get("sector"),
        "industry": data.get("industry") or company_record.get("industry"),
        "trailingPE": data.get("peRatio"),
        "priceToBook": data.get("pbRatio"),
        "bookValue": data.get("bookValue"),
        "trailingEps": data.get("eps"),
        "fiftyTwoWeekHigh": data.get("week52High"),
        "fiftyTwoWeekLow": data.get("week52Low"),
        "beta": data.get("beta"),
        "returnOnEquity": data.get("roe"),
        "regularMarketPrice": data.get("lastPrice") or data.get("closePrice") or latest_quote.get("lastPrice") or latest_quote.get("closePrice"),
        "regularMarketPreviousClose": data.get("prevClose") or latest_quote.get("prevClose"),
    }
    # Optional risk fields are copied only when the partner actually returns them.
    # Values are not inferred from unrelated fields or silently defaulted to zero.
    risk_field_map = {
        "debtToEquity": ("debtToEquity", "debtToEquityRatio", "debt_equity"),
        "interestCoverage": ("interestCoverage", "interestCoverageRatio", "interest_coverage"),
        "currentRatio": ("currentRatio", "current_ratio"),
        "operatingCashFlow": ("operatingCashFlow", "operating_cash_flow", "ocf"),
        "freeCashFlow": ("freeCashFlow", "free_cash_flow", "fcf"),
        "revenueGrowth": ("revenueGrowth", "revenue_growth", "salesGrowth"),
        "roce": ("roce", "returnOnCapitalEmployed", "return_on_capital_employed"),
        "ebitdaMargins": ("ebitdaMargins", "ebitdaMargin", "ebitda_margin"),
        "earningsGrowth": ("earningsGrowth", "epsGrowth", "eps_growth"),
        "promoterPledgingPct": ("promoterPledgingPct", "promoter_pledging_pct", "promoterPledgedHoldingPercent", "pledgedPromoterHoldingPercent"),
    }
    for target, candidates in risk_field_map.items():
        for candidate in candidates:
            value = data.get(candidate)
            if value not in (None, ""):
                result[target] = value
                break
    # Partner documentation expresses divYield in percent points (e.g. 0.6).
    div_yield = safe_num(data.get("divYield"))
    if np.isfinite(div_yield) and div_yield >= 0:
        result["dividendYield"] = div_yield / 100.0

    # Some authenticated fundamentals feeds also return ETF scheme metrics.
    # Keep these fields when supplied; absent fields remain absent.
    etf_field_map = {
        "aumCrores": ("aumCrores", "aum_crores", "aumCr", "assetsUnderManagementCrores"),
        "expenseRatio": ("expenseRatio", "expense_ratio", "ter"),
        "trackingError": ("trackingError", "tracking_error"),
        "mainCategory": ("mainCategory", "main_category", "category"),
        "nav": ("nav", "navPrice", "nav_value"),
        "navDate": ("navDate", "nav_date"),
        "benchmarkIndex": ("benchmarkIndex", "benchmark_index", "benchmark"),
    }
    for target, candidates in etf_field_map.items():
        for candidate in candidates:
            value = data.get(candidate)
            if value not in (None, ""):
                result[target] = value
                break

    return {key: value for key, value in result.items() if value is not None}


@st.cache_data(ttl=1800, show_spinner=False)
def _get_secondary_company_fundamentals(symbol: str) -> dict[str, Any]:
    """Yahoo Finance fundamentals are supplementary because Kotak is the price feed."""
    try:
        candidate = yf.Ticker(symbol).info
        return candidate if isinstance(candidate, dict) else {}
    except Exception:
        return {}


def _company_fundamentals_is_missing(value: Any) -> bool:
    """Treat empty provider placeholders as missing without rejecting valid zeroes."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in {"", "-", "—", "n/a", "na", "none", "null", "nan", "unclassified"}
    return False


def _company_names_match(first: Any, second: Any) -> bool:
    """Conservatively confirm that BSE and NSE records refer to the same issuer."""
    def tokens(value: Any) -> set[str]:
        text = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold())
        ignored = {"limited", "ltd", "company", "co", "corporation", "corp", "india", "private", "pvt", "the", "and"}
        return {token for token in text.split() if token and token not in ignored}

    left, right = tokens(first), tokens(second)
    if not left or not right:
        return False
    overlap = len(left & right)
    return left == right or left.issubset(right) or right.issubset(left) or (
        overlap / len(left | right) >= 0.72
    )


def _company_records_match(first: dict[str, Any] | None, second: dict[str, Any] | None) -> bool:
    """Use ISIN when available; otherwise require a close company-name match."""
    left = first if isinstance(first, dict) else {}
    right = second if isinstance(second, dict) else {}
    left_isin = str(left.get("isin") or left.get("ISIN") or left.get("isinNumber") or "").strip().upper()
    right_isin = str(right.get("isin") or right.get("ISIN") or right.get("isinNumber") or "").strip().upper()
    if left_isin and right_isin:
        return left_isin == right_isin
    left_name = next((left.get(key) for key in ("longName", "shortName", "companyName", "name", "security_name", "securityName") if not _company_fundamentals_is_missing(left.get(key))), "")
    right_name = next((right.get(key) for key in ("longName", "shortName", "companyName", "name", "security_name", "securityName") if not _company_fundamentals_is_missing(right.get(key))), "")
    return _company_names_match(left_name, right_name)


def get_company_info(symbol: str) -> dict[str, Any]:
    # Start with the selected listing, then resolve BSE scrip codes through the
    # official NSE security master. A numeric .BO suffix is never assumed to be
    # an NSE symbol.
    result = dict(_get_secondary_company_fundamentals(symbol) or {})
    raw_symbol = str(symbol or "").strip().upper()
    _nse_crosswalk = resolve_nse_security_for_stock(raw_symbol, result)
    _nse_base_symbol = str(_nse_crosswalk.get("symbol") or "").strip().upper()
    if _nse_base_symbol:
        result["_nse_symbol"] = _nse_base_symbol
        result["_nse_symbol_source"] = _nse_crosswalk.get("source", "")
        result["_nse_isin"] = _nse_crosswalk.get("isin", "")
    if raw_symbol.endswith(".BO") and _nse_base_symbol:
        nse_alternate = f"{_nse_base_symbol}.NS"
        if nse_alternate != raw_symbol:
            alternate = _get_secondary_company_fundamentals(nse_alternate) or {}
            _master_identity = _nse_crosswalk.get("record", {})
            alternate_matches_master = bool(_master_identity) and _company_records_match(alternate, _master_identity)
            same_issuer = (
                _company_records_match(result, alternate)
                or alternate_matches_master
                or (_nse_crosswalk.get("source") == "NSE equity master matched by ISIN" and bool(alternate))
            )
            if same_issuer:
                for key, value in alternate.items():
                    if _company_fundamentals_is_missing(result.get(key)) and not _company_fundamentals_is_missing(value):
                        result[key] = value
                if alternate:
                    result["_fundamentals_fallback"] = "NSE Yahoo listing resolved through official NSE ISIN/company cross-reference"
    if get_partner_api_key():
        partner = partner_fundamentals(symbol)
        for key, value in partner.items():
            if _company_fundamentals_is_missing(result.get(key)) or result.get(key) == 0:
                result[key] = value
    # Kotak wins for current market-price fields whenever its quote is available.
    try:
        _consumer_key = get_kotak_neo_consumer_key()
        _canonical_symbol = normalize_symbol(symbol)
        quote = _cached_kotak_equity_quote(_consumer_key, _canonical_symbol) if _consumer_key else {}
    except Exception:
        quote = {}
    if quote and quote.get("ltp") is not None:
        result.update({
            "regularMarketPrice": quote.get("ltp"),
            "currentPrice": quote.get("ltp"),
            "regularMarketChange": quote.get("change"),
            "regularMarketChangePercent": quote.get("change_pct"),
            "regularMarketOpen": quote.get("open"),
            "dayHigh": quote.get("high"),
            "dayLow": quote.get("low"),
            "regularMarketPreviousClose": quote.get("close"),
            "volume": quote.get("volume"),
            "_market_data_provider": "Kotak Neo",
        })
    else:
        result["_market_data_provider"] = "Yahoo Finance (secondary fallback)"
    result["_fundamentals_provider"] = "Yahoo Finance / available supplementary sources"
    return result




class _ETFTableParser(HTMLParser):
    """Small standard-library parser for provider holdings tables."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self.page_text: list[str] = []
        self._table_depth = 0
        self._rows: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._rows = []
        elif self._table_depth == 1 and tag == "tr":
            self._row = []
        elif self._table_depth == 1 and tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_data(self, data):
        text = str(data or "")
        if text.strip():
            self.page_text.append(text.strip())
        if self._table_depth == 1 and self._cell is not None:
            self._cell.append(text)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if self._table_depth == 1 and tag in {"td", "th"} and self._cell is not None:
            self._row.append(" ".join(" ".join(self._cell).split()))
            self._cell = None
        elif self._table_depth == 1 and tag == "tr" and self._row is not None:
            if self._rows is not None and self._row:
                self._rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0 and self._rows is not None:
                self.tables.append(self._rows)
                self._rows = None


def _etf_symbol_base(symbol: str) -> str:
    return str(symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")


@st.cache_data(ttl=1800, show_spinner=False)
def get_nse_etf_master() -> list[dict[str, str]]:
    """Load NSE's current ETF universe from its public /api/etf endpoint."""
    landing_url = "https://www.nseindia.com/market-data/exchange-traded-funds-etf"
    api_url = "https://www.nseindia.com/api/etf"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": landing_url,
        "Connection": "keep-alive",
    }
    try:
        opener = build_opener(HTTPCookieProcessor(CookieJar()))
        # NSE issues session cookies from the ETF landing page before serving JSON.
        opener.open(Request(landing_url, headers=headers), timeout=12).read(256_000)
        response = opener.open(Request(api_url, headers=headers), timeout=12)
        payload = json.loads(response.read(4_000_000).decode("utf-8", errors="replace"))
        raw_items = payload.get("data", []) if isinstance(payload, dict) else []
        records: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in raw_items if isinstance(raw_items, list) else []:
            if not isinstance(item, dict):
                continue
            symbol = _etf_symbol_base(item.get("symbol", ""))
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            records.append({
                "symbol": symbol,
                "underlying": str(item.get("assets") or item.get("underlying") or "").strip(),
                "category": str(item.get("category") or "").strip(),
                "subcategory": str(item.get("subCategory") or item.get("subcategory") or "").strip(),
                "name": str(item.get("companyName") or item.get("name") or item.get("meta", {}).get("companyName", "") if isinstance(item.get("meta"), dict) else item.get("companyName") or item.get("name") or "").strip(),
                "isin": str(item.get("isin") or item.get("ISIN") or item.get("meta", {}).get("isin", "") if isinstance(item.get("meta"), dict) else item.get("isin") or item.get("ISIN") or "").strip(),
                "nav": item.get("nav") if item.get("nav") not in (None, "") else item.get("NAV"),
                "nav_date": str(item.get("navDate") or item.get("nav_date") or "").strip(),
                "aum_crores": item.get("aumCrores") if item.get("aumCrores") not in (None, "") else item.get("aum_crore"),
                "expense_ratio": item.get("expenseRatio") if item.get("expenseRatio") not in (None, "") else item.get("ter"),
                "tracking_error": item.get("trackingError") if item.get("trackingError") not in (None, "") else item.get("tracking_error"),
                "benchmark": str(item.get("benchmarkIndex") or item.get("benchmark") or "").strip(),
            })
        return records
    except Exception:
        # Keep the app usable when NSE rate-limits hosted or datacenter requests.
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_stockanalysis_etf_holdings(symbol: str) -> tuple[list[dict[str, Any]], str]:
    """Fallback to the public ETF holdings table; reports its Finnhub attribution."""
    base = _etf_symbol_base(symbol)
    if not base:
        return [], ""
    url = f"https://stockanalysis.com/quote/nse/{base}/holdings/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-IN,en;q=0.9",
    }
    try:
        request = Request(url, headers=headers)
        with urlopen(request, timeout=15) as response:
            html_text = response.read(2_000_000).decode("utf-8", errors="replace")
        parser = _ETFTableParser()
        parser.feed(html_text)
        rows: list[dict[str, Any]] = []
        as_of = ""
        page_text = " ".join(parser.page_text)
        date_match = re.search(
            r"\bAs of\s+([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})",
            page_text,
            flags=re.I,
        )
        if date_match:
            as_of = date_match.group(1)

        for table in parser.tables:
            if not table:
                continue
            header = [re.sub(r"[^a-z0-9]", "", cell.lower()) for cell in table[0]]
            name_idx = next((i for i, key in enumerate(header) if key in {"name", "holding", "holdingname"}), None)
            weight_idx = next((i for i, key in enumerate(header) if key in {"weight", "weightpct", "holdingpercent", "allocation"}), None)
            if name_idx is None or weight_idx is None:
                continue
            for row in table[1:]:
                if max(name_idx, weight_idx) >= len(row):
                    continue
                name = str(row[name_idx] or "").strip()
                raw_weight = str(row[weight_idx] or "").strip().replace(",", "").replace("%", "")
                try:
                    weight = float(raw_weight)
                except (TypeError, ValueError):
                    continue
                if not name or name.lower() in {"n/a", "na", "total"}:
                    continue
                rows.append({"Holdings": name, "% Holdings": weight})
            if rows:
                break
        return rows, as_of
    except Exception:
        return [], ""


@st.cache_data(ttl=3600, show_spinner=False)
def get_etf_constituents(symbol: str) -> pd.DataFrame:
    """Return ETF holdings from Yahoo first, then a clearly attributed secondary source."""
    columns = ["Holdings", "% Holdings"]
    base_symbol = _etf_symbol_base(symbol)

    # Primary source: Yahoo/yfinance FundsData topHoldings module.
    try:
        ticker = yf.Ticker(str(symbol).strip())
        funds_data = getattr(ticker, "funds_data", None)
        raw_holdings = getattr(funds_data, "top_holdings", None) if funds_data is not None else None
        if callable(raw_holdings):
            raw_holdings = raw_holdings()

        if isinstance(raw_holdings, pd.DataFrame) and not raw_holdings.empty:
            frame = raw_holdings.copy()
            if isinstance(frame.index, pd.MultiIndex):
                frame.index = frame.index.get_level_values(-1)
            frame = frame.reset_index()
            normalized = {
                re.sub(r"[^a-z0-9]", "", str(column).lower()): column
                for column in frame.columns
            }
            name_col = next(
                (normalized[key] for key in (
                    "name", "holdingname", "securityname", "longname",
                    "holding", "description", "assetname",
                ) if key in normalized),
                None,
            )
            weight_col = next(
                (normalized[key] for key in (
                    "holdingpercent", "holdingpercentage", "weight",
                    "percent", "percentage", "allocation",
                ) if key in normalized),
                None,
            )
            if name_col is not None and weight_col is not None:
                result_rows = []
                for _, row in frame.iterrows():
                    name = str(row.get(name_col, "") or "").strip()
                    raw_weight = safe_num(row.get(weight_col))
                    if not name or name.lower() in {"nan", "none", "n/a"} or not np.isfinite(raw_weight):
                        continue
                    weight_pct = raw_weight * 100.0 if abs(raw_weight) <= 1.0 else raw_weight
                    result_rows.append({"Holdings": name, "% Holdings": weight_pct})
                if result_rows:
                    result = pd.DataFrame(result_rows, columns=columns)
                    result = result.drop_duplicates(subset=["Holdings"], keep="first").reset_index(drop=True)
                    result.attrs["source"] = "Yahoo Finance · yfinance FundsData"
                    result.attrs["as_of"] = "Provider date not supplied"
                    return result
    except Exception:
        pass

    # Secondary source: an HTML holdings table with explicit Finnhub attribution.
    fallback_rows, as_of = _fetch_stockanalysis_etf_holdings(base_symbol)
    if fallback_rows:
        result = pd.DataFrame(fallback_rows, columns=columns)
        result = result.drop_duplicates(subset=["Holdings"], keep="first").reset_index(drop=True)
        result.attrs["source"] = "Finnhub · via StockAnalysis"
        result.attrs["as_of"] = as_of or "Provider date not supplied"
        return result

    empty = pd.DataFrame(columns=columns)
    empty.attrs["source"] = "No provider holdings returned"
    empty.attrs["as_of"] = ""
    return empty


def is_etf_instrument(symbol: str, info: dict[str, Any] | None = None, company_name: str = "", ticker_obj: Any = None) -> bool:
    """Identify Indian ETFs from the official NSE ETF universe and fund metadata."""
    base = _etf_symbol_base(symbol)
    nse_symbols = {
        str(item.get("symbol") or "").upper()
        for item in get_nse_etf_master()
        if isinstance(item, dict)
    }
    if base and base in nse_symbols:
        return True

    metadata = info or {}
    quote_type = str(
        metadata.get("quoteType") or metadata.get("instrumentType") or ""
    ).strip().upper()
    if quote_type in {"ETF", "EXCHANGE_TRADED_FUND"} or bool(metadata.get("isETF")):
        return True

    # FundsData quoteType is a separate Yahoo module and may identify a fund
    # even when the quote .info module labels the NSE listing as EQUITY.
    try:
        fund_data = getattr(ticker_obj, "funds_data", None) if ticker_obj is not None else None
        quote_type_method = getattr(fund_data, "quote_type", None)
        fund_quote_type = str(quote_type_method() or "").strip().upper() if callable(quote_type_method) else ""
        if fund_quote_type in {"ETF", "MUTUALFUND", "MUTUAL FUND"}:
            return True
    except Exception:
        pass

    fund_markers = (
        metadata.get("fundFamily"),
        metadata.get("fundInceptionDate"),
        metadata.get("annualReportExpenseRatio"),
    )
    if any(value not in (None, "", 0, False) for value in fund_markers):
        return True

    name = " ".join([
        str(company_name or ""),
        str(metadata.get("longName") or ""),
        str(metadata.get("shortName") or ""),
    ]).upper()
    return any(marker in name for marker in (
        " ETF", "EXCHANGE TRADED FUND", "EXCHANGE-TRADED FUND",
        " BEES", "BEES ", "GOLD BEES", "SILVER BEES",
    ))


@st.cache_data(ttl=1800, show_spinner=False)
def get_amfi_latest_scheme_nav(isin: str = "", scheme_names: tuple[str, ...] = ()) -> dict[str, Any]:
    """Read AMFI's daily NAV file and match an ETF by ISIN, then scheme name."""
    url = "https://portal.amfiindia.com/spages/NAVAll.txt"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; STOCKVISION/1.0)",
        "Accept": "text/plain,*/*",
    }
    try:
        with urlopen(Request(url, headers=headers), timeout=15) as response:
            text = response.read(8_000_000).decode("utf-8-sig", errors="replace")
    except Exception:
        return {}

    wanted_isin = str(isin or "").strip().upper()
    wanted_names = [
        re.sub(r"[^a-z0-9]", "", str(name or "").lower())
        for name in scheme_names if str(name or "").strip()
    ]
    rows = []
    for raw_line in text.splitlines():
        parts = [part.strip() for part in raw_line.strip().split(";")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        # AMFI currently uses an 8-column layout (Plan/Option inserted);
        # retain compatibility with the older 6-column format.
        if len(parts) >= 8:
            scheme_isins = [parts[1].upper(), parts[2].upper()]
            scheme_name, nav_raw, nav_date = parts[3], parts[6], parts[7]
        else:
            scheme_isins = [parts[1].upper(), parts[2].upper()]
            scheme_name, nav_raw, nav_date = parts[3], parts[4], parts[5]
        try:
            nav_value = float(nav_raw.replace(",", ""))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(nav_value) or nav_value <= 0:
            continue
        score = 0
        if wanted_isin and wanted_isin in scheme_isins:
            score = 100
        else:
            normalized_scheme = re.sub(r"[^a-z0-9]", "", scheme_name.lower())
            for wanted in wanted_names:
                if wanted and normalized_scheme == wanted:
                    score = max(score, 95)
                elif wanted and (wanted in normalized_scheme or normalized_scheme in wanted):
                    score = max(score, 85)
        if score:
            rows.append((score, scheme_name, nav_value, nav_date))

    if not rows:
        return {}
    rows.sort(key=lambda row: (row[0], row[3]), reverse=True)
    _, scheme_name, nav_value, nav_date = rows[0]
    display_date = str(nav_date or "").strip()
    try:
        parsed_date = pd.to_datetime(display_date, dayfirst=True, errors="coerce")
        if pd.notna(parsed_date):
            display_date = parsed_date.strftime("%d %b %Y").upper()
    except Exception:
        pass
    return {
        "scheme_name": scheme_name,
        "nav": nav_value,
        "nav_date": display_date,
        "source": "AMFI",
    }


def _etf_fund_operation_value(frame: Any, attribute_names: tuple[str, ...]) -> float:
    """Read a named metric from yfinance FundsData.fund_operations."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return np.nan
    wanted = {
        re.sub(r"[^a-z0-9]", "", str(name).lower())
        for name in attribute_names
    }
    try:
        for index_value, row in frame.iterrows():
            normalized_index = re.sub(r"[^a-z0-9]", "", str(index_value).lower())
            if normalized_index not in wanted:
                continue
            values = list(row.values) if isinstance(row, pd.Series) else [row]
            for value in values:
                parsed = safe_num(value)
                if np.isfinite(parsed):
                    return float(parsed)
    except Exception:
        return np.nan
    return np.nan


@st.cache_data(ttl=1800, show_spinner=False)
def get_etf_profile_data(symbol: str, company_name: str = "") -> dict[str, Any]:
    """Collect ETF overview metrics without substituting unrelated stock fields."""
    info = get_company_info(symbol) or {}
    base_symbol = _etf_symbol_base(symbol)
    nse_record = next(
        (
            item for item in get_nse_etf_master()
            if str(item.get("symbol") or "").upper() == base_symbol
        ),
        {},
    )

    ticker = None
    funds_data = None
    fund_overview: dict[str, Any] = {}
    fund_operations = pd.DataFrame()
    try:
        ticker = yf.Ticker(symbol)
        funds_data = getattr(ticker, "funds_data", None)
        if funds_data is not None:
            try:
                value = getattr(funds_data, "fund_overview", {})
                fund_overview = value if isinstance(value, dict) else {}
            except Exception:
                fund_overview = {}
            try:
                value = getattr(funds_data, "fund_operations", pd.DataFrame())
                fund_operations = value if isinstance(value, pd.DataFrame) else pd.DataFrame()
            except Exception:
                fund_operations = pd.DataFrame()
    except Exception:
        pass

    def first_numeric(*values: Any) -> float:
        for value in values:
            parsed = safe_num(value)
            if np.isfinite(parsed):
                return float(parsed)
        return np.nan

    # AUM: prefer explicit crore units, otherwise convert raw INR to crore.
    aum_crores = first_numeric(
        nse_record.get("aum_crores"),
        info.get("aumCrores"),
        info.get("aum_crores"),
    )
    if not np.isfinite(aum_crores):
        partner_aum = first_numeric(info.get("aum"))
        if np.isfinite(partner_aum):
            # Partner's ETF AUM field is expressed in ₹ crore.
            aum_crores = partner_aum
    if not np.isfinite(aum_crores):
        currency = str(info.get("currency") or "").upper()
        raw_aum = first_numeric(
            info.get("totalAssets"),
            _etf_fund_operation_value(
                fund_operations,
                ("Total Net Assets", "Total Assets", "Net Assets"),
            ),
        )
        if np.isfinite(raw_aum) and currency == "INR":
            aum_crores = raw_aum / 10_000_000.0

    # Expense ratio from explicit percentage fields first, Yahoo's fractional
    # annualReportExpenseRatio/fund operation ratio second.
    nse_expense_ratio = safe_num(nse_record.get("expense_ratio"))
    partner_expense_ratio = safe_num(info.get("expenseRatio"))
    if np.isfinite(nse_expense_ratio):
        # NSE ETF endpoint fields are displayed as percentage points.
        expense_ratio_display = float(nse_expense_ratio)
    elif np.isfinite(partner_expense_ratio):
        # Partner ETF metadata is mapped as percentage points.
        expense_ratio_display = float(partner_expense_ratio)
    else:
        raw_expense = first_numeric(
            info.get("annualReportExpenseRatio"),
            _etf_fund_operation_value(
                fund_operations,
                ("Annual Report Expense Ratio", "Expense Ratio", "Total Expense Ratio"),
            ),
        )
        expense_ratio_display = raw_expense * 100.0 if np.isfinite(raw_expense) else np.nan

    # Tracking error is only shown when a provider reports it.
    tracking_error = first_numeric(
        nse_record.get("tracking_error"),
        info.get("trackingError"),
        info.get("tracking_error"),
    )

    category = (
        str(info.get("mainCategory") or "").strip()
        or str(nse_record.get("category") or "").strip()
        or str(fund_overview.get("categoryName") or "").strip()
        or str(nse_record.get("subcategory") or "").strip()
        or str(info.get("category") or "").strip()
    )

    # NAV is distinct from the exchange traded price. Prefer an actual NAV
    # supplied by NSE/partner, then match the official AMFI daily NAV by ISIN
    # or scheme name. Never substitute the stock's market price.
    nav_value = first_numeric(
        nse_record.get("nav"),
        info.get("nav"),
        info.get("navPrice"),
    )
    nav_date = str(
        nse_record.get("nav_date")
        or info.get("navDate")
        or info.get("nav_date")
        or ""
    ).strip()
    nav_source = "NSE/provider" if np.isfinite(nav_value) else ""

    if not np.isfinite(nav_value) or not nav_date:
        isin = str(nse_record.get("isin") or info.get("isin") or "").strip()
        if not isin and ticker is not None:
            try:
                isin = str(getattr(ticker, "isin", "") or "").strip()
            except Exception:
                isin = ""
        scheme_candidates = (
            company_name,
            nse_record.get("name", ""),
            info.get("longName", ""),
            info.get("shortName", ""),
        )
        amfi_nav = get_amfi_latest_scheme_nav(isin, tuple(scheme_candidates))
        if amfi_nav:
            if not np.isfinite(nav_value):
                nav_value = safe_num(amfi_nav.get("nav"))
            if not nav_date:
                nav_date = str(amfi_nav.get("nav_date") or "")
            if np.isfinite(safe_num(amfi_nav.get("nav"))):
                nav_source = "AMFI"

    # Benchmark prefers a proper provider benchmark label; NSE's assets field
    # is used as the official underlying descriptor where available.
    benchmark = (
        str(info.get("benchmarkIndex") or info.get("benchmarkName") or info.get("benchmark") or "").strip()
        or str(nse_record.get("benchmark") or "").strip()
        or str(nse_record.get("underlying") or "").strip()
    )
    benchmark_lower = benchmark.lower()
    if "gold" in benchmark_lower and "physical" not in benchmark_lower:
        benchmark = "Price of Physical Gold"
    elif "silver" in benchmark_lower and "physical" not in benchmark_lower:
        benchmark = "Price of Physical Silver"

    def pct_value(value: float, fractional: bool = False) -> str:
        if not np.isfinite(value):
            return "—"
        shown = value * 100.0 if fractional else value
        return f"{shown:.2f}%"

    return {
        "aum_crores": aum_crores,
        "aum_display": f"₹{aum_crores:,.2f} crores" if np.isfinite(aum_crores) else "—",
        "expense_ratio": expense_ratio_display,
        "expense_ratio_display": pct_value(expense_ratio_display),
        "tracking_error": tracking_error,
        "tracking_error_display": pct_value(tracking_error),
        "main_category": category or "—",
        "nav": nav_value,
        "nav_display": f"{nav_value:,.2f}" if np.isfinite(nav_value) else "—",
        "nav_date": nav_date.upper() if nav_date else "—",
        "benchmark_index": benchmark or "—",
        "nav_source": nav_source or "Not available",
    }


@st.cache_data(ttl=1800, show_spinner=False)
def partner_financial_statement(symbol: str, statement: str, frequency: str, reporting_basis: str = "standalone") -> pd.DataFrame:
    """Fetch a partner statement when the authenticated provider exposes it."""
    record = partner_company_records(symbol)
    isin = str(record.get("isin", "")).strip()
    if not isin:
        return pd.DataFrame()
    quarterly = str(frequency).lower().startswith("q")
    statement_key = str(statement).lower()
    if statement_key == "income statement" and quarterly:
        data = partner_api_get(f"stocks/financials/{isin}/quarterly", json.dumps({
            "reporting_basis": reporting_basis.lower(), "limit": 40,
        }))
        items = data.get("items", []) if isinstance(data, dict) else []
        rows = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
        if not rows:
            return pd.DataFrame()
        metric_map = {
            "Total Revenue": "revenue", "Other Income": "otherIncome",
            "Total Expenses": "expenses", "EBITDA": "ebitda",
            "Depreciation And Amortization": "depreciation", "Interest Expense": "interest",
            "Profit Before Tax": "pbt", "Tax Provision": "tax", "Net Income": "pat",
            "EPS": "eps", "Operating Margin %": "ebitdaMargin",
        }
        data_rows: dict[str, list[Any]] = {label: [] for label in metric_map}
        data_rows["Operating Income"] = []
        periods = []
        for item in rows:
            periods.append(pd.to_datetime(item.get("periodEnd"), errors="coerce"))
            for label, field in metric_map.items():
                data_rows[label].append(item.get(field))
            ebitda = safe_num(item.get("ebitda"))
            depreciation = safe_num(item.get("depreciation"))
            # EBIT is derived from provider-reported EBITDA less depreciation.
            data_rows["Operating Income"].append(ebitda - depreciation if np.isfinite(ebitda) and np.isfinite(depreciation) else np.nan)
        frame = pd.DataFrame(data_rows, index=pd.DatetimeIndex(periods)).T
        frame.columns.name = "Period"
        frame.attrs["amount_unit"] = "Cr"
        frame.attrs["source"] = "Authenticated partner quarterly financials"
        return frame
    api_suffix = {"income statement": "pl", "balance sheet": "bs", "cash flow": "cf"}.get(statement_key)
    if not api_suffix:
        return pd.DataFrame()
    data = partner_api_get(f"stocks/financials/{isin}/{api_suffix}", json.dumps({
        "period_type": "quarterly" if quarterly else "annual", "limit": 10,
    }))
    periods = data.get("periods", []) if isinstance(data, dict) else []
    metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
    if isinstance(metrics, dict) and periods:
        frame = pd.DataFrame({str(name): values for name, values in metrics.items()}, index=pd.to_datetime(periods, errors="coerce")).T
        frame.attrs["source"] = "Authenticated partner financial statements"
        # API documentation does not specify the units for all legacy statement
        # endpoints, so retain the raw values rather than applying a guessed scale.
        frame.attrs["amount_unit"] = data.get("amountUnit", "raw")
        return frame
    return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def get_statements(symbol: str, frequency: str = "annual", reporting_basis: str = "standalone") -> dict[str, pd.DataFrame]:
    """Fetch authenticated partner statements when available, otherwise Yahoo."""
    quarterly = str(frequency).lower().startswith("q")
    output: dict[str, pd.DataFrame] = {}
    if get_partner_api_key():
        for label in ("Income statement", "Balance sheet", "Cash flow"):
            partner_frame = partner_financial_statement(symbol, label, frequency, reporting_basis)
            if not partner_frame.empty:
                output[label] = partner_frame
    missing = {"Income statement": "quarterly_income_stmt" if quarterly else "income_stmt",
               "Balance sheet": "quarterly_balance_sheet" if quarterly else "balance_sheet",
               "Cash flow": "quarterly_cashflow" if quarterly else "cashflow"}
    if all(label in output for label in missing):
        return output
    raw_symbol = str(symbol or "").strip().upper()
    yahoo_candidates = [symbol]
    if raw_symbol.endswith(".BO"):
        primary_identity = _get_secondary_company_fundamentals(raw_symbol) or {}
        nse_crosswalk = resolve_nse_security_for_stock(raw_symbol, primary_identity)
        nse_base = str(nse_crosswalk.get("symbol") or "").strip().upper()
        nse_alternate = f"{nse_base}.NS" if nse_base else ""
        alternate_identity = _get_secondary_company_fundamentals(nse_alternate) if nse_alternate else {}
        alternate_matches_master = bool(nse_crosswalk.get("record")) and _company_records_match(
            alternate_identity, nse_crosswalk.get("record", {})
        )
        if nse_alternate and nse_alternate not in yahoo_candidates and (
            _company_records_match(primary_identity, alternate_identity)
            or alternate_matches_master
            or (nse_crosswalk.get("source") == "NSE equity master matched by ISIN" and alternate_identity)
        ):
            yahoo_candidates.append(nse_alternate)
    for yahoo_symbol in yahoo_candidates:
        if all(label in output and not output[label].empty for label in missing):
            break
        try:
            ticker = yf.Ticker(yahoo_symbol)
        except Exception:
            continue
        for label, attr in missing.items():
            if label in output and not output[label].empty:
                continue
            try:
                result = getattr(ticker, attr)
                if isinstance(result, pd.DataFrame) and not result.empty:
                    output[label] = result
                else:
                    output.setdefault(label, pd.DataFrame())
            except Exception:
                output.setdefault(label, pd.DataFrame())
    return {label: output.get(label, pd.DataFrame()) for label in missing}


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
    # Financial statements are consistently presented in Crores (₹ Cr).
    if str(frame.attrs.get("amount_unit", "")).strip().lower() == "cr":
        return result
    return result / 10_000_000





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


def _parse_rss_timestamp(value: str) -> str | None:
    """Parse an RSS publication date into a normalized UTC ISO timestamp."""
    raw = str(value or "").strip()
    if not raw or raw == "Publication date unavailable":
        return None
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()
    except Exception:
        try:
            parsed = pd.to_datetime(raw, utc=True, errors="coerce")
            return parsed.isoformat() if not pd.isna(parsed) else None
        except Exception:
            return None


def fetch_rss_entries(feed_url: str, limit: int = 20) -> list[dict[str, str]]:
    """Fetch RSS headlines with publication timestamps and stripped summaries."""
    request = Request(
        feed_url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; STOCKVISION-AI/4.26; +https://streamlit.io)"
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
        published = (item.findtext("pubDate") or "Publication date unavailable").strip()
        raw_summary = item.findtext("description") or ""
        summary = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", html_unescape(raw_summary))).strip()
        entries.append({
            "title": (item.findtext("title") or "Untitled headline").strip(),
            "summary": summary,
            "link": (item.findtext("link") or "").strip(),
            "published": published,
            "published_at": _parse_rss_timestamp(published) or "",
            "source": (source_node.text or "Publisher unavailable").strip()
                if source_node is not None else "Publisher unavailable",
        })
    return entries


FORECAST_NEWS_FEATURES = ml_model.FORECAST_NEWS_FEATURES


def classify_news_event_tags(title: str, summary: str = "") -> list[str]:
    """Tag broad event themes from timestamped headline/summary text."""
    text = f"{title or ''} {summary or ''}".lower()
    terms = {
        "earnings": ("earnings", "results", "revenue", "profit", "quarterly", "guidance", "ebitda", "margin"),
        "regulatory": ("sebi", "rbi", "regulator", "regulatory", "investigation", "penalty", "court", "ban", "approval", "policy"),
        "contract": ("contract", "order win", "wins order", "tender", "partnership", "deal signed", "large order"),
        "macro": ("inflation", "interest rate", "rate cut", "rate hike", "rupee", "crude oil", "geopolitical", "budget", "federal reserve", "central bank"),
    }
    return [tag for tag, phrases in terms.items() if any(phrase in text for phrase in phrases)]


def _news_sentiment_score(title: str, summary: str = "") -> float:
    """Normalize transparent positive/negative keyword counts to [-1, 1]."""
    label, positive_count, negative_count = classify_news_sentiment(title, summary)
    total = positive_count + negative_count
    if total <= 0:
        return 0.0
    return float((positive_count - negative_count) / total)


def archive_forecast_news(symbol: str, entries: list[dict[str, Any]]) -> int:
    """Persist timestamped company news so future forecasts can train without look-ahead."""
    normalized_symbol = str(symbol or "").upper().strip()
    if not normalized_symbol:
        return 0
    retrieved_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for entry in entries or []:
        published_at = _parse_rss_timestamp(entry.get("published_at") or entry.get("published", ""))
        if not published_at:
            # Do not invent dates: untimestamped headlines are display-only.
            continue
        title = str(entry.get("title") or "Untitled headline").strip()
        summary = str(entry.get("summary") or "").strip()
        link = str(entry.get("link") or "").strip()
        source = str(entry.get("source") or "Publisher unavailable").strip()
        identity = link or f"{title}|{published_at}"
        article_id = hashlib.sha256(f"{normalized_symbol}|{identity}".encode("utf-8")).hexdigest()
        tags = ",".join(classify_news_event_tags(title, summary))
        rows.append((
            article_id, normalized_symbol, title, summary, source, link,
            published_at, _news_sentiment_score(title, summary), tags, retrieved_at,
        ))
    if not rows:
        return 0
    with db_connection() as con:
        before = con.total_changes
        con.executemany(
            "INSERT OR IGNORE INTO forecast_news_archive "
            "(article_id,symbol,title,summary,source,link,published_at,sentiment_score,event_tags,retrieved_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        inserted = con.total_changes - before
    return int(inserted)


def record_forecast_news_poll(symbol: str, item_count: int) -> str:
    """Record when the news feed was successfully checked, including empty results."""
    normalized_symbol = str(symbol or "").upper().strip()
    polled_at = datetime.now(timezone.utc).isoformat()
    if normalized_symbol:
        with db_connection() as con:
            con.execute(
                "INSERT OR IGNORE INTO forecast_news_polls(symbol,polled_at,item_count) VALUES(?,?,?)",
                (normalized_symbol, polled_at, int(item_count)),
            )
    return polled_at


def refresh_forecast_news(symbol: str, company_name: str = "") -> tuple[list[dict[str, Any]], int, str | None]:
    """Retrieve and archive latest company-specific Google News RSS entries."""
    base_symbol = str(symbol or "").upper().replace(".NS", "").replace(".BO", "").strip()
    company = re.sub(r"[^A-Za-z0-9 &.-]", " ", str(company_name or "")).strip()
    search_terms = f'"{company}" OR "{base_symbol}"' if company else f'"{base_symbol}"'
    params = urlencode({
        "q": f"{search_terms} stock India",
        "hl": "en-IN", "gl": "IN", "ceid": "IN:en",
    })
    feed_url = f"https://news.google.com/rss/search?{params}"
    entries = fetch_rss_entries(feed_url, 40)
    inserted = archive_forecast_news(symbol, entries)
    record_forecast_news_poll(symbol, len(entries))
    return entries, inserted, None


def load_forecast_news_archive(symbol: str, limit: int = 5000) -> list[dict[str, Any]]:
    with db_connection() as con:
        rows = con.execute(
            "SELECT title,summary,source,link,published_at,sentiment_score,event_tags,retrieved_at "
            "FROM forecast_news_archive WHERE symbol=? ORDER BY published_at DESC LIMIT ?",
            (str(symbol or "").upper().strip(), int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def load_forecast_news_polls(symbol: str, limit: int = 5000) -> list[str]:
    with db_connection() as con:
        rows = con.execute(
            "SELECT polled_at FROM forecast_news_polls WHERE symbol=? ORDER BY polled_at DESC LIMIT ?",
            (str(symbol or "").upper().strip(), int(limit)),
        ).fetchall()
    return [str(row[0]) for row in reversed(rows)]


def build_news_feature_frame(
    price_index: Any,
    articles: list[dict[str, Any]],
    poll_times: list[str],
) -> pd.DataFrame:
    """Build point-in-time news features; only sessions with a post-close feed poll are covered."""
    index = pd.DatetimeIndex(pd.to_datetime(price_index, errors="coerce"))
    output = pd.DataFrame(index=index, columns=FORECAST_NEWS_FEATURES + ["news_coverage"], dtype=float)
    output.loc[:, :] = np.nan
    parsed_articles: list[tuple[pd.Timestamp, pd.Timestamp, float, set[str]]] = []
    for article in articles or []:
        stamp = pd.to_datetime(article.get("published_at"), utc=True, errors="coerce")
        retrieved = pd.to_datetime(article.get("retrieved_at"), utc=True, errors="coerce")
        # Both publication time and first-seen time are required. This prevents
        # a feed item added late from leaking backwards into an earlier backtest.
        if pd.isna(stamp) or pd.isna(retrieved):
            continue
        score = safe_num(article.get("sentiment_score"))
        if not np.isfinite(score):
            score = _news_sentiment_score(article.get("title", ""), article.get("summary", ""))
        tags = set(str(article.get("event_tags") or "").split(","))
        parsed_articles.append((stamp, retrieved, float(np.clip(score, -1, 1)), tags))
    parsed_articles.sort(key=lambda item: item[0])
    parsed_polls = sorted(
        stamp for stamp in (pd.to_datetime(value, utc=True, errors="coerce") for value in (poll_times or []))
        if not pd.isna(stamp)
    )
    if not parsed_polls:
        return output

    for row_pos, stamp in enumerate(index):
        if pd.isna(stamp):
            continue
        local_stamp = pd.Timestamp(stamp)
        if local_stamp.tzinfo is None:
            local_stamp = local_stamp.tz_localize("Asia/Kolkata")
        else:
            local_stamp = local_stamp.tz_convert("Asia/Kolkata")
        session_close_utc = (local_stamp.normalize() + pd.Timedelta(hours=15, minutes=30)).tz_convert("UTC")
        # A news poll must already have happened by this session's close.
        # A post-close poll is intentionally usable only for a later session.
        covered = any(pd.Timedelta(0) <= (session_close_utc - poll) <= pd.Timedelta(days=4) for poll in parsed_polls)
        if not covered:
            continue
        relevant = []
        for published, first_seen, score, tags in parsed_articles:
            age_days = (session_close_utc - published).total_seconds() / 86400.0
            available_at_close = first_seen <= session_close_utc and published <= session_close_utc
            if available_at_close and 0 <= age_days <= 7:
                relevant.append((age_days, score, tags))
        row_values: dict[str, float] = {name: 0.0 for name in FORECAST_NEWS_FEATURES}
        for window, feature in [(1, "news_sentiment_1d"), (3, "news_sentiment_3d"), (7, "news_sentiment_7d")]:
            window_items = [item for item in relevant if item[0] <= window]
            if window_items:
                weights = np.asarray([math.exp(-age / 2.5) for age, _, _ in window_items], dtype=float)
                scores = np.asarray([score for _, score, _ in window_items], dtype=float)
                row_values[feature] = float(np.average(scores, weights=weights)) if weights.sum() else 0.0
        recent3 = [item for item in relevant if item[0] <= 3]
        recent7 = [item for item in relevant if item[0] <= 7]
        row_values["news_volume_3d"] = float(len(recent3))
        row_values["news_volume_7d"] = float(len(recent7))
        if recent7:
            scores7 = [score for _, score, _ in recent7]
            row_values["news_positive_share_7d"] = float(np.mean(np.asarray(scores7) > 0))
            row_values["news_negative_share_7d"] = float(np.mean(np.asarray(scores7) < 0))
            row_values["news_earnings_events_7d"] = float(sum("earnings" in tags for _, _, tags in recent7))
            row_values["news_regulatory_events_7d"] = float(sum("regulatory" in tags for _, _, tags in recent7))
            row_values["news_contract_events_7d"] = float(sum("contract" in tags for _, _, tags in recent7))
            row_values["news_macro_events_7d"] = float(sum("macro" in tags for _, _, tags in recent7))
        for name, value in row_values.items():
            output.iat[row_pos, output.columns.get_loc(name)] = value
        output.iat[row_pos, output.columns.get_loc("news_coverage")] = 1.0
    return output


def summarize_recent_news(articles: list[dict[str, Any]], days: int = 7) -> dict[str, Any]:
    """Summarize recent archived news for display only; it is not a price adjustment."""
    now = pd.Timestamp.now(tz="UTC")
    recent = []
    for article in articles or []:
        published = pd.to_datetime(article.get("published_at"), utc=True, errors="coerce")
        if pd.isna(published) or not (pd.Timedelta(0) <= now - published <= pd.Timedelta(days=days)):
            continue
        recent.append(article)
    scores = [safe_num(item.get("sentiment_score")) for item in recent]
    scores = [value for value in scores if np.isfinite(value)]
    average = float(np.mean(scores)) if scores else 0.0
    label = "Positive" if average > 0.12 else "Negative" if average < -0.12 else "Neutral"
    return {"count": len(recent), "score": average, "label": label, "articles": recent[:8]}


def render_forecast_news_intelligence(symbol: str, news_summary: dict[str, Any] | None = None) -> None:
    """Show the timestamped company-news context used by the forecasting workflow."""
    articles = load_forecast_news_archive(symbol)
    summary = news_summary or summarize_recent_news(articles)
    st.markdown("### News intelligence")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Headlines · last 7 days", f"{summary.get('count', 0):,}")
    metric_cols[1].metric("7-day sentiment", str(summary.get("label", "Neutral")))
    metric_cols[2].metric("Sentiment score", f"{summary.get('score', 0.0):+.2f}")
    st.caption("Only timestamped news available at forecast time is eligible for model input.")
    recent = summary.get("articles", [])
    if recent:
        with st.expander("Recent timestamped headlines", expanded=False):
            for article in recent:
                sentiment, _, _ = classify_news_sentiment(article.get("title", ""), article.get("summary", ""))
                left, right = st.columns([5, 1])
                with left:
                    st.markdown(f"**{article.get('title', 'Untitled headline')}**")
                    st.caption(f"{article.get('source', 'Publisher unavailable')} · {article.get('published_at', 'Timestamp unavailable')}")
                    if article.get("link"):
                        st.markdown(f"[Open original article]({article['link']})")
                with right:
                    render_sentiment_badge(sentiment)


def short_num(value: Any) -> str:
    """Format large INR/provider values using the global Cr/Mn/Bn display unit."""
    try:
        number = float(value)
        if not np.isfinite(number):
            return "—"
        unit = st.session_state.get("sv_display_unit", "Cr")
        scale = {"Cr": 1e7, "Mn": 1e6, "Bn": 1e9}.get(unit, 1e7)
        if abs(number) >= 1000 or unit in {"Cr", "Mn", "Bn"}:
            return f"{number / scale:,.2f} {unit}"
        return f"{number:,.2f}"
    except (TypeError, ValueError):
        return "—"


def short_count(value: Any) -> str:
    """Compact share/employee counts independently of the financial amount unit."""
    try:
        number = float(value)
        if not np.isfinite(number):
            return "—"
        for suffix, scale in [("B", 1e9), ("M", 1e6), ("K", 1e3)]:
            if abs(number) >= scale:
                return f"{number / scale:,.2f}{suffix}"
        return f"{number:,.2f}"
    except (TypeError, ValueError):
        return "—"


# 06. UI HELPERS / REUSABLE PRESENTATION ------------------------------------
def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='sv-eyebrow'>{kicker}</div>"
        f"<div class='sv-page-title'>{title}</div>",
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
    source = str(getattr(frame, "attrs", {}).get("data_source") or DATA_SOURCE) if frame is not None else DATA_SOURCE
    st.caption(
        f"Source: {source} · Latest observation: {stamp} · "
        "Historical/provider data; not guaranteed real-time."
    )


def symbol_input(key: str, default: str = "RELIANCE") -> str:
    raw = st.text_input(
        "Exchange ticker",
        value=default,
        key=key,
        placeholder="RELIANCE or RELIANCE.NS",
        help="Search or enter an NSE-listed equity ticker.",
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


@st.cache_data(ttl=300, show_spinner=False)
def find_yahoo_instrument_results(query: str) -> list[dict[str, str]]:
    """Search Yahoo's instrument catalogue across equities, ETFs, futures, options and commodities."""
    clean_query = str(query or "").strip()
    if len(clean_query) < 1:
        return []
    matches: list[dict[str, str]] = []
    seen: set[str] = set()
    try:
        search_class = getattr(yf, "Search", None)
        if search_class is None:
            return []
        response = search_class(clean_query, max_results=35)
        quotes = getattr(response, "quotes", []) or []
        for quote in quotes:
            symbol = str(quote.get("symbol") or "").strip().upper()
            if not symbol or symbol in seen:
                continue
            quote_type = str(quote.get("quoteType") or "").strip().upper()
            name = str(quote.get("shortname") or quote.get("longname") or symbol).strip()
            exchange_raw = str(quote.get("exchangeDisp") or quote.get("exchDisp") or quote.get("exchange") or "").strip()
            haystack = f"{name} {symbol}".upper()
            if quote_type in {"FUTURE", "FUTURES", "OPTION", "OPTIONS", "WARRANT"}:
                category = "F&O"
            elif quote_type in {"EQUITY", "ETF", "ETFS"}:
                category = "Stocks"
            elif quote_type in {"INDEX", "MUTUALFUND"}:
                category = "All"
            else:
                continue
            seen.add(symbol)
            exchange = exchange_raw or "Yahoo Finance"
            matches.append({
                "name": name,
                "symbol": symbol,
                "category": category,
                "exchange": exchange,
                "quote_type": quote_type or category,
            })
    except Exception:
        return []
    return matches[:35]


@st.cache_data(ttl=600, show_spinner=False)
@st.cache_data(ttl=600, show_spinner=False)
def find_yahoo_equity_symbols(query: str) -> list[tuple[str, str]]:
    """Secondary global-search fallback when Kotak Neo has no matching cash instrument."""
    matches: list[tuple[str, str]] = []
    try:
        search_class = getattr(yf, "Search", None)
        if search_class is not None:
            response = search_class(query, max_results=30)
            for quote in getattr(response, "quotes", []) or []:
                symbol = str(quote.get("symbol", "")).upper()
                qtype = str(quote.get("quoteType", "")).upper()
                if symbol.endswith((".NS", ".BO")) and qtype in {"EQUITY", "ETF"}:
                    name = str(quote.get("shortname") or quote.get("longname") or symbol)
                    matches.append((name, symbol))
    except Exception:
        pass
    return list(dict.fromkeys(matches))[:20]



_CHART_RENDER_INDEX = 0

def _chart_identity(fig: go.Figure) -> str:
    """Stable identity from chart structure and x-domain, not changing y-values."""
    try:
        parts = [str(fig.layout.title.text or "")]
        for trace in fig.data:
            xs = list(trace.x) if getattr(trace, "x", None) is not None else []
            parts.append(str(getattr(trace, "type", "trace")))
            parts.append(str(getattr(trace, "name", "")))
            parts.append(str(len(xs)))
            if xs:
                parts.append(str(xs[0]))
                parts.append(str(xs[-1]))
        raw = "|".join(parts)
    except Exception:
        raw = str(len(getattr(fig, "data", [])))
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def render_chart(fig: go.Figure, *args: Any, **kwargs: Any) -> Any:
    """Render a stable, non-selectable chart across the entire application.

    Box/lasso selection and drag-zoom can leave grey selection overlays or a
    confusing zoom rectangle when users are trying to scroll the page. Disable
    all drag gestures globally, clear any persisted Plotly selections, and bump
    the widget/UI revision so charts mounted by earlier versions cannot retain
    an old interaction state. Hover and the camera/reset controls remain usable.
    """
    global _CHART_RENDER_INDEX
    _CHART_RENDER_INDEX += 1
    explicit_key = kwargs.pop("key", None)
    data_identity = _chart_identity(fig)
    versioned_identity = f"v4170_{data_identity}"
    if explicit_key:
        # Versioned key remounts charts created before the interaction fix.
        chart_key = f"{explicit_key}_{versioned_identity}"
    else:
        chart_key = f"sv_chart_{versioned_identity}_{_CHART_RENDER_INDEX}"

    fixed_dimensions = bool(kwargs.pop("fixed_dimensions", False))
    config = dict(kwargs.pop("config", {}) or {})
    config.update({
        "scrollZoom": False,
        # Fixed-size cards must not be resized by Plotly when the browser
        # viewport changes. All other charts retain their responsive behavior.
        "responsive": not fixed_dimensions,
        "displaylogo": False,
        "doubleClick": False,
    })
    removed = list(config.get("modeBarButtonsToRemove", []) or [])
    # Remove every mode-bar tool that activates a drag-selection or pan/zoom
    # gesture. Keep camera download, hover, and reset/autoscale controls.
    for button_name in (
        "pan2d", "select2d", "lasso2d", "zoom2d", "zoomIn2d", "zoomOut2d",
    ):
        if button_name not in removed:
            removed.append(button_name)
    config["modeBarButtonsToRemove"] = removed
    if config.get("displayModeBar", True):
        added = list(config.get("modeBarButtonsToAdd", []) or [])
        if "resetScale2d" not in added:
            added.append("resetScale2d")
        config["modeBarButtonsToAdd"] = added

    height = getattr(fig.layout, "height", None) or 420
    # No drag-mode: pointer drags cannot create selection rectangles, pan the
    # plot, or zoom into a box. Normal browser/page scrolling is unaffected.
    fixed_width = kwargs.get("width") if fixed_dimensions else None
    if fixed_dimensions:
        if not isinstance(fixed_width, (int, float)):
            fixed_width = getattr(fig.layout, "width", None) or 380
        fixed_width = int(fixed_width)
    fig.update_layout(
        height=int(height),
        width=fixed_width if fixed_dimensions else getattr(fig.layout, "width", None),
        autosize=not fixed_dimensions,
        dragmode=False,
        selections=[],
        selectionrevision=f"sv_no_selection_{versioned_identity}",
        uirevision=f"sv_chart_stable_v4_17_0_{versioned_identity}",
    )
    for axis_name in list(fig.layout):
        if re.fullmatch(r"xaxis\d*", str(axis_name)):
            axis = fig.layout[axis_name]
            if axis.type == "date" and axis.range is None:
                axis.autorange = True
    if fixed_dimensions:
        kwargs["width"] = fixed_width
    else:
        kwargs.setdefault("width", "stretch")
    return st.plotly_chart(fig, *args, key=chart_key, config=config, **kwargs)


# Round numeric table values for presentation only; calculations keep full precision.
# Streamlit exposes the top-level command as st._main.dataframe. Resolve that
# native DeltaGenerator method directly: a previous app version may have left a
# monkey-patched st.dataframe alias in the long-lived Streamlit process. Calling
# the module alias would then re-enter the old wrapper and recurse indefinitely.
_NATIVE_ST_DATAFRAME = get_native_dataframe_api(st, DeltaGenerator)

def sv_dataframe(data: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(data, pd.DataFrame):
        data = data.copy()
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns):
            data[numeric_columns] = data[numeric_columns].round(2)
    return _NATIVE_ST_DATAFRAME(data, *args, **kwargs)


def chart_layout(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        autosize=True,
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
    # Enable autorange only where the chart has no explicitly data-derived range.
    # This preserves the tight padded ranges set on price charts and still lets
    # ordinary indicator/financial charts scale naturally.
    for axis_name in list(fig.layout):
        if re.fullmatch(r"yaxis\d*", str(axis_name)):
            axis = fig.layout[axis_name]
            if axis.range is None:
                axis.autorange = True
                if axis.rangemode is None:
                    axis.rangemode = "normal"
    return fig


def _set_alert_choice_value(state_key: str, selected_value: str) -> None:
    """Set the canonical selected value for an alert-composer choice."""
    st.session_state[state_key] = selected_value


def render_alert_choice_buttons(
    options: list[str],
    default: str,
    key: str,
    widths: list[float] | None = None,
) -> str:
    """Render alert toggles with an explicit blue selected state (no native red skin)."""
    clean_options = [str(option) for option in options]
    if not clean_options:
        return str(default)

    selected = st.session_state.get(key, default)
    if selected not in clean_options:
        selected = default if default in clean_options else clean_options[0]
        st.session_state[key] = selected

    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", str(key))
    group_key = f"sv_alert_choice_group_{safe}"
    active_item_key = f"sv_alert_choice_item_{safe}_{_slug(selected)}"

    st.markdown(
        f"""
        <style>
        .st-key-{group_key} [data-testid="stHorizontalBlock"] {{
            display:flex!important;align-items:stretch!important;gap:0!important;
            border:1px solid #465365!important;border-radius:9px!important;
            overflow:hidden!important;background:transparent!important;
        }}
        .st-key-{group_key} [data-testid="column"] {{
            min-width:0!important;padding:0!important;margin:0!important;
        }}
        .st-key-{group_key} [data-testid="stElementContainer"],
        .st-key-{group_key} [data-testid="stButton"] {{
            width:100%!important;min-width:0!important;margin:0!important;padding:0!important;
        }}
        .st-key-{group_key} [data-testid="stButton"] > button {{
            display:flex!important;align-items:center!important;justify-content:center!important;
            width:100%!important;min-width:0!important;height:38px!important;min-height:38px!important;
            padding:0 8px!important;border:0!important;border-right:1px solid #384657!important;
            border-radius:0!important;background:transparent!important;background-color:transparent!important;
            color:#c4d0df!important;font-size:12px!important;font-weight:650!important;
            box-shadow:none!important;white-space:nowrap!important;
        }}
        .st-key-{group_key} [data-testid="column"]:last-child [data-testid="stButton"] > button {{
            border-right:0!important;
        }}
        .st-key-{group_key} .st-key-{active_item_key} [data-testid="stButton"] > button {{
            background:rgba(22,143,224,.13)!important;background-color:rgba(22,143,224,.13)!important;
            color:#73C8F5!important;box-shadow:inset 0 0 0 1px #168FE0!important;
            font-weight:800!important;
        }}
        .st-key-{group_key} [data-testid="stButton"] > button:hover {{
            background:rgba(22,143,224,.07)!important;color:#EAF6FF!important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    column_widths = widths if widths and len(widths) == len(clean_options) else [1] * len(clean_options)
    with st.container(key=group_key):
        columns = st.columns(column_widths, gap=None)
        for column, option in zip(columns, clean_options):
            with column:
                item_key = f"sv_alert_choice_item_{safe}_{_slug(option)}"
                with st.container(key=item_key):
                    st.button(
                        option,
                        key=f"sv_alert_choice_button_{safe}_{_slug(option)}",
                        type="secondary",
                        width="stretch",
                        on_click=_set_alert_choice_value,
                        args=(key, option),
                    )

    return st.session_state.get(key, selected)


def segmented_choice(label: str, options: list[str], default: str, key: str) -> str:
    """Render a content-width blue segmented selector without native theme styles."""
    clean_options = [str(option) for option in options]
    if not clean_options:
        return str(default)

    current = st.session_state.get(key, default)
    if current not in clean_options:
        current = default if default in clean_options else clean_options[0]
        st.session_state[key] = current

    safe_key = re.sub(r"[^a-zA-Z0-9_-]", "_", str(key))
    component_key = f"sv_blue_segmented_{safe_key}"
    event_state_key = f"{component_key}__last_event"

    result = sv_blue_segmented_component(
        options=clean_options,
        selected=current,
        key=component_key,
        default=None,
    )

    if isinstance(result, dict):
        event_id = str(result.get("event_id") or "")
        if event_id and st.session_state.get(event_state_key) != event_id:
            st.session_state[event_state_key] = event_id
            requested = str(result.get("selected") or "")
            if requested in clean_options:
                st.session_state[key] = requested
                current = requested

    return st.session_state.get(key, current)


_SENTIMENT_POSITIVE = {
    "growth", "profit", "surge", "rises", "rise", "upgrade", "record", "strong",
    "gain", "gains", "expands", "wins", "beats", "approval", "approved", "launch",
    "launches", "contract", "order", "orders", "recovery", "improves", "improved",
    "outperform", "dividend", "buyback", "partnership", "investment", "breakthrough",
}
_SENTIMENT_NEGATIVE = {
    "loss", "falls", "fall", "drop", "drops", "decline", "fraud", "probe", "weak",
    "downgrade", "crash", "debt", "cuts", "cut", "misses", "miss", "warning", "ban",
    "penalty", "default", "resigns", "resignation", "slump", "selloff", "recall",
    "investigation", "lawsuit", "underperforms", "concern", "concerns", "delay",
}

def classify_news_sentiment(title: str, summary: str = "") -> tuple[str, int, int]:
    """Transparent keyword heuristic on available headline/summary text."""
    words = set(re.findall(r"[a-z]+", f"{title or ''} {summary or ''}".lower()))
    positive_count = len(words & _SENTIMENT_POSITIVE)
    negative_count = len(words & _SENTIMENT_NEGATIVE)
    label = "Positive" if positive_count > negative_count else "Negative" if negative_count > positive_count else "Neutral"
    return label, positive_count, negative_count


def render_sentiment_badge(label: str) -> None:
    tone = {"Positive": "positive", "Negative": "negative"}.get(label, "neutral")
    st.markdown(f"<span class='sv-sentiment {tone}'>{label}</span>", unsafe_allow_html=True)


_FINANCIAL_CHART_PALETTE = ["#56B4E9", "#3AC8A5", "#B49AFF", "#E6B85F", "#D98AB7", "#7FA7AA", "#98A7F8", "#D08C65"]

def render_financial_metric_charts(
    display: pd.DataFrame,
    *,
    currency: bool = True,
    key_prefix: str = "financial",
    chart_height: int = 340,
    columns_count: int = 2,
) -> None:
    """Render every available financial metric as a compact chart card."""
    if display is None or display.empty:
        return
    metrics = [name for name in display.columns if pd.to_numeric(display[name], errors="coerce").notna().any()]
    if not metrics:
        return
    cols = st.columns(columns_count, gap="medium")
    for index, metric_name in enumerate(metrics):
        values = pd.to_numeric(display[metric_name], errors="coerce").dropna().sort_index()
        if values.empty:
            continue
        labels = [pd.Timestamp(x).strftime("%b '%y") if not isinstance(x, str) else str(x) for x in values.index]
        color = _FINANCIAL_CHART_PALETTE[index % len(_FINANCIAL_CHART_PALETTE)]
        fig = go.Figure(go.Bar(
            x=labels, y=values.to_numpy(dtype=float),
            marker_color=color,
            text=[f"{v:,.2f}" for v in values], textposition="outside",
            cliponaxis=False,
            hovertemplate=("<b>" + str(metric_name) + "</b><br>%{x}<br>" + ("₹" if currency else "") + "%{y:,.2f}" + (" Cr" if currency else "") + "<extra></extra>"),
        ))
        fig.update_layout(
            title=dict(text=str(metric_name), x=0.02, xanchor="left", font=dict(size=13)),
            height=chart_height, showlegend=False,
            margin=dict(l=12, r=12, t=38, b=28),
            bargap=0.28,
        )
        fig.update_yaxes(title_text="₹ Cr" if currency else "Ratio / %", tickformat=".2s" if currency else ".2f")
        with cols[index % columns_count]:
            with st.container(border=True):
                render_chart(chart_layout(fig, chart_height, False), width="stretch", config={"displayModeBar": False})


def raw_statement_as_crore(frame: pd.DataFrame) -> pd.DataFrame:
    """Format raw provider statement currency cells as readable ₹ Cr strings.

    Provider statements commonly contain numeric dtypes. Assigning a formatted
    string into those columns raises a TypeError in newer pandas releases
    (including pandas 3.x) because silent dtype upcasting is no longer allowed.
    Convert the display copy to object dtype first and assign by integer position
    so mixed numeric/text columns and duplicate row labels are handled safely.
    The source frame is never modified.
    """
    if frame is None or frame.empty:
        return frame
    result = frame.astype(object).copy()
    amount_unit = str(getattr(frame, "attrs", {}).get("amount_unit", "")).strip().lower()
    scale = 1.0 if amount_unit == "cr" else 10_000_000.0
    non_currency_terms = ("rate", "margin", "ratio", "percent", "percentage", "yield", "per share", "eps", "growth")
    for row_pos, row_label in enumerate(frame.index):
        label = str(row_label).lower()
        if any(term in label for term in non_currency_terms):
            continue
        for col_pos in range(len(frame.columns)):
            value = safe_num(frame.iloc[row_pos, col_pos])
            if np.isfinite(value):
                result.iat[row_pos, col_pos] = f"₹{value / scale:,.2f} Cr"
    result.attrs.update(getattr(frame, "attrs", {}))
    return result


def render_return_distribution(returns: pd.Series, key_prefix: str) -> None:
    """Explain daily-return frequency with loss/gain bins, a zero line and summary stats."""
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        st.info("Daily return observations are unavailable.")
        return
    mean_value = float(np.mean(values))
    median_value = float(np.median(values))
    volatility = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    best = float(np.max(values))
    worst = float(np.min(values))
    render_risk_stat_cards({
        "Mean daily return": mean_value,
        "Median daily return": median_value,
        "Daily volatility": volatility,
        "Best day": best,
        "Worst day": worst,
    })
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        low, high = low - 0.005, high + 0.005
    edges = np.linspace(low, high, 36)
    counts, edges = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    colors = ["#EF777D" if center < 0 else "#43C99C" for center in centers]
    custom = np.column_stack([edges[:-1], edges[1:]])
    fig = go.Figure(go.Bar(
        x=centers, y=counts, marker_color=colors, customdata=custom,
        hovertemplate="Return range: %{customdata[0]:+.2%} to %{customdata[1]:+.2%}<br>Trading days: %{y}<extra></extra>",
        name="Trading days", opacity=0.92,
    ))
    fig.add_vline(x=0, line_color="#E9EFF7", line_width=1.4, line_dash="dash", annotation_text="0%", annotation_position="top")
    fig.update_layout(
        title="Daily return distribution",
        xaxis_title="Daily return (%)", yaxis_title="Number of trading days",
        xaxis_tickformat=".0%", height=375,
        margin=dict(l=54, r=24, t=54, b=50), bargap=0.05,
        showlegend=False,
    )
    render_chart(chart_layout(fig, 375, False), width="stretch", config={"displayModeBar": False})
    st.caption(f"Based on {values.size:,} daily observations. Bars left of zero are negative sessions; bars right of zero are positive sessions. {key_prefix}.")


def _dynamic_price_range(values: Any, pad_fraction: float = 0.045) -> list[float] | None:
    """Calculate a padded, data-driven Y range; avoids forcing price charts to zero."""
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
        array = array[np.isfinite(array)]
        if array.size == 0:
            return None
        low, high = float(array.min()), float(array.max())
        span = high - low
        padding = span * pad_fraction if span > 0 else max(abs(high) * pad_fraction, 0.01)
        return [low - padding, high + padding]
    except Exception:
        return None


def candlestick_period_ms(index: Any) -> int:
    """Infer candle period from observed timestamps for correct candle widths."""
    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(index)).dropna().unique().sort_values()
        if len(stamps) < 2:
            return 86_400_000
        gaps = np.diff(stamps.asi8) / 1_000_000
        gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
        if not len(gaps):
            return 86_400_000
        median = float(np.median(gaps))
        if median <= 7 * 60 * 1000:
            return 5 * 60 * 1000
        if median <= 20 * 60 * 1000:
            return 15 * 60 * 1000
        if median <= 90 * 60 * 1000:
            return 60 * 60 * 1000
        if median <= 36 * 60 * 60 * 1000:
            return 86_400_000
        return 7 * 86_400_000
    except Exception:
        return 86_400_000


def market_chart_rangebreaks(index: Any) -> list[dict[str, Any]]:
    """Hide weekends and, for intraday bars, non-session hours on NSE/BSE charts."""
    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(index)).dropna().sort_values()
        if len(stamps) < 2:
            return [dict(bounds=["sat", "mon"])]
        median_minutes = float(np.median(np.diff(stamps.asi8) / 60_000_000_000))
        breaks: list[dict[str, Any]] = [dict(bounds=["sat", "mon"])]
        if median_minutes < 180:
            breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
        return breaks
    except Exception:
        return [dict(bounds=["sat", "mon"])]


def prepare_chart_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-validate OHLCV, sort timestamps and reject malformed candles."""
    return clean_ohlcv_frame(frame)




def technical_chart(
    frame: pd.DataFrame,
    title: str,
    overlays: list[str] | None = None,
    show_volume: bool = True,
) -> go.Figure:
    """Clean candlestick chart with stable candle widths and a volume pane."""
    data = add_indicators(prepare_chart_bars(frame))
    rows = 2 if show_volume else 1
    heights = [0.78, 0.22] if show_volume else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=heights)
    if data.empty:
        fig.update_layout(title=title)
        return chart_layout(fig, 650 if show_volume else 540)
    period_ms = candlestick_period_ms(data.index)
    fig.add_trace(go.Candlestick(
        x=data.index, open=data.Open, high=data.High, low=data.Low, close=data.Close,
        name="OHLC", whiskerwidth=0.5,
        increasing_line_color=C["green"], decreasing_line_color=C["red"],
        increasing_fillcolor=C["green"], decreasing_fillcolor=C["red"],
        uid="stockvision-technical-ohlc",
    ), row=1, col=1)
    styles = {
        "SMA20": ("SMA 20", C["gold"]),
        "SMA50": ("SMA 50", C["blue"]),
        "SMA200": ("SMA 200", C["accent"]),
        "EMA20": ("EMA 20", C["purple"]),
        "EMA50": ("EMA 50", C["red"]),
    }
    for column in overlays or []:
        if column in styles and data[column].notna().any():
            label, color = styles[column]
            fig.add_trace(go.Scatter(
                x=data.index, y=data[column], name=label, mode="lines",
                line=dict(width=1.45, color=color), connectgaps=False,
                uid=f"stockvision-{column.lower()}",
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
    fig.update_xaxes(type="date", rangebreaks=market_chart_rangebreaks(data.index), row=1, col=1)
    if show_volume:
        fig.update_xaxes(type="date", rangebreaks=market_chart_rangebreaks(data.index), row=2, col=1)
    price_range = _dynamic_price_range(np.concatenate([data["Low"].to_numpy(), data["High"].to_numpy()]))
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, row=1, col=1)
    if price_range:
        fig.update_yaxes(range=price_range, autorange=False, rangemode="normal", row=1, col=1)
    return chart_layout(fig, 650 if show_volume else 540)





def export_csv(frame: pd.DataFrame, filename: str, label: str = "Export CSV") -> None:
    if frame is None or frame.empty:
        return
    st.download_button(
        label,
        data=frame.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# 07. QUANT LAYER / TECHNICAL INDICATORS ------------------------------------
def add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    data["SMA20"] = close.rolling(20, min_periods=20).mean()
    data["SMA50"] = close.rolling(50, min_periods=50).mean()
    data["SMA100"] = close.rolling(100, min_periods=100).mean()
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

    # Directional movement / ADX (14) and Money Flow Index (14).
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_for_adx = true_range.rolling(14, min_periods=14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    minus_di = 100 * minus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX"] = dx.rolling(14, min_periods=14).mean()

    typical = (high + low + close) / 3
    raw_money_flow = typical * volume
    positive_flow = raw_money_flow.where(typical.diff() > 0, 0.0).rolling(14, min_periods=14).sum()
    negative_flow = raw_money_flow.where(typical.diff() < 0, 0.0).rolling(14, min_periods=14).sum()
    money_ratio = positive_flow / negative_flow.replace(0, np.nan)
    data["MFI"] = 100 - (100 / (1 + money_ratio))
    data.loc[(negative_flow == 0) & (positive_flow > 0), "MFI"] = 100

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


RISK_METRIC_HELP = {
    "Annualized return": "Estimated yearly compounded return from the selected period's daily price returns. Historical performance, not a forecast.",
    "Annualized volatility": "Annualized standard deviation of daily returns using 252 trading sessions. Higher values mean larger price swings.",
    "Maximum drawdown": "Largest peak-to-trough decline in the selected period. It shows the deepest historical loss from a prior high.",
    "Sharpe ratio · 0% rf": "Annualized return per unit of total volatility, assuming a 0% risk-free rate. Higher values indicate better return relative to overall volatility.",
    "Sortino ratio · 0% rf": "Annualized return relative to downside volatility, assuming a 0% risk-free rate. It focuses on downside variation rather than all volatility.",
    "Historical VaR · 95%": "The 5th percentile of daily returns. About 5% of observations were worse than this threshold; it is not a maximum-loss limit.",
    "Historical CVaR · 95%": "Average daily return among observations at or below the 95% VaR threshold. It estimates the average of the worst 5% of days.",
    "Beta vs benchmark": "Measures sensitivity to the selected benchmark. Above 1 typically means larger moves than the benchmark; below 1 means smaller moves.",
    "Correlation vs benchmark": "Measures how closely daily returns move with the selected benchmark. Values range from -1 (opposite) to +1 (together).",
    "Mean daily return": "Average one-day return across the selected period. This is historical performance, not an expected future return.",
    "Median daily return": "Middle one-day return in the sample: half of the observed sessions were higher and half were lower.",
    "Daily volatility": "Standard deviation of daily returns. Higher values mean daily price moves varied more widely.",
    "Best day": "Largest positive one-day return in the selected period.",
    "Worst day": "Largest negative one-day return in the selected period.",
}


def _risk_metric_display(label: str, value: Any) -> tuple[str, str, str]:
    """Format a risk metric and assign its semantic colour."""
    number = safe_num(value)
    if not np.isfinite(number):
        return "—", "#a6b4c5", "No reliable data"
    if "Sharpe ratio" in label or "Sortino ratio" in label:
        return f"{number:+.2f}", "#48c99e" if number > 0 else "#ef858d", "Ratio"
    if label in {"Mean daily return", "Median daily return"}:
        return pct(number), "#48c99e" if number >= 0 else "#ef858d", "Daily return"
    if label == "Daily volatility":
        return pct(number), "#e9b963", "Daily dispersion"
    if label == "Best day":
        return pct(number), "#48c99e", "Best session"
    if label == "Worst day":
        return pct(number), "#ef858d", "Worst session"
    if label == "Beta vs benchmark":
        return f"{number:.2f}×", "#5bb9ed", "vs benchmark"
    if label == "Correlation vs benchmark":
        return f"{number:+.2f}", "#5bb9ed", "−1 to +1"
    if label == "Maximum drawdown" or "VaR" in label or "CVaR" in label:
        return pct(number), "#ef858d", "Historical downside"
    if "Volatility" in label:
        return pct(number), "#e9b963", "Annualized"
    if "return" in label.lower():
        return pct(number), "#48c99e" if number >= 0 else "#ef858d", "Annualized"
    return pct(number), "#5bb9ed", "Historical metric"


def render_risk_stat_cards(stats: dict[str, float]) -> None:
    """Render colourful risk cards with small hoverable information icons."""
    cards = []
    for label, value in stats.items():
        display, accent, unit = _risk_metric_display(label, value)
        help_text = RISK_METRIC_HELP.get(
            label, "Historical risk statistic calculated from the selected price series."
        )
        safe_label = html_escape(str(label), quote=True)
        safe_help = html_escape(help_text, quote=True)
        safe_display = html_escape(display, quote=True)
        safe_unit = html_escape(unit, quote=True)
        cards.append(
            f"<article class='sv-risk-metric-card' style='--sv-risk-accent:{accent};--sv-risk-glow:{accent}25'>"
            f"<div class='sv-risk-card-top'><div class='sv-risk-card-label'>{safe_label}</div>"
            f"<span class='sv-risk-info-wrap' tabindex='0' role='img' aria-label='Definition: {safe_help}'>"
            f"<span class='sv-risk-info-icon' aria-hidden='true'>i</span>"
            f"<span class='sv-risk-tooltip' role='tooltip'>{safe_help}</span></span></div>"
            f"<div class='sv-risk-card-value'>{safe_display}</div>"
            f"<div class='sv-risk-card-unit'>{safe_unit}</div></article>"
        )
    st.markdown(
        "<div class='sv-risk-metric-grid'>" + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compatibility delegate; ML feature engineering lives in ml_model.py."""
    return ml_model.build_features(frame)




def forecast_verdict(result: dict[str, Any], neutral_band: float) -> dict[str, Any]:
    """Compatibility delegate to the separate ML module."""
    return ml_model.forecast_verdict(result, neutral_band)


def remember_last_intraday_forecast(
    symbol: str, forecast_result: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Keep the most recent successful forecast in this Streamlit session.

    A missing/current-session candle update must not erase a previously
    calculated forecast. The renderer will label a cached snapshot as
    historical and never promote it to a live trade signal.
    """
    saved = st.session_state.setdefault("sv_last_valid_intraday_forecasts", {})
    if isinstance(forecast_result, dict) and all(
        np.isfinite(safe_num(forecast_result.get(key)))
        for key in ("spot", "estimate", "return")
    ) and forecast_result.get("forecast_origin_timestamp"):
        snapshot = dict(forecast_result)
        snapshot["_saved_as_last_valid"] = False
        saved[str(symbol).upper()] = snapshot
        return snapshot
    previous = saved.get(str(symbol).upper())
    return dict(previous) if isinstance(previous, dict) else None


def render_intraday_forecast_panel(
    frame: pd.DataFrame,
    forecast_result: dict[str, Any] | None,
    verdict: dict[str, Any] | None,
) -> None:
    """Show a live signal or the last successful forecast as a historical reference."""
    if forecast_result is None:
        st.info("No saved intraday forecast is available yet. A forecast will appear after enough 5-minute history has been collected.")
        return
    if not verdict:
        verdict = ml_model.forecast_verdict(forecast_result, 0.0015)

    def _ist_naive(value: Any) -> pd.Timestamp:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("Asia/Kolkata").tz_localize(None)
        return stamp

    fallback_stamp = (frame.index[-1] if frame is not None and not frame.empty
                      else forecast_result.get("forecast_origin_timestamp")
                      or forecast_result.get("latest_bar_timestamp"))
    latest_data_stamp = _ist_naive(
        forecast_result.get("latest_available_bar_timestamp") or fallback_stamp
    )
    forecast_stamp = _ist_naive(
        forecast_result.get("forecast_origin_timestamp")
        or forecast_result.get("latest_bar_timestamp")
        or fallback_stamp
    )
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    market_open = (
        now_ist.time() >= pd.Timestamp("09:15").time()
        and now_ist.time() < pd.Timestamp("15:30").time()
    )
    candle_age_minutes = max(
        0.0, (now_ist - latest_data_stamp).total_seconds() / 60.0
    )
    same_latest_bar = abs((latest_data_stamp - forecast_stamp).total_seconds()) <= 60
    live_signal_available = bool(
        forecast_result.get("intraday_window_available", False)
        and latest_data_stamp.date() == now_ist.date()
        and forecast_stamp.date() == now_ist.date()
        and same_latest_bar
        and market_open
        and candle_age_minutes <= 20
    )
    # When live conditions are not met, still show the most recent valid
    # same-session forecast, but explicitly mark it as a historical reference.
    display_only = not live_signal_available

    spot = safe_num(forecast_result.get("spot"))
    estimate = safe_num(forecast_result.get("estimate"))
    atr = safe_num(forecast_result.get("atr"))
    if (not np.isfinite(spot) or spot <= 0) and frame is not None and not frame.empty:
        spot = safe_num(frame["Close"].iloc[-1])
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(estimate) or estimate <= 0:
        st.info("Intraday forecast unavailable: the latest valid forecast price is missing.")
        return

    if np.isfinite(atr) and atr > 0:
        decision = ml_model.intraday_signal_decision(
            forecast_result, verdict, spot, atr,
            neutral_band=0.0015, atr_multiple=1.25,
        )
    else:
        projected = estimate / spot - 1.0
        if projected > 0.0015:
            fallback_action = "BULLISH WATCH"
        elif projected < -0.0015:
            fallback_action = "BEARISH WATCH"
        else:
            fallback_action = "NO TRADE"
        decision = {
            "action": fallback_action,
            "direction": 1 if projected > 0.0015 else -1 if projected < -0.0015 else 0,
            "is_tradeable": False,
            "projected_move": projected,
            "minimum_move": np.nan,
            "reason": "ATR is unavailable; the forecast is informational only.",
            "validation_passed": False,
            "validation_detail": "ATR unavailable; no execution levels can be calculated.",
        }

    original_action = str(decision.get("action", "UNAVAILABLE"))
    action = original_action
    if display_only:
        if original_action in {"BUY", "BULLISH WATCH"}:
            action = "BULLISH FORECAST"
        elif original_action in {"SELL", "BEARISH WATCH"}:
            action = "BEARISH FORECAST"
        elif original_action == "UNAVAILABLE":
            action = "FORECAST AVAILABLE"

    if action in {"BUY", "BULLISH FORECAST"}:
        tone, accent, glyph = ("buy", "#35c69a", "↗")
    elif action in {"SELL", "BEARISH FORECAST"}:
        tone, accent, glyph = ("sell", "#ef777d", "↘")
    elif action in {"BULLISH WATCH", "BEARISH WATCH"}:
        tone, accent, glyph = ("watch", "#e6b85f", "◉")
    else:
        tone, accent, glyph = ("wait", "#a3afbf", "—")

    projected_move = safe_num(decision.get("projected_move"))
    horizon_label = str(
        forecast_result.get("forecast_horizon_label") or "intraday horizon"
    )
    validation_detail = str(
        decision.get("validation_detail") or "Validation details unavailable."
    )
    validation_detail += f" · {forecast_result.get('holdout_sessions', 0)} holdout sessions"
    validation_detail += (
        " · NIFTY-aligned"
        if forecast_result.get("benchmark_features_used")
        else " · stock-only fallback"
    )

    if display_only:
        levels = [
            ("REFERENCE CLOSE", inr(spot), "entry"),
            ("MODEL ESTIMATE", inr(estimate), "target"),
            ("PROJECTED MOVE", f"{projected_move:+.2%}" if np.isfinite(projected_move) else "—", "target"),
        ]
        forecast_label = forecast_stamp.strftime("%d %b %Y · %H:%M IST")
        latest_label = latest_data_stamp.strftime("%d %b %Y · %H:%M IST")
        saved_note = " Last successful saved forecast." if forecast_result.get("_saved_as_last_valid") else ""
        note = (
            f"Last valid forecast point: {forecast_label}. "
            f"Available candles through {latest_label}. Historical reference only — not a live trade signal."
            f"{saved_note}"
        )
        eyebrow = "LAST AVAILABLE INTRADAY FORECAST"
    else:
        levels = [
            ("ENTRY", inr(spot), "entry"),
            ("TARGET 1 · 1R", "—", "target"),
            ("TARGET 2 · 2R", "—", "target"),
            ("STOP-LOSS", "—", "stop"),
        ]
        if decision.get("is_tradeable") and np.isfinite(atr) and atr > 0:
            direction = int(decision.get("direction", 0))
            risk_distance = 1.5 * atr
            levels = [
                ("ENTRY", inr(spot), "entry"),
                ("TARGET 1 · 1R", inr(spot + direction * risk_distance), "target"),
                ("TARGET 2 · 2R", inr(spot + direction * 2.0 * risk_distance), "target"),
                ("STOP-LOSS", inr(spot - direction * risk_distance), "stop"),
            ]
        note = (
            f"Latest {inr(spot)} · {horizon_label} · validated live signal."
            if decision.get("is_tradeable")
            else f"Latest {inr(spot)} · {horizon_label} · {decision.get('reason', 'No execution setup.')}"
        )
        eyebrow = "INTRADAY SIGNAL"

    cards = "".join(
        f"<div class='sv-trade-level {kind}'>"
        f"<div class='sv-trade-level-label'>{html_escape(label, quote=True)}</div>"
        f"<div class='sv-trade-level-value'>{html_escape(value, quote=True)}</div></div>"
        for label, value, kind in levels
    )
    move_text = f"{projected_move:+.2%}" if np.isfinite(projected_move) else "—"
    st.markdown(
        f"<div class='sv-intraday-panel-shell'>"
        f"<div class='sv-trade-signal {tone}' style='--sv-trade-accent:{accent}'>"
        f"<div><div class='sv-trade-eyebrow'>{eyebrow}</div>"
        f"<div class='sv-trade-action'>{glyph} {html_escape(action, quote=True)}</div>"
        f"<div class='sv-trade-reason'>{html_escape(str(decision.get('reason', '')), quote=True)}</div></div>"
        f"<div><div class='sv-trade-eyebrow'>MODEL ESTIMATED MOVE</div>"
        f"<div class='sv-trade-move'>{move_text}</div></div>"
        f"<div class='sv-trade-validation'>{html_escape(validation_detail, quote=True)}</div></div>"
        f"<div class='sv-trade-grid'>{cards}</div>"
        f"<div class='sv-trade-note'>{html_escape(note, quote=True)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

def evaluate_alert(
    alert: pd.Series,
    price: float,
    rsi_value: float | None,
    quantity: float | None = None,
    previous_price: float | None = None,
    previous_quantity: float | None = None,
) -> bool:
    """Evaluate price, traded-quantity or legacy RSI alerts against latest data."""
    if not bool(alert.get("active", 1)):
        return False
    alert_type = str(alert.get("alert_type", "price")).lower()
    operator = str(alert.get("operator", "above")).lower()
    threshold = float(alert.get("threshold", np.nan))

    if alert_type == "price":
        value, previous = price, previous_price
        tolerance = max(abs(threshold) * 1e-6, 0.005)
    elif alert_type == "quantity":
        value, previous = quantity, previous_quantity
        tolerance = 0.5
    else:  # Preserve previously created RSI alerts.
        value, previous = rsi_value, None
        tolerance = 0.01

    if value is None or not np.isfinite(value) or not np.isfinite(threshold):
        return False
    if operator == "hits":
        if previous is not None and np.isfinite(previous):
            return min(float(previous), float(value)) - tolerance <= threshold <= max(float(previous), float(value)) + tolerance
        return abs(float(value) - threshold) <= tolerance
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


# 08. RESEARCH / DISPLAY CALCULATIONS ---------------------------------------
def choose_best_forecast(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compatibility delegate to the separate ML module."""
    return ml_model.choose_best_forecast(
        frame, horizon, news_features, benchmark_frame=benchmark_frame
    )


def estimate_long_term_scenarios(info: dict[str, Any], spot: float, history: pd.DataFrame) -> tuple[dict[int, dict[str, float]], list[str]]:
    """Derive transparent bear/base/bull CAGR scenarios from available fundamentals and history."""
    def valid(name: str) -> float | None:
        try:
            value = float(info.get(name))
            return value if np.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    earnings = valid("earningsGrowth")
    revenue = valid("revenueGrowth")
    roe = valid("returnOnEquity")
    margin = valid("operatingMargins")
    debt = valid("debtToEquity")
    historical = None
    if history is not None and len(history) >= 252 and float(history.Close.iloc[0]) > 0:
        years = max((pd.Timestamp(history.index[-1]) - pd.Timestamp(history.index[0])).days / 365.25, 1.0)
        historical = (float(history.Close.iloc[-1]) / float(history.Close.iloc[0])) ** (1 / years) - 1
    inputs = []
    # Growth data dominate the base case; price CAGR and quality metrics temper it.
    if earnings is not None: inputs.append((float(np.clip(earnings, -.40, .60)), .40, "provider earnings growth"))
    if revenue is not None: inputs.append((float(np.clip(revenue, -.25, .40)), .25, "provider revenue growth"))
    if historical is not None: inputs.append((float(np.clip(historical, -.40, .50)), .25, "historical price CAGR"))
    quality = 0.0
    if roe is not None: quality += float(np.clip(roe, -.10, .35)) * .35
    if margin is not None: quality += float(np.clip(margin, -.10, .40)) * .25
    if debt is not None: quality -= min(max(debt, 0) / 100, 3) * .025
    if inputs:
        weight = sum(x[1] for x in inputs)
        base = sum(x[0] * x[1] for x in inputs) / weight + quality
    else:
        base = 0.08 + quality
    base = float(np.clip(base, -.25, .35))
    spread = .07 + (max(0, debt or 0) / 100) * .01
    spread = float(np.clip(spread, .07, .18))
    scenarios: dict[int, dict[str, float]] = {}
    for years, damp in [(1, 1.0), (3, .88), (5, .78)]:
        base_y = float(np.clip(base * damp, -.25, .35))
        scenarios[years] = {
            "Bear": float(np.clip(base_y - spread, -.45, .45)),
            "Base": base_y,
            "Bull": float(np.clip(base_y + spread, -.35, .55)),
        }
    notes = [f"Included {name}" for _, _, name in inputs]
    if roe is not None: notes.append("ROE used as a quality modifier")
    if margin is not None: notes.append("Operating margin used as a quality modifier")
    if debt is not None: notes.append("Debt/equity used as a risk modifier")
    if not inputs: notes.append("Growth inputs unavailable; conservative fallback used")
    return scenarios, notes


def dividend_yield_display(info: dict[str, Any], spot: float) -> str:
    """Prefer a dividend-per-share cross-check; suppress uncorroborated outliers."""
    price = safe_num(spot)
    if not np.isfinite(price) or price <= 0:
        price = safe_num(info.get("regularMarketPrice"))
    for key in ("trailingAnnualDividendRate", "dividendRate"):
        annual_dividend = safe_num(info.get(key))
        if np.isfinite(annual_dividend) and annual_dividend >= 0 and np.isfinite(price) and price > 0:
            computed_yield = annual_dividend / price
            return "Unusually high · verify" if computed_yield > 0.15 else pct(computed_yield, signed=False)
    raw = safe_num(info.get("dividendYield"))
    if not np.isfinite(raw) or raw < 0:
        return "—"
    # Yahoo normally supplies a decimal fraction (0.025 = 2.5%). Values > 1
    # are treated as percent points. An uncorroborated yield above 15% is
    # treated as suspicious rather than confidently shown as 27% or 2700%.
    normalized = raw / 100.0 if raw > 1 else raw
    if normalized > 0.15:
        return "Unverified"
    return pct(normalized, signed=False)


def range_bar_html(value: float, low: float, high: float, label: str) -> str:
    """Aligned horizontal range track with a price marker clamped to its bounds."""
    if not all(np.isfinite(x) for x in (value, low, high)) or high <= low:
        return ""
    position = float(np.clip((value - low) / (high - low), 0.0, 1.0) * 100.0)
    return (
        f"<div class='sv-range-label'>{label}</div>"
        "<div class='sv-range-track' style='width:100%;max-width:100%;box-sizing:border-box'>"
        f"<span class='sv-range-marker' style='left:{position:.2f}%'></span>"
        "</div>"
    )


def suggested_entry_range(frame: pd.DataFrame) -> dict[str, float]:
    """Estimate a non-user-entered research entry zone from spot, ATR and SMA20."""
    if frame is None or frame.empty:
        return {"spot": np.nan, "entry": np.nan, "low": np.nan, "high": np.nan}
    data = add_indicators(frame)
    spot = safe_num(data.Close.iloc[-1])
    atr = safe_num(data.ATR.iloc[-1])
    sma20 = safe_num(data.SMA20.iloc[-1])
    if not np.isfinite(spot) or spot <= 0:
        return {"spot": np.nan, "entry": np.nan, "low": np.nan, "high": np.nan}
    if not np.isfinite(atr) or atr <= 0:
        atr = spot * 0.02
    # Bias the preferred entry modestly below spot, but do not drift far from
    # market price when the recent moving average is well away from spot.
    reference = sma20 if np.isfinite(sma20) else spot
    centre = float(np.clip(min(spot - 0.20 * atr, reference), spot - 0.60 * atr, spot - 0.05 * atr))
    low = max(0.01, min(centre - 0.25 * atr, spot - 0.85 * atr))
    high = max(centre, min(spot, centre + 0.20 * atr))
    return {"spot": float(spot), "entry": float(centre), "low": float(low), "high": float(high), "atr": float(atr)}


RECOMMENDATION_MIN_MONTHS = 3
RECOMMENDATION_MAX_MONTHS = 12


def recommendation_action_from_return(signed_target_return: float) -> tuple[str, str]:
    """Delegate return-band classification to ml_model.py."""
    return ml_model.recommendation_action_from_return(signed_target_return)


def select_best_recommendation_forecast(
    frame: pd.DataFrame,
    symbol: str = "",
) -> dict[str, Any] | None:
    """Collect point-in-time news features, then delegate all model selection to ml_model.py."""
    news_features = None
    if symbol:
        try:
            news_features = build_news_feature_frame(
                frame.index,
                load_forecast_news_archive(symbol),
                load_forecast_news_polls(symbol),
            )
        except Exception:
            news_features = None
    benchmark_frame = pd.DataFrame()
    try:
        benchmark_frame = get_history("^NSEI", "10y")
    except Exception:
        benchmark_frame = pd.DataFrame()
    cache = st.session_state.setdefault("sv_recommendation_forecast_cache", {})
    return ml_model.select_best_recommendation_forecast(
        frame, symbol=symbol, news_features=news_features, cache=cache,
        benchmark_frame=benchmark_frame if not benchmark_frame.empty else None,
    )


def target_months_from_trading_bars(trading_bars: float) -> int:
    """Convert an estimated trading-bar crossing to a whole 3–12 month window."""
    if not np.isfinite(trading_bars):
        raise ValueError("Trading-bar estimate must be finite.")
    rounded = int(math.floor(float(trading_bars) / 21.0 + 0.5))
    return int(np.clip(rounded, RECOMMENDATION_MIN_MONTHS, RECOMMENDATION_MAX_MONTHS))


def recommendation_for_stock(frame: pd.DataFrame) -> dict[str, Any]:
    """Set action from signed ATR target-return bands; not an order signal."""
    if frame is None or len(frame) < 60:
        return {"action": "UNAVAILABLE", "reason": "Not enough price history to assess trend and momentum."}
    data = add_indicators(frame)
    last = data.iloc[-1]
    spot = float(last.Close)
    atr = float(last.ATR) if pd.notna(last.ATR) else spot * .03
    sma50 = float(last.SMA50) if pd.notna(last.SMA50) else np.nan
    sma200 = float(last.SMA200) if pd.notna(last.SMA200) else np.nan
    rsi = float(last.RSI) if pd.notna(last.RSI) else 50.0
    macd_positive = bool(last.MACD > last.MACDSignal) if pd.notna(last.MACD) and pd.notna(last.MACDSignal) else False
    above50 = np.isfinite(sma50) and spot > sma50
    above200 = np.isfinite(sma200) and spot > sma200
    if not above50 and not above200 and not macd_positive:
        action, reason, direction = "SELL", "Price is below key trend averages and momentum is weak.", -1
    elif not above50 or (not macd_positive and rsi < 45):
        action, reason, direction = "REDUCE", "Trend or momentum has weakened; review exposure and risk.", -1
    elif above50 and above200 and macd_positive and 42 <= rsi <= 68:
        action, reason, direction = "ADD", "Trend and momentum are aligned; the price structure is constructive.", 1
    else:
        action, reason, direction = "BUY", "The price structure is constructive, but signals are not fully aligned.", 1
    atr = max(atr, spot * .005)
    # For positive views, derive a pullback entry zone; for reduce/sell, the
    # suggested reference is the current price because the action is defensive.
    if direction > 0:
        entry = max(0.01, spot - 0.20 * atr)
        entry_low = max(0.01, spot - 0.60 * atr)
        entry_high = max(entry, spot - 0.05 * atr)
        target = entry + 2.0 * atr
        stop = max(0.01, entry - 1.5 * atr)
        favorable_return = target / entry - 1 if entry > 0 else np.nan
    else:
        entry = spot
        entry_low = max(0.01, spot - 0.10 * atr)
        entry_high = spot + 0.10 * atr
        target = max(0.01, entry - 2.0 * atr)
        stop = entry + 1.5 * atr
        favorable_return = entry / target - 1 if target > 0 else np.nan
    # Classify the recommendation from the signed target return measured from
    # the latest market price. Earlier logic used a direction-adjusted positive
    # return for defensive calls, which made SELL/REDUCE thresholds impossible
    # to apply consistently.
    signed_target_return = float(target / spot - 1.0) if spot > 0 else np.nan
    action, reason = recommendation_action_from_return(signed_target_return)
    return {
        "action": action, "reason": reason, "spot": spot, "entry": entry,
        "entry_low": entry_low, "entry_high": entry_high,
        "target": target, "stop": stop, "exit": target,
        "expected_return": signed_target_return,
        "potential_profit_per_share": abs(target - entry),
        "call_date": datetime.now().strftime("%d %b %Y"),
        "call_status": "Research view · not outcome-tracked",
        "rsi": rsi, "sma50": sma50, "sma200": sma200,
    }


def _historical_target_hit_analog(
    frame: pd.DataFrame,
    target_return: float,
    lookahead_bars: int = 252,
    neighbor_count: int = 60,
) -> dict[str, Any] | None:
    """Estimate target-touch timing from nearest historical market regimes.

    Each historical example is labelled only with prices occurring AFTER its
    feature date. Weekly-spaced anchors reduce (but do not eliminate) overlap
    between examples. The current feature vector is matched to similar past
    volatility, momentum and trend states; the returned estimate is the median
    first-touch time among those analogues that reached the same percentage move.
    """
    if frame is None or frame.empty or len(frame) < lookahead_bars + 100:
        return None
    if not np.isfinite(target_return) or target_return <= -0.95:
        return None

    data = build_features(frame.sort_index())
    feature_columns = [
        "ret_5", "ret_20", "volatility_20", "sma20_gap", "sma50_gap",
        "rsi_scaled", "macd_scaled", "atr_scaled",
    ]
    if any(column not in data.columns for column in feature_columns):
        return None

    current = data[feature_columns].iloc[-1].to_numpy(dtype=float)
    if not np.isfinite(current).all():
        return None

    close = pd.to_numeric(data["Close"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(data["High"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(data["Low"], errors="coerce").to_numpy(dtype=float)
    feature_matrix = data[feature_columns].to_numpy(dtype=float)
    end_position = len(data) - int(lookahead_bars) - 1
    # Use weekly anchors to avoid treating every adjacent trading day as an
    # independent historical example.
    positions = np.arange(60, end_position + 1, 5, dtype=int)
    usable_positions: list[int] = []
    usable_features: list[np.ndarray] = []
    hit_days: list[int] = []
    for position in positions:
        base_price = close[position]
        row_features = feature_matrix[position]
        if not np.isfinite(base_price) or base_price <= 0 or not np.isfinite(row_features).all():
            continue
        threshold = base_price * (1.0 + target_return)
        future_high = highs[position + 1:position + 1 + lookahead_bars]
        future_low = lows[position + 1:position + 1 + lookahead_bars]
        path = future_high >= threshold if target_return > 0 else future_low <= threshold
        crossed = np.flatnonzero(path & np.isfinite(path))
        first_touch = int(crossed[0] + 1) if crossed.size else 0
        usable_positions.append(int(position))
        usable_features.append(row_features)
        hit_days.append(first_touch)

    if len(usable_features) < 30:
        return None

    matrix = np.vstack(usable_features)
    centre = np.nanmedian(matrix, axis=0)
    scale = 1.4826 * np.nanmedian(np.abs(matrix - centre), axis=0)
    fallback_scale = np.nanstd(matrix, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback_scale)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    distances = np.sqrt(np.nanmean(((matrix - current) / scale) ** 2, axis=1))
    if not np.isfinite(distances).any():
        return None

    count = min(int(neighbor_count), len(distances))
    nearest = np.argsort(distances)[:count]
    neighbor_hits = np.asarray([hit_days[index] for index in nearest], dtype=int)
    reached = neighbor_hits[neighbor_hits > 0]
    hit_rate = float(len(reached) / max(len(neighbor_hits), 1))
    # Keep low-confidence estimates available for ordinary stocks, but require
    # a real cluster of observed target hits rather than extrapolating blindly.
    if len(reached) < 5 or hit_rate < 0.08:
        return None

    median_bars = float(np.median(reached))
    q25, q75 = np.quantile(reached, [0.25, 0.75])
    if not np.isfinite(median_bars) or median_bars <= 0:
        return None
    # A median first-touch before the requested 3-month minimum is not
    # relabelled as a 3-month estimate. The analogue is not suitable for this
    # medium-term recommendation window, so let the caller report unavailable.
    if median_bars < RECOMMENDATION_MIN_MONTHS * 21:
        return None
    months = target_months_from_trading_bars(median_bars)
    confidence = (
        "Moderate" if len(reached) >= 12 and hit_rate >= 0.25
        else "Low"
    )
    return {
        "months": months,
        "target_date": (pd.Timestamp.now().normalize() + pd.DateOffset(months=months)).date(),
        "status": (
            f"Historical target-hit analogue · {confidence.lower()} confidence · "
            f"{hit_rate:.0%} of {len(neighbor_hits)} similar historical periods reached this level"
        ),
        "confidence": confidence,
        "historical_hit_rate": hit_rate,
        "historical_hit_count": int(len(reached)),
        "historical_neighbor_count": int(len(neighbor_hits)),
        "estimated_trading_days": int(round(median_bars)),
        "historical_days_q25_q75": (int(round(q25)), int(round(q75))),
    }


def estimate_target_timeline_months(
    frame: pd.DataFrame,
    recommendation: dict[str, Any],
    symbol: str = "",
) -> dict[str, Any]:
    """Estimate a stock-specific 3–12 month model horizon.

    A validated ML forecast is preferred. If none passes, the strongest available
    chronological-holdout model estimate is returned explicitly as UNVALIDATED;
    only when no usable model can be fit is a historical target-hit analogue tried.
    """
    unavailable = {"months": None, "target_date": None, "status": "No validated 3–12 month timeframe available"}
    if frame is None or frame.empty:
        return unavailable.copy()

    selected_forecast = select_best_recommendation_forecast(frame, symbol)
    if selected_forecast:
        months = int(selected_forecast["horizon_months"])
        return {
            "months": months,
            "target_date": (pd.Timestamp.now().normalize() + pd.DateOffset(months=months)).date(),
            "status": selected_forecast["status"],
            "forecast_return": selected_forecast["forecast_return"],
            "forecast_price": selected_forecast["forecast_price"],
            "validation_passed": bool(selected_forecast.get("validation_passed", False)),
            "candidate_horizons_tested": int(selected_forecast.get("candidate_horizons_tested", 0)),
            "validated_horizons": int(selected_forecast.get("validated_horizons", 0)),
            "forecast_horizon_bars": selected_forecast["horizon_bars"],
            "forecast_model": selected_forecast["selected_model"],
            "forecast_news_used": selected_forecast["news_used"],
            "forecast_evaluation_scheme": selected_forecast.get("evaluation_scheme", ""),
            "forecast_validation": {
                "mae": selected_forecast["mae"],
                "baseline_mae": selected_forecast["baseline_mae"],
                "directional_accuracy": selected_forecast["directional_accuracy"],
                "test_count": selected_forecast.get("evaluation_test_count", 0),
                "evaluation_start": selected_forecast.get("evaluation_start", ""),
                "evaluation_end": selected_forecast.get("evaluation_end", ""),
                "evaluation_scheme": selected_forecast.get("evaluation_scheme", ""),
            },
        }

    spot = safe_num(recommendation.get("spot"))
    target = safe_num(recommendation.get("target"))
    if not (np.isfinite(spot) and spot > 0 and np.isfinite(target) and target > 0) or math.isclose(spot, target):
        return unavailable.copy()
    target_return = target / spot - 1.0
    try:
        analogue = _historical_target_hit_analog(frame, target_return)
    except Exception:
        analogue = None
    if analogue is None:
        return unavailable.copy()
    analogue["status"] = "Historical analogue · not a validated ML forecast · " + str(analogue.get("status", ""))
    return analogue


def apply_forecast_to_recommendation(
    recommendation: dict[str, Any],
    timeline: dict[str, Any],
) -> dict[str, Any]:
    """Use the selected ML forecast as target, preserving its validation status."""
    forecast_return = safe_num(timeline.get("forecast_return"))
    forecast_price = safe_num(timeline.get("forecast_price"))
    spot = safe_num(recommendation.get("spot"))
    if not (np.isfinite(forecast_return) and np.isfinite(forecast_price) and np.isfinite(spot) and spot > 0 and forecast_price > 0):
        return recommendation

    # Retain the technical ATR-based entry and stop framework, but set the
    # target and recommendation action from the validated model forecast.
    previous_stop = safe_num(recommendation.get("stop"))
    atr_estimate = abs(previous_stop - spot) / 1.5 if np.isfinite(previous_stop) else spot * 0.02
    atr_estimate = max(atr_estimate, spot * 0.005)
    bullish = forecast_return > 0
    if bullish:
        entry = max(0.01, spot - 0.20 * atr_estimate)
        entry_low = max(0.01, spot - 0.60 * atr_estimate)
        entry_high = max(entry, spot - 0.05 * atr_estimate)
        stop = max(0.01, entry - 1.5 * atr_estimate)
    else:
        entry = spot
        entry_low = max(0.01, spot - 0.10 * atr_estimate)
        entry_high = spot + 0.10 * atr_estimate
        stop = entry + 1.5 * atr_estimate

    action, reason = recommendation_action_from_return(forecast_return)
    recommendation.update({
        "action": action,
        "reason": reason,
        "entry": float(entry),
        "entry_low": float(entry_low),
        "entry_high": float(entry_high),
        "target": float(forecast_price),
        "exit": float(forecast_price),
        "stop": float(stop),
        "expected_return": float(forecast_return),
        "potential_profit_per_share": float(abs(forecast_price - entry)),
        "call_status": (
            "Validated ML forecast · not outcome-tracked"
            if bool(timeline.get("validation_passed", False))
            else "UNVALIDATED ML estimate · research-only; holdout tests did not pass"
        ),
        "model_validation_passed": bool(timeline.get("validation_passed", False)),
        "forecast_model": timeline.get("forecast_model"),
        "forecast_horizon_bars": timeline.get("forecast_horizon_bars"),
        "forecast_validation": timeline.get("forecast_validation"),
        "forecast_evaluation_scheme": timeline.get("forecast_evaluation_scheme", ""),
        "forecast_news_used": bool(timeline.get("forecast_news_used", False)),
    })
    return recommendation

FAIR_ENTRY_REQUIRED_ANNUAL_RETURN = 0.12


def calculate_fair_entry_details(recommendation: dict[str, Any]) -> dict[str, Any]:
    """Calculate a transparent entry ceiling from the selected 3–12 month target.

    The fair-entry ceiling is the target price discounted by a 12% annual
    minimum-return hurdle over the forecast's actual horizon. It is a research
    threshold, not a claim of intrinsic value or a guaranteed future price.
    """
    unavailable = {
        "fair_entry_price": np.nan,
        "fair_entry_horizon_months": None,
        "fair_entry_required_return": FAIR_ENTRY_REQUIRED_ANNUAL_RETURN,
        "fair_entry_status": "Unavailable · no reliable target within 12 months",
        "fair_entry_market_gap_pct": np.nan,
        "fair_entry_method": "12% annual return hurdle",
    }
    if not isinstance(recommendation, dict):
        return unavailable.copy()

    spot = safe_num(recommendation.get("spot"))
    target = safe_num(recommendation.get("target"))
    months_raw = recommendation.get("target_timeframe_months")
    try:
        months = int(months_raw)
    except (TypeError, ValueError, OverflowError):
        return unavailable.copy()

    if (
        not np.isfinite(spot) or spot <= 0
        or not np.isfinite(target) or target <= 0
        or not 1 <= months <= RECOMMENDATION_MAX_MONTHS
    ):
        return unavailable.copy()

    annual_hurdle = FAIR_ENTRY_REQUIRED_ANNUAL_RETURN
    horizon_hurdle = (1.0 + annual_hurdle) ** (months / 12.0) - 1.0
    fair_entry = target / (1.0 + horizon_hurdle)
    if not np.isfinite(fair_entry) or fair_entry <= 0:
        return unavailable.copy()

    market_gap_pct = spot / fair_entry - 1.0
    if market_gap_pct > 0.005:
        status = "Wait for fair-entry level"
    elif market_gap_pct < -0.005:
        status = "Below fair-entry level"
    else:
        status = "At fair-entry level"

    return {
        "fair_entry_price": float(fair_entry),
        "fair_entry_horizon_months": months,
        "fair_entry_required_return": annual_hurdle,
        "fair_entry_status": status,
        "fair_entry_market_gap_pct": float(market_gap_pct),
        "fair_entry_method": "12% annual return hurdle",
    }


def render_fair_entry_price_card(recommendation: dict[str, Any]) -> None:
    """Render a compact fair-entry card aligned with the two-card recommendation stack."""
    details = calculate_fair_entry_details(recommendation)
    fair_entry = safe_num(details.get("fair_entry_price"))
    spot = safe_num(recommendation.get("spot")) if isinstance(recommendation, dict) else np.nan
    fair_value_text = inr(fair_entry) if np.isfinite(fair_entry) else "Not available"
    status_class = "muted"
    status_text = "UNAVAILABLE"
    if np.isfinite(fair_entry) and fair_entry > 0 and np.isfinite(spot) and spot > 0:
        gap_pct = (spot / fair_entry - 1.0) * 100.0
        if gap_pct > 0.5:
            status_class = "wait"
            status_text = f"WAIT · {gap_pct:.1f}% ABOVE"
        elif gap_pct < -0.5:
            status_class = "good"
            status_text = f"BELOW ENTRY · {abs(gap_pct):.1f}%"
        else:
            status_class = "good"
            status_text = "AT FAIR ENTRY"

    st.markdown(
        "<div class='sv-fair-entry-shell'>"
        "<div class='sv-fair-entry-card'>"
        "<div class='sv-fair-entry-eyebrow'>VALUATION</div>"
        "<div class='sv-fair-entry-title'>FAIR ENTRY PRICE</div>"
        f"<div class='sv-fair-entry-value'>{html_escape(fair_value_text, quote=True)}</div>"
        f"<div class='sv-fair-entry-status {status_class}'>{html_escape(status_text, quote=True)}</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def show_recommendation_panel(frame: pd.DataFrame, title: str = "Our recommendation", symbol: str = "") -> dict[str, Any]:
    """Render a compact, fixed-width research recommendation panel."""
    rec = recommendation_for_stock(frame)
    timeline = estimate_target_timeline_months(frame, rec, symbol) if rec.get("action") != "UNAVAILABLE" else {
        "months": None, "target_date": None, "status": "No validated timeframe available"
    }
    rec = apply_forecast_to_recommendation(rec, timeline)
    rec["target_timeframe_months"] = timeline.get("months")
    rec["target_timeframe_date"] = timeline.get("target_date")
    rec["target_timeframe_status"] = timeline.get("status")
    rec.update(calculate_fair_entry_details(rec))

    if rec.get("action") == "UNAVAILABLE":
        st.info(rec.get("reason") or "A reliable research view is unavailable for this stock.")
        return rec

    action = rec["action"]
    palette = {
        "BUY": ("#102c3c", "#36b9ed", "↗"),
        "ADD": ("#102c3c", "#36b9ed", "✓"),
        "HOLD": ("#182633", "#9aafc3", "—"),
        "REDUCE": ("#3c301a", "#e6b85f", "−"),
        "SELL": ("#401f29", "#ef777d", "↘"),
    }
    bg, accent, glyph = palette[action]

    timeframe_months = timeline.get("months")
    timeframe_text = (
        f"{timeframe_months} month{'s' if timeframe_months != 1 else ''}"
        if timeframe_months else "Timeframe unavailable"
    )
    target_date = timeline.get("target_date")
    target_date_text = (
        f" · Target {target_date.strftime('%d %b %Y')}"
        if target_date is not None and hasattr(target_date, "strftime") else ""
    )

    safe_title = html_escape(str(title), quote=True)
    safe_action = html_escape(str(action), quote=True)
    st.markdown(
        f"<div class='sv-rec-panel-shell'>"
        f"<div class='sv-rec-panel-title'>{safe_title}</div>"
        f"<div class='sv-rec-main-card' style='--sv-rec-bg:{bg};--sv-rec-accent:{accent}'>"
        f"<div class='sv-rec-main-left'><div class='sv-rec-symbol'>{glyph}</div>"
        f"<div><div style='font-size:10px;color:#aeb9c8;font-weight:800;letter-spacing:.09em'>RESEARCH VIEW</div>"
        f"<div class='sv-rec-action'>{safe_action}</div>"
        f"<div class='sv-rec-meta'>{timeframe_text}{target_date_text}</div></div></div>"
        f"<div class='sv-rec-return-box'><div class='sv-rec-return-label'>Expected return</div>"
        f"<div class='sv-rec-return'>{pct(rec['expected_return'], True)}</div></div></div></div>",
        unsafe_allow_html=True,
    )
    return rec


def render_recommendation_price_details(rec: dict[str, Any]) -> None:
    """Render entry/target/stop details after the compact risk card."""
    if not rec or rec.get("action") == "UNAVAILABLE":
        return
    st.markdown(
        "<div class='sv-rec-details-shell'>"
        f"<div class='sv-rec-price-row'>"
        f"<div class='sv-rec-price-box'><div class='sv-rec-label'>Recommended price</div>"
        f"<div class='sv-rec-value'>{inr(rec['entry'])}</div></div>"
        f"<div class='sv-rec-price-box'><div class='sv-rec-label'>Target price</div>"
        f"<div class='sv-rec-value'>{inr(rec['target'])}</div></div></div>"
        f"<div class='sv-rec-foot'>Entry range {inr(rec['entry_low'])}–{inr(rec['entry_high'])}"
        f" · Stop {inr(rec['stop'])} · Latest {inr(rec['spot'])}</div>"
        "<hr class='sv-rec-divider'></div>",
        unsafe_allow_html=True,
    )

def ratio_history_from_statements(income: pd.DataFrame, balance: pd.DataFrame, info: dict[str, Any]) -> pd.DataFrame:
    """Build a limited historical ratio series only where provider statement rows exist."""
    candidates = {
        "Revenue": ["Total Revenue", "Operating Revenue"],
        "Operating profit": ["Operating Income", "EBIT"],
        "Net profit": ["Net Income", "Net Income Common Stockholders"],
        "Total debt": ["Total Debt"],
        "Equity": ["Stockholders Equity", "Total Equity Gross Minority Interest"],
        "Assets": ["Total Assets"],
    }
    rows: dict[str, pd.Series] = {}
    for name, names in candidates.items():
        source = income if name in {"Revenue", "Operating profit", "Net profit"} else balance
        found = statement_row(source, names)
        if found is not None:
            rows[name] = found
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    out = pd.DataFrame(index=raw.index)
    if {"Operating profit", "Revenue"}.issubset(raw.columns):
        out["Operating profit margin"] = raw["Operating profit"] / raw["Revenue"].replace(0, np.nan) * 100
    if {"Net profit", "Equity"}.issubset(raw.columns):
        out["ROE"] = raw["Net profit"] / raw["Equity"].replace(0, np.nan) * 100
    if {"Total debt", "Equity"}.issubset(raw.columns):
        out["Debt / equity"] = raw["Total debt"] / raw["Equity"].replace(0, np.nan)
    if {"Net profit", "Assets"}.issubset(raw.columns):
        out["ROA"] = raw["Net profit"] / raw["Assets"].replace(0, np.nan) * 100
    try:
        shares = float(info.get("sharesOutstanding"))
        bv = statement_row(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        if bv is not None and shares > 0:
            out["Book value / share"] = bv / shares
    except (TypeError, ValueError):
        pass
    out.index = pd.to_datetime(out.index, errors="coerce")
    return out.loc[~out.index.isna()].sort_index().tail(5)


def safe_num(value: Any) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _nse_mcap_number(value: Any) -> float:
    """Parse NSE numeric cells, including comma-grouped values."""
    if value is None:
        return np.nan
    text_value = str(value).strip().replace(",", "").replace("₹", "")
    if text_value.lower() in {"", "na", "n/a", "nan", "-", "null"}:
        return np.nan
    try:
        number = float(text_value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _nse_mcap_symbol(value: Any) -> str:
    """Normalize NSE ticker keys and STOCKVISION exchange suffixes."""
    return str(value or "").strip().upper().removesuffix(".NS").removesuffix(".BO")


def parse_nse_equity_security_master(payload: bytes) -> dict[str, Any]:
    """Parse NSE's official EQUITY_L.csv into symbol and ISIN crosswalks.

    This is deliberately separate from the daily MCAP report: BSE scrip codes
    are not NSE symbols, so a .BO ticker must be resolved through ISIN/company
    identity before it is used with NSE quote or daily-report endpoints.
    """
    if not payload:
        return {"by_symbol": {}, "by_isin": {}, "records": []}
    frame = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False, encoding=encoding)
            break
        except Exception:
            continue
    if frame is None or frame.empty:
        return {"by_symbol": {}, "by_isin": {}, "records": []}

    normalized = {re.sub(r"[^a-z0-9]", "", str(column).casefold()): column for column in frame.columns}
    symbol_col = next((normalized[key] for key in ("symbol", "tradingsymbol", "ticker") if key in normalized), None)
    name_col = next((normalized[key] for key in ("nameofcompany", "companyname", "securityname", "name") if key in normalized), None)
    isin_col = next((normalized[key] for key in ("isinnumber", "isin", "isincode", "isinno") if key in normalized), None)
    series_col = next((normalized[key] for key in ("series", "securityseries") if key in normalized), None)
    if not symbol_col:
        return {"by_symbol": {}, "by_isin": {}, "records": []}

    records = []
    for _, row in frame.iterrows():
        symbol = _nse_mcap_symbol(row.get(symbol_col, ""))
        if not symbol or symbol in {"NAN", "NONE"}:
            continue
        series = str(row.get(series_col, "") if series_col else "").strip().upper()
        if series and series not in {"EQ", "BE", "BZ", "SM", "ST", "SZ"}:
            continue
        record = {
            "symbol": symbol,
            "company_name": str(row.get(name_col, "") if name_col else "").strip(),
            "isin": str(row.get(isin_col, "") if isin_col else "").strip().upper(),
            "series": series,
            "source": "NSE official EQUITY_L.csv",
        }
        records.append(record)

    # Prefer regular EQ listings when an ISIN appears in more than one series.
    records.sort(key=lambda item: (0 if item.get("series") == "EQ" else 1, item.get("symbol", "")))
    by_symbol = {record["symbol"]: record for record in records}
    by_isin = {}
    for record in records:
        isin = record.get("isin")
        if isin and isin not in by_isin:
            by_isin[isin] = record
    return {"by_symbol": by_symbol, "by_isin": by_isin, "records": records}


@st.cache_data(ttl=86400, max_entries=1, show_spinner=False)
def get_nse_equity_security_master() -> tuple[dict[str, Any], str]:
    """Download NSE's active equity master, trying the official archive hosts."""
    urls = (
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://www.nseindia.com/content/equities/EQUITY_L.csv",
        "https://nsearchives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv",
    )
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"),
        "Accept": "text/csv,application/csv,text/plain,*/*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.nseindia.com/static/market-data/securities-available-for-trading",
    }
    errors = []
    if curl_requests is None:
        return {"by_symbol": {}, "by_isin": {}, "records": []}, "NSE security master unavailable — curl_cffi is not installed"
    session = None
    try:
        session = curl_requests.Session(impersonate="chrome124")
        try:
            session.get("https://www.nseindia.com/", headers=headers, timeout=12)
        except Exception as exc:
            errors.append(f"NSE cookie warm-up {type(exc).__name__}")
        for url in urls:
            try:
                response = session.get(url, headers=headers, timeout=20)
                if getattr(response, "status_code", 0) != 200:
                    errors.append(f"{url.split('/')[2]} HTTP {response.status_code}")
                    continue
                payload = bytes(response.content or b"")
                if len(payload) < 200:
                    errors.append("security master response too small")
                    continue
                parsed = parse_nse_equity_security_master(payload)
                if parsed.get("by_symbol"):
                    return parsed, f"NSE official equity security master · {len(parsed['records']):,} securities"
                errors.append("downloaded CSV did not contain expected SYMBOL/ISIN columns")
            except Exception as exc:
                errors.append(f"{url.split('/')[2]} {type(exc).__name__}")
    finally:
        try:
            if session is not None:
                session.close()
        except Exception:
            pass
    return {"by_symbol": {}, "by_isin": {}, "records": []}, "NSE security master unavailable — " + "; ".join(errors[-3:])


@st.cache_data(ttl=86400, max_entries=1000, show_spinner=False)
def get_yahoo_listing_isin(symbol: str) -> str:
    """Read a Yahoo listing's ISIN metadata where yfinance exposes it."""
    try:
        ticker = yf.Ticker(str(symbol or "").strip().upper())
        value = getattr(ticker, "isin", "")
        if callable(value):
            value = value()
        return str(value or "").strip().upper()
    except Exception:
        return ""


def _nse_equity_name_matches(first: Any, second: Any) -> bool:
    """Require a strong registered-name match before cross-linking exchanges."""
    ignored = {"limited", "ltd", "company", "co", "corporation", "corp", "india", "private", "pvt", "the", "and"}
    def tokens(value: Any) -> set[str]:
        text = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold())
        return {token for token in text.split() if token and token not in ignored}
    left, right = tokens(first), tokens(second)
    if not left or not right:
        return False
    if left == right:
        return True
    shared = left & right
    # Do not map ambiguous one-word short names (e.g. "Reliance") to the
    # first similarly named issuer in the exchange master.
    return len(shared) >= 2 and (len(shared) / len(left | right)) >= 0.72


@st.cache_data(ttl=86400, max_entries=1000, show_spinner=False)
def search_yahoo_nse_symbol(company_name: str) -> str:
    """Find a matching NSE Yahoo ticker by issuer name when exchange masters fail."""
    query = " ".join(str(company_name or "").split())
    if len(query) < 3:
        return ""
    try:
        search = yf.Search(query, max_results=15, news_count=0)
        quotes = getattr(search, "quotes", None) or []
    except Exception:
        return ""
    candidates = []
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        ticker = str(quote.get("symbol") or "").strip().upper()
        if not ticker.endswith(".NS"):
            continue
        quote_name = quote.get("longname") or quote.get("shortname") or quote.get("displayName") or quote.get("longName") or ""
        if _nse_equity_name_matches(query, quote_name):
            candidates.append((ticker, quote_name))
    return candidates[0][0] if len(candidates) == 1 else (candidates[0][0] if candidates else "")


def resolve_nse_security_for_stock(symbol: str, info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve a selected NSE/BSE listing to its true NSE symbol via ISIN/name.

    A BSE Yahoo ticker such as 500325.BO is a BSE scrip code, not an NSE ticker.
    Removing .BO and querying symbol=500325 is invalid. This resolver uses the
    official NSE equity master and never treats a numeric BSE code as an NSE
    symbol unless a cross-reference proves the match.
    """
    raw = str(symbol or "").strip().upper()
    base = _nse_mcap_symbol(raw)
    if not base:
        return {"symbol": "", "isin": "", "record": {}, "source": "No symbol", "matched": False}
    details = info if isinstance(info, dict) else {}
    known_nse_symbol = str(details.get("_nse_symbol") or "").strip().upper()
    if known_nse_symbol:
        return {
            "symbol": known_nse_symbol,
            "isin": str(details.get("_nse_isin") or "").strip().upper(),
            "record": {},
            "source": str(details.get("_nse_symbol_source") or "Previously resolved NSE cross-reference"),
            "matched": True,
        }
    # A selected .NS ticker is already the NSE trading symbol; do not download
    # the master just to re-resolve it.
    if raw.endswith(".NS"):
        return {"symbol": base, "isin": str(details.get("isin") or ""), "record": {},
                "source": "Selected NSE ticker", "matched": True}

    master, _status = get_nse_equity_security_master()
    by_symbol = master.get("by_symbol", {}) if isinstance(master, dict) else {}
    by_isin = master.get("by_isin", {}) if isinstance(master, dict) else {}

    candidate_isins = [
        details.get(key) for key in ("isin", "ISIN", "isinNumber", "isinCode", "ISINCode", "isin_number")
        if str(details.get(key) or "").strip()
    ]
    if raw.endswith(".BO"):
        candidate_isins.append(get_yahoo_listing_isin(raw))
    for candidate in candidate_isins:
        isin = str(candidate or "").strip().upper()
        record = by_isin.get(isin) if isin else None
        if record:
            return {"symbol": record["symbol"], "isin": isin, "record": record,
                    "source": "NSE equity master matched by ISIN", "matched": True}

    names = [details.get(key) for key in ("longName", "shortName", "companyName", "name", "security_name") if details.get(key)]
    records = master.get("records", []) if isinstance(master, dict) else []
    for company_name in names:
        matches = [record for record in records if _nse_equity_name_matches(company_name, record.get("company_name"))]
        if matches:
            matches.sort(key=lambda item: (0 if item.get("series") == "EQ" else 1, item.get("symbol", "")))
            record = matches[0]
            return {"symbol": record["symbol"], "isin": record.get("isin", ""), "record": record,
                    "source": "NSE equity master matched by company name", "matched": True}

    # Text NSE symbols may be looked up directly as a final, safe shortcut.
    # Numeric .BO scrip codes are never sent to NSE as if they were symbols.
    if raw.endswith(".BO") and not base.isdigit() and base in by_symbol:
        record = by_symbol[base]
        return {"symbol": base, "isin": record.get("isin", ""), "record": record,
                "source": "NSE equity master matched by symbol", "matched": True}
    if raw.endswith(".BO"):
        # Last-resort secondary resolution: Yahoo's symbol search can locate the
        # NSE ticker by the registered company name even when the exchange CSV or
        # the BSE ticker's ISIN field is unavailable. Candidate names must match.
        for company_name in names:
            searched_symbol = search_yahoo_nse_symbol(str(company_name))
            if searched_symbol:
                return {"symbol": searched_symbol.removesuffix(".NS"), "isin": "", "record": {},
                        "source": "Yahoo symbol search matched company name", "matched": True}
        return {"symbol": "", "isin": "", "record": {},
                "source": "BSE listing could not be cross-referenced by ISIN, company name or Yahoo symbol search", "matched": False}
    return {"symbol": base, "isin": "", "record": {}, "source": "Unverified listing", "matched": False}


def parse_nse_market_cap_csv(payload: bytes) -> dict[str, dict[str, Any]]:
    """Parse the official NSE MCAP CSV from a daily Bhavcopy (PR) ZIP.

    The published report columns include Trade Date, Symbol, Series, Category,
    Issue Size, Close Price/Paid up value(Rs.) and Market Cap(Rs.). Parsing is
    tolerant of delimiter, encoding and header punctuation variations.
    """
    if not payload:
        return {}
    decoded = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            decoded = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        return {}

    required_symbol_names = {"symbol", "security", "tradingsymbol"}
    market_cap_names = {"marketcaprs", "marketcap", "marketcapitalisationrs", "marketcapitalizationrs"}
    issue_size_names = {"issuesize", "sharesinissue", "numberofshares"}
    chosen = None
    for skip_rows in range(0, min(8, len(decoded.splitlines()))):
        for delimiter in (",", "|", ";", "\t"):
            try:
                frame = pd.read_csv(
                    io.StringIO(decoded), sep=delimiter, skiprows=skip_rows,
                    dtype=str, engine="python", keep_default_na=False,
                    skipinitialspace=True, on_bad_lines="skip",
                )
            except Exception:
                continue
            normalized = {
                re.sub(r"[^a-z0-9]", "", str(column).lower()).strip(): column
                for column in frame.columns
            }
            symbol_col = next((normalized[name] for name in required_symbol_names if name in normalized), None)
            cap_col = next((normalized[name] for name in market_cap_names if name in normalized), None)
            issue_col = next((normalized[name] for name in issue_size_names if name in normalized), None)
            if symbol_col and cap_col:
                chosen = (frame, normalized, symbol_col, cap_col, issue_col)
                break
        if chosen:
            break
    if chosen is None:
        return {}

    frame, normalized, symbol_col, cap_col, issue_col = chosen
    series_col = normalized.get("series")
    category_col = normalized.get("category")
    security_name_col = normalized.get("securityname") or normalized.get("companyname")
    trade_date_col = normalized.get("tradedate") or normalized.get("date")
    close_col = next((
        normalized[name] for name in (
            "closepricepaidupvaluers", "closeprice", "paidupvaluers", "close"
        ) if name in normalized
    ), None)
    result: dict[str, dict[str, Any]] = {}
    quality: dict[str, tuple[int, int]] = {}

    for _, row in frame.iterrows():
        symbol = _nse_mcap_symbol(row.get(symbol_col, ""))
        if not symbol or symbol in {"NAN", "NONE"}:
            continue
        market_cap = _nse_mcap_number(row.get(cap_col))
        if not np.isfinite(market_cap) or market_cap <= 0:
            continue
        issue_size = _nse_mcap_number(row.get(issue_col)) if issue_col else np.nan
        close_price = _nse_mcap_number(row.get(close_col)) if close_col else np.nan
        series = str(row.get(series_col, "") if series_col else "").strip().upper()
        category = str(row.get(category_col, "") if category_col else "").strip()
        security_name = str(row.get(security_name_col, "") if security_name_col else "").strip()
        category_score = 2 if category.lower() == "listed" else (1 if category.lower() == "permitted" else 0)
        series_score = 2 if series == "EQ" else (1 if series in {"BE", "BZ"} else 0)
        score = (category_score, series_score)
        record = {
            "symbol": symbol,
            "security_name": security_name,
            "series": series,
            "category": category,
            "trade_date": str(row.get(trade_date_col, "") if trade_date_col else "").strip(),
            "issue_size": issue_size,
            "close_price": close_price,
            "market_cap": market_cap,
            "source": "NSE official daily MCAP report",
        }
        if symbol not in result or score > quality[symbol]:
            result[symbol] = record
            quality[symbol] = score
    return result


def parse_nse_pe_csv(payload: bytes, report_date: str = "") -> dict[str, dict[str, Any]]:
    """Parse NSE's official PE_ddmmyy.csv daily security P/E report.

    NSE publishes Symbol, Symbol P/E and Adjusted P/E. The report is a more
    reliable primary P/E source than supplementary vendor EPS metadata.
    """
    if not payload:
        return {}
    decoded = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            decoded = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        return {}

    chosen = None
    for skip_rows in range(0, min(8, len(decoded.splitlines()))):
        for delimiter in (",", "|", ";", "\t"):
            try:
                frame = pd.read_csv(
                    io.StringIO(decoded), sep=delimiter, skiprows=skip_rows,
                    dtype=str, engine="python", keep_default_na=False,
                    skipinitialspace=True, on_bad_lines="skip",
                )
            except Exception:
                continue
            normalized = {
                re.sub(r"[^a-z0-9]", "", str(column).lower()).strip(): column
                for column in frame.columns
            }
            symbol_col = next((normalized[name] for name in ("symbol", "tradingsymbol", "security") if name in normalized), None)
            pe_col = next((normalized[name] for name in ("symbolpe", "symbolperatio", "pe", "peratio") if name in normalized), None)
            adjusted_col = next((normalized[name] for name in ("adjustedpe", "adjustedperatio") if name in normalized), None)
            if symbol_col and (pe_col or adjusted_col):
                chosen = (frame, symbol_col, pe_col, adjusted_col)
                break
        if chosen:
            break
    if chosen is None:
        return {}

    frame, symbol_col, pe_col, adjusted_col = chosen
    records: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        symbol = _nse_mcap_symbol(row.get(symbol_col, ""))
        if not symbol or symbol in {"NAN", "NONE"} or symbol.startswith("TOTAL"):
            continue
        symbol_pe = _nse_mcap_number(row.get(pe_col)) if pe_col else np.nan
        adjusted_pe = _nse_mcap_number(row.get(adjusted_col)) if adjusted_col else np.nan
        if not (np.isfinite(symbol_pe) or np.isfinite(adjusted_pe)):
            continue
        records[symbol] = {
            "symbol": symbol,
            "symbol_pe": symbol_pe,
            "adjusted_pe": adjusted_pe,
            "report_date": str(report_date or "").strip(),
            "source": "NSE official daily P/E report",
        }
    return records


def _nse_daily_report_entries(payload: Any) -> list[dict[str, Any]]:
    """Flatten NSE's CurrentDay/PreviousDay daily-report response safely."""
    if not isinstance(payload, dict):
        return []
    entries: list[dict[str, Any]] = []
    for bucket_name in ("CurrentDay", "PreviousDay", "currentDay", "previousDay"):
        bucket = payload.get(bucket_name)
        if isinstance(bucket, list):
            entries.extend(item for item in bucket if isinstance(item, dict))
        elif isinstance(bucket, dict):
            nested = bucket.get("data") or bucket.get("reports") or bucket.get("items")
            if isinstance(nested, list):
                entries.extend(item for item in nested if isinstance(item, dict))
    # Some response revisions have placed rows under a top-level `data` array.
    if not entries and isinstance(payload.get("data"), list):
        entries.extend(item for item in payload["data"] if isinstance(item, dict))
    return entries


def _nse_report_entry_text(entry: dict[str, Any]) -> str:
    fields = (
        "fileKey", "fileName", "fileActlName", "reportName", "displayName",
        "name", "description", "filePath", "fileUrl", "downloadUrl",
    )
    return " ".join(str(entry.get(field, "")) for field in fields).strip().lower()


def _nse_report_entry_url(entry: dict[str, Any]) -> str:
    """Resolve a report link from the daily-reports API's file fields."""
    for field in ("downloadUrl", "fileUrl", "url", "fileURL"):
        value = str(entry.get(field) or "").strip()
        if value.startswith("https://") or value.startswith("http://"):
            return value
    file_path = str(entry.get("filePath") or entry.get("filepath") or "").strip()
    file_name = str(
        entry.get("fileActlName") or entry.get("fileName")
        or entry.get("filename") or ""
    ).strip()
    if file_path and file_name:
        parsed_path = urlparse(file_path)
        # Some NSE daily-report revisions return a directory path; others
        # return the complete file URL alongside fileActlName. Avoid appending
        # the filename twice when filePath already points to the file.
        if parsed_path.path.lower().endswith((".csv", ".zip", ".gz", ".dat", ".pdf")):
            return file_path
        if parsed_path.scheme and parsed_path.netloc:
            base_path = "/".join(part for part in parsed_path.path.split("/") if part)
            return f"{parsed_path.scheme}://{parsed_path.netloc}/{base_path}/{file_name.lstrip('/')}"
        if Path(file_path).suffix.lower() in {".csv", ".zip", ".gz", ".dat", ".pdf"}:
            return file_path
        return file_path.rstrip("/") + "/" + file_name.lstrip("/")
    if file_path.startswith("https://") or file_path.startswith("http://"):
        return file_path
    return ""


def _nse_report_entry_date(entry: dict[str, Any]) -> str:
    for field in ("tradingDate", "tradeDate", "reportDate", "date", "fileDate"):
        raw = str(entry.get(field) or "").strip()
        if raw:
            parsed = pd.to_datetime(raw, errors="coerce", dayfirst=True)
            if not pd.isna(parsed):
                return parsed.strftime("%Y-%m-%d")
            return raw
    file_name = str(entry.get("fileActlName") or entry.get("fileName") or "")
    match = re.search(r"(?:PR|PE[_-]?)(\d{2})(\d{2})(\d{2})", file_name, re.IGNORECASE)
    if match:
        day, month, year = map(int, match.groups())
        return f"{2000 + year:04d}-{month:02d}-{day:02d}"
    return ""


def _nse_daily_report_candidates(
    entries: list[dict[str, Any]],
) -> tuple[list[tuple[str, str, dict[str, Any]]], list[tuple[str, str, dict[str, Any]]]]:
    """Separate direct MCAP CSV entries from the official PR ZIP entries."""
    direct_mcap: list[tuple[str, str, dict[str, Any]]] = []
    pr_archives: list[tuple[str, str, dict[str, Any]]] = []
    for entry in entries:
        text_value = _nse_report_entry_text(entry)
        url = _nse_report_entry_url(entry)
        if not url:
            continue
        host = (urlparse(url).hostname or "").lower()
        if not (
            host == "nseindia.com" or host.endswith(".nseindia.com")
            or host == "nseindia.in" or host.endswith(".nseindia.in")
        ):
            continue
        filename = str(entry.get("fileActlName") or entry.get("fileName") or "").strip().lower()
        entry_date = _nse_report_entry_date(entry)
        if "mcap" in filename and filename.endswith(".csv"):
            direct_mcap.append((entry_date, url, entry))
        elif (
            re.search(r"(?:^|/)pr\d{6}\.zip(?:$|\?)", url, re.IGNORECASE)
            or (filename.startswith("pr") and filename.endswith(".zip"))
            or ("bhavcopy" in text_value and ".zip" in (filename or url.lower()))
        ):
            pr_archives.append((entry_date, url, entry))
    return direct_mcap, pr_archives


def _nse_daily_pe_candidates(
    entries: list[dict[str, Any]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Find official daily PE_ddmmyy.csv entries from NSE's daily-report feed."""
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for entry in entries:
        url = _nse_report_entry_url(entry)
        if not url:
            continue
        host = (urlparse(url).hostname or "").lower()
        if not (host == "nseindia.com" or host.endswith(".nseindia.com") or host == "nseindia.in" or host.endswith(".nseindia.in")):
            continue
        filename = str(entry.get("fileActlName") or entry.get("fileName") or entry.get("filename") or "").strip()
        if re.match(r"^PE[_-]?\d{6}\.csv$", Path(urlparse(url).path).name or filename, re.IGNORECASE) or re.match(r"^PE[_-]?\d{6}\.csv$", filename, re.IGNORECASE):
            candidates.append((_nse_report_entry_date(entry), url, entry))
    return candidates


def _nse_download_pr_archive_from_daily_api(opener: Any, headers: dict[str, str]) -> tuple[bytes, str, str]:
    """Use NSE's own daily-reports API to discover the current/previous PR ZIP.

    Returns (zip_bytes, report_date, diagnostic). The endpoint supplies the live
    file path and actual filename, avoiding hard-coded archive URL assumptions.
    """
    errors: list[str] = []
    api_urls = (
        "https://www.nseindia.com/api/daily-reports?key=CM",
        "https://www.nseindia.in/api/daily-reports?key=CM",
    )
    entries: list[dict[str, Any]] = []
    for api_url in api_urls:
        try:
            request = Request(
                api_url,
                headers={**headers, "Accept": "application/json,text/plain,*/*"},
            )
            with opener.open(request, timeout=12) as response:
                body = response.read(2_000_000)
            parsed = json.loads(body.decode("utf-8-sig", errors="replace"))
            entries = _nse_daily_report_entries(parsed)
            if entries:
                break
            errors.append(f"{urlparse(api_url).netloc}: response contained no report entries")
        except Exception as exc:
            errors.append(f"{urlparse(api_url).netloc}: {type(exc).__name__}")

    if not entries:
        return b"", "", "NSE daily-reports API unavailable (" + "; ".join(errors[-2:]) + ")"

    # Prefer a directly exposed MCAP CSV if NSE ever lists it separately.
    # Otherwise download the official Bhavcopy (PR) ZIP, which contains MCAP.
    direct_mcap, pr_archives = _nse_daily_report_candidates(entries)

    # `_nse_daily_report_entries` preserves NSE's CurrentDay-then-PreviousDay
    # order, so keep that order and use the first available report.
    for report_date, url, entry in direct_mcap:
        try:
            with opener.open(Request(url, headers=headers), timeout=18) as response:
                content = response.read(12_000_001)
            if len(content) <= 12_000_000:
                parsed_records = parse_nse_market_cap_csv(content)
                if parsed_records:
                    return content, report_date, "direct MCAP CSV"
        except Exception as exc:
            errors.append(f"MCAP CSV: {type(exc).__name__}")

    for report_date, url, entry in pr_archives:
        try:
            with opener.open(Request(url, headers=headers), timeout=20) as response:
                archive_bytes = response.read(25_000_001)
            if len(archive_bytes) > 25_000_000 or not zipfile.is_zipfile(io.BytesIO(archive_bytes)):
                errors.append("PR archive URL did not return a valid ZIP")
                continue
            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                members = [
                    name for name in archive.namelist()
                    if re.search(r"(?:^|/)mcap\d{8}\.csv$", name, flags=re.IGNORECASE)
                ]
                if not members:
                    members = [
                        name for name in archive.namelist()
                        if "mcap" in Path(name).name.lower() and Path(name).suffix.lower() == ".csv"
                    ]
                if not members:
                    errors.append("PR ZIP downloaded but contains no MCAP CSV member")
                    continue
                member = members[0]
                csv_bytes = archive.read(member)
                records = parse_nse_market_cap_csv(csv_bytes)
                if records:
                    return csv_bytes, report_date, f"PR archive {Path(urlparse(url).path).name}"
                errors.append("MCAP CSV was found but its header/rows could not be parsed")
        except Exception as exc:
            errors.append(f"PR ZIP: {type(exc).__name__}")

    return b"", "", "NSE daily-reports API returned no usable MCAP file (" + "; ".join(errors[-3:]) + ")"


@st.cache_data(ttl=21600, max_entries=2, show_spinner=False)
def get_nse_market_cap_master() -> tuple[dict[str, dict[str, Any]], str, str]:
    """Fetch NSE's latest MCAP CSV using the daily-reports API first.

    NSE's API supplies the real current/previous PR ZIP URLs. Guessed archive
    URLs are retained only as a fallback for API outages or response changes.
    """
    india_tz = timezone(timedelta(hours=5, minutes=30))
    today = datetime.now(india_tz).date()
    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
    )
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json,application/zip,application/octet-stream,*/*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.nseindia.com/all-reports",
        "Cache-Control": "no-cache",
    }
    opener = build_opener(HTTPCookieProcessor(CookieJar()))

    # The official daily-reports listing is the source of truth for current
    # report paths and filenames; it also exposes the previous trading day.
    try:
        csv_payload, report_date, api_status = _nse_download_pr_archive_from_daily_api(opener, headers)
        if csv_payload:
            records = parse_nse_market_cap_csv(csv_payload)
            if records:
                report_label = report_date or "latest available trading day"
                return records, report_date, f"NSE official MCAP · {report_label} · {len(records):,} securities"
    except Exception as exc:
        api_status = f"NSE daily-reports API error: {type(exc).__name__}"

    # Fallback: warm the session and try both documented PR archive paths.
    landing_headers = {
        **headers,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    for landing_url in ("https://www.nseindia.com/all-reports", "https://www.nseindia.in/all-reports"):
        try:
            with opener.open(Request(landing_url, headers=landing_headers), timeout=10) as response:
                response.read(128_000)
            break
        except Exception:
            continue

    fallback_errors: list[str] = []
    for offset in range(0, 15):
        trade_date = today - timedelta(days=offset)
        if trade_date.weekday() >= 5:
            continue
        zip_name = f"PR{trade_date:%d%m%y}.zip"
        historical_month = trade_date.strftime("%b").upper()
        historical_url = (
            "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
            f"{trade_date:%Y}/{historical_month}/{zip_name}"
        )
        # Keep the original public archive location as a second path.
        archive_urls = (
            f"https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/{zip_name}",
            historical_url,
            f"https://archives.nseindia.com/archives/equities/bhavcopy/pr/{zip_name}",
            f"https://archives.nseindia.com/content/historical/EQUITIES/{trade_date:%Y}/{historical_month}/{zip_name}",
        )
        for url in archive_urls:
            try:
                with opener.open(Request(url, headers=headers), timeout=16) as response:
                    archive_bytes = response.read(25_000_001)
                if len(archive_bytes) > 25_000_000 or not zipfile.is_zipfile(io.BytesIO(archive_bytes)):
                    fallback_errors.append("download was not a valid ZIP")
                    continue
                with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                    members = [
                        name for name in archive.namelist()
                        if re.search(r"(?:^|/)mcap\d{8}\.csv$", name, flags=re.IGNORECASE)
                    ]
                    if not members:
                        members = [
                            name for name in archive.namelist()
                            if "mcap" in Path(name).name.lower() and Path(name).suffix.lower() == ".csv"
                        ]
                    if not members:
                        fallback_errors.append("PR ZIP had no MCAP CSV")
                        continue
                    csv_payload = archive.read(members[0])
                    records = parse_nse_market_cap_csv(csv_payload)
                    if records:
                        return records, trade_date.isoformat(), f"NSE official MCAP · {trade_date:%d %b %Y} · {len(records):,} securities"
                    fallback_errors.append("MCAP CSV could not be parsed")
            except Exception as exc:
                fallback_errors.append(type(exc).__name__)
                continue

    details = "; ".join(fallback_errors[-3:])
    status = f"NSE feed unavailable — {api_status}"
    if details:
        status += f"; archive fallback: {details}"
    return {}, "", status


@st.cache_data(ttl=21600, max_entries=2, show_spinner=False)
def get_nse_company_pe_master() -> tuple[dict[str, dict[str, Any]], str, str]:
    """Download and parse the current/previous NSE daily Symbol P/E report."""
    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
    )
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json,text/csv,text/plain,*/*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.nseindia.com/all-reports",
        "Cache-Control": "no-cache",
    }
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    errors: list[str] = []
    for landing in ("https://www.nseindia.com/all-reports", "https://www.nseindia.in/all-reports"):
        try:
            with opener.open(Request(landing, headers={**headers, "Accept": "text/html,*/*;q=0.8"}), timeout=10) as response:
                response.read(128_000)
            break
        except Exception as exc:
            errors.append(f"landing {type(exc).__name__}")

    entries: list[dict[str, Any]] = []
    for api_url in (
        "https://www.nseindia.com/api/daily-reports?key=CM",
        "https://www.nseindia.in/api/daily-reports?key=CM",
    ):
        try:
            with opener.open(Request(api_url, headers=headers), timeout=12) as response:
                body = response.read(2_000_000)
            entries = _nse_daily_report_entries(json.loads(body.decode("utf-8-sig", errors="replace")))
            if entries:
                break
            errors.append("daily reports response had no entries")
        except Exception as exc:
            errors.append(f"daily reports {type(exc).__name__}")

    candidates = _nse_daily_pe_candidates(entries)
    for report_date, url, _entry in candidates:
        try:
            with opener.open(Request(url, headers=headers), timeout=18) as response:
                payload = response.read(8_000_001)
            if len(payload) > 8_000_000:
                errors.append("PE report exceeded size limit")
                continue
            records = parse_nse_pe_csv(payload, report_date=report_date)
            if records:
                return records, report_date, f"NSE official daily P/E · {report_date or 'latest available'} · {len(records):,} securities"
            errors.append("PE CSV downloaded but no Symbol/Symbol P/E columns were parsed")
        except Exception as exc:
            errors.append(f"PE CSV {type(exc).__name__}")

    detail = "; ".join(errors[-3:]) if errors else "daily P/E report was not listed"
    return {}, "", f"NSE daily P/E unavailable — {detail}"


# NSE protects its JSON APIs with Akamai bot detection. Plain urllib/requests
# can receive HTTP 403 even with valid cookies because their TLS fingerprint is
# not browser-like. curl_cffi impersonates Chrome and keeps a warmed session.
_NSE_CURL_SESSION: Any = None
_NSE_CURL_WARMED = False
_NSE_CURL_LOCK = threading.RLock()


def _nse_get_json_browser_session(url: str, timeout: int = 20) -> dict[str, Any]:
    """Fetch NSE JSON using a Chrome-impersonating, warmed curl_cffi session."""
    global _NSE_CURL_SESSION, _NSE_CURL_WARMED
    if curl_requests is None:
        raise RuntimeError("curl_cffi is required for NSE quote data; install requirements.txt")

    base_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
        "Origin": "https://www.nseindia.com",
        "Connection": "keep-alive",
    }

    with _NSE_CURL_LOCK:
        if _NSE_CURL_SESSION is None:
            _NSE_CURL_SESSION = curl_requests.Session(impersonate="chrome124")
            _NSE_CURL_WARMED = False

        def warm_session() -> None:
            global _NSE_CURL_WARMED
            # NSE hands out the cookies needed by JSON endpoints after both visits.
            home = _NSE_CURL_SESSION.get(
                "https://www.nseindia.com/", headers=base_headers, timeout=timeout
            )
            if getattr(home, "status_code", 0) >= 400:
                raise RuntimeError(f"NSE home warm-up HTTP {home.status_code}")
            chain = _NSE_CURL_SESSION.get(
                "https://www.nseindia.com/option-chain", headers=base_headers, timeout=timeout
            )
            if getattr(chain, "status_code", 0) >= 400:
                raise RuntimeError(f"NSE option-chain warm-up HTTP {chain.status_code}")
            _NSE_CURL_WARMED = True

        if not _NSE_CURL_WARMED:
            warm_session()

        response = _NSE_CURL_SESSION.get(url, headers=base_headers, timeout=timeout)
        if getattr(response, "status_code", 0) in {401, 403, 429, 503}:
            # Refresh the Akamai cookie jar once before declaring the endpoint unavailable.
            try:
                _NSE_CURL_SESSION.close()
            except Exception:
                pass
            _NSE_CURL_SESSION = curl_requests.Session(impersonate="chrome124")
            _NSE_CURL_WARMED = False
            warm_session()
            response = _NSE_CURL_SESSION.get(url, headers=base_headers, timeout=timeout)

        if getattr(response, "status_code", 0) != 200:
            raise RuntimeError(f"NSE quote API HTTP {getattr(response, 'status_code', 'unknown')}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("NSE quote API returned a non-object JSON payload")
        return payload


def _classification_text(value: Any) -> str:
    """Extract a classification label from NSE's string or nested-object forms."""
    if isinstance(value, dict):
        for key in ("name", "value", "label", "description", "industry", "sector"):
            if value.get(key) not in (None, ""):
                return _classification_text(value.get(key))
        return ""
    if isinstance(value, (list, tuple)):
        return next((_classification_text(item) for item in value if _classification_text(item)), "")
    text = " ".join(str(value or "").split())
    if text.casefold() in {"", "-", "—", "na", "n/a", "none", "null", "nan", "unclassified"}:
        return ""
    return text


def extract_nse_company_classification(payload: Any) -> dict[str, str]:
    """Extract NSE four-level classification from the live GetQuoteApi payload.

    The current response shape is equityResponse[0].secInfo with keys
    macro, sector, industryInfo and basicIndustry. Older nested variations
    are accepted as well.
    """
    if not isinstance(payload, dict):
        return {}

    aliases = {
        "macro_sector": ("macro", "macroEconomicSector", "macroSector"),
        "sector": ("sector", "sectorName"),
        "industry": ("industryInfo", "industry", "industryName"),
        "basic_industry": ("basicIndustry", "basic_industry", "basicIndustryName"),
    }
    contexts: list[dict[str, Any]] = []

    # Exact, current NSE GetQuoteApi schema.
    equity_rows = payload.get("equityResponse")
    if isinstance(equity_rows, list):
        for row in equity_rows:
            if isinstance(row, dict) and isinstance(row.get("secInfo"), dict):
                contexts.append(row["secInfo"])
            if isinstance(row, dict):
                for key in ("industryInfo", "securityInfo"):
                    if isinstance(row.get(key), dict):
                        contexts.append(row[key])
    elif isinstance(equity_rows, dict):
        sec_info = equity_rows.get("secInfo")
        if isinstance(sec_info, dict):
            contexts.append(sec_info)

    # Compatibility for older wrapped payloads and direct classification objects.
    for key in ("secInfo", "industryInfo", "securityInfo"):
        if isinstance(payload.get(key), dict):
            contexts.append(payload[key])
    nested_data = payload.get("data")
    if isinstance(nested_data, dict):
        for key in ("secInfo", "industryInfo", "securityInfo"):
            if isinstance(nested_data.get(key), dict):
                contexts.append(nested_data[key])

    result: dict[str, str] = {}
    for target, candidates in aliases.items():
        for context in contexts:
            value = next((context.get(key) for key in candidates if context.get(key) not in (None, "")), None)
            text = _classification_text(value)
            if text:
                result[target] = text
                break
    return result


def _nse_company_quote_api_url(symbol: str) -> str:
    """Build the current NSE equity quote endpoint used for company metadata."""
    base_symbol = _nse_mcap_symbol(symbol)
    if not base_symbol:
        return ""
    query = urlencode({
        "functionName": "getSymbolData",
        "marketType": "N",
        "series": "EQ",
        "symbol": base_symbol,
    })
    return f"https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?{query}"


@st.cache_data(ttl=900, max_entries=3000, show_spinner=False)
def get_nse_company_classification(symbol: str) -> dict[str, str]:
    """Fetch NSE classification for NSE symbols, including dual-listed .BO tickers.

    A .BO suffix identifies the Yahoo listing used for the price/fundamentals
    request; it does NOT prove the company is BSE-exclusive. Strip the suffix
    and attempt the corresponding NSE cash-market symbol. Empty results have a
    short cache lifetime so transient NSE/Akamai failures do not hide a sector
    for an entire day.
    """
    base_symbol = _nse_mcap_symbol(symbol)
    if not base_symbol:
        return {}
    api_url = _nse_company_quote_api_url(base_symbol)
    try:
        payload = _nse_get_json_browser_session(api_url)
        return extract_nse_company_classification(payload)
    except Exception:
        return {}


def extract_company_overview_classification(info: dict[str, Any] | None) -> dict[str, str]:
    """Extract sector/industry labels exposed by the company overview/profile.

    Yahoo-style company profiles commonly expose `sector` and `industry` as
    first-class fields. Some adapters nest them under summaryProfile/assetProfile,
    while other adapters include a labelled footer such as
    `Sector: Financial Services · Industry: Banks - Regional`.
    Only explicitly labelled metadata is parsed; free-form business prose is
    never mined for guessed classifications.
    """
    details = info if isinstance(info, dict) else {}
    contexts: list[dict[str, Any]] = [details]
    for nested_key in ("summaryProfile", "summary_profile", "assetProfile",
                       "asset_profile", "companyProfile", "company_profile",
                       "profile", "companyOverview", "company_overview"):
        nested = details.get(nested_key)
        if isinstance(nested, dict):
            contexts.append(nested)

    aliases = {
        "macro_sector": ("macroSector", "macro_sector", "macro", "macroEconomicSector"),
        "sector": ("sector", "sectorName", "sector_name"),
        "industry": ("industry", "industryInfo", "industryName", "industry_name"),
        "basic_industry": ("basicIndustry", "basic_industry", "basicIndustryName", "basic_industry_name"),
    }
    extracted: dict[str, str] = {}
    for target, candidates in aliases.items():
        for context in contexts:
            candidate = next((context.get(key) for key in candidates
                              if context.get(key) not in (None, "")), None)
            label = _classification_text(candidate)
            if label:
                extracted[target] = label
                break

    # Optional adapters store the classification footer as a single string.
    # Parse only explicit `Label: value` metadata and stop at the next known
    # classification/exchange label, avoiding guesses from business prose.
    metadata_fields = (
        "classificationSummary", "classification_summary", "overviewMetadata",
        "overview_metadata", "profileMetadata", "profile_metadata",
        "companyOverviewText", "company_overview_text", "overviewFooter",
        "overview_footer", "longBusinessSummary",
    )
    metadata_text = " ".join(
        str(details.get(key) or "") for key in metadata_fields
        if isinstance(details.get(key), str)
    )
    if metadata_text:
        labels = {
            "macro_sector": r"macro\s+sector",
            "sector": r"sector",
            "industry": r"industry",
            "basic_industry": r"basic\s+industry",
        }
        # `Sector:` and `Industry:` must be explicit; the capture ends at the
        # next metadata label or separator, for example `· Exchange:`.
        for target, label_pattern in labels.items():
            if extracted.get(target):
                continue
            match = re.search(
                rf"(?:^|[\n;|·])\s*{label_pattern}\s*:\s*(.*?)"
                rf"(?=\s*(?:[·;|]\s*)?(?:macro\s+sector|sector|industry|basic\s+industry|exchange|classification)\s*:|$)",
                metadata_text, flags=re.IGNORECASE,
            )
            if match:
                label = _classification_text(match.group(1))
                if label:
                    extracted[target] = label
    return extracted


def resolve_company_classification(
    info: dict[str, Any] | None,
    nse_classification: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Prefer official NSE labels, then company-overview profile metadata.

    Overview labels are the next trusted fallback because the same values are
    already displayed with the company's profile. Empty/sentinel values such
    as `Unclassified` never override a valid classification from another
    source.
    """
    details = info if isinstance(info, dict) else {}
    nse = nse_classification if isinstance(nse_classification, dict) else {}
    overview = extract_company_overview_classification(details)
    result: dict[str, str] = {}
    used_nse = False
    used_overview = False
    for key in ("macro_sector", "sector", "industry", "basic_industry"):
        official_value = _classification_text(nse.get(key))
        overview_value = _classification_text(overview.get(key))
        value = official_value or overview_value
        result[key] = value or "Unclassified"
        if official_value:
            used_nse = True
        elif overview_value:
            used_overview = True
    if used_nse and used_overview:
        result["source"] = "NSE official + company overview profile fallback"
    elif used_nse:
        result["source"] = "NSE official classification"
    elif used_overview:
        result["source"] = "Company overview profile classification"
    else:
        result["source"] = "Unavailable — classification not returned"
    return result


def merge_company_classification_with_heatmap(
    base_classification: dict[str, Any] | None,
    heatmap_classification: dict[str, Any] | None,
) -> dict[str, str]:
    """Merge heatmap labels without allowing placeholders to erase good data."""
    base = base_classification if isinstance(base_classification, dict) else {}
    heatmap = heatmap_classification if isinstance(heatmap_classification, dict) else {}
    merged = {
        key: (_classification_text(base.get(key)) or "Unclassified")
        for key in ("macro_sector", "sector", "industry", "basic_industry")
    }
    merged["source"] = str(base.get("source") or "Unavailable — classification not returned")
    heatmap_used = False
    for key in ("macro_sector", "sector", "industry", "basic_industry"):
        heatmap_value = _classification_text(heatmap.get(key))
        # `_classification_text` intentionally converts sentinels such as
        # `Unclassified`, `—`, and `N/A` to empty strings.
        if heatmap_value:
            merged[key] = heatmap_value
            heatmap_used = True
    if heatmap_used:
        merged["source"] = (merged["source"] + " · exact heatmap constituent mapping").strip(" ·")
    return merged


def normalize_industry_lookup_key(value: Any) -> str:
    """Normalize sector/industry labels for stable peer lookups.

    Handles harmless provider variations such as ampersands, punctuation,
    whitespace and the Defense/Defence spelling difference.
    """
    text = str(value or "").strip().casefold()
    text = text.replace("&", " and ")
    text = text.replace("defence", "defense")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def extract_nse_industry_pe(payload: Any) -> dict[str, Any]:
    """Extract NSE's industry P/E or its sector-level P/E benchmark.

    NSE's quote-equity response has historically exposed `metadata.pdSectorPe`
    (the P/E for the associated sector benchmark). Some quote variants may
    expose an industry-specific P/E directly. Keep those two meanings separate
    so the UI never labels a sector proxy as an exact industry aggregate.
    """
    if not isinstance(payload, (dict, list)):
        return {"industry_pe": np.nan, "sector_pe": np.nan, "sector_index": "", "as_of": ""}

    exact_keys = {
        "industrype", "industryperatio", "industryaveragepe",
        "industrypevalue", "industrypebenchmark",
    }
    sector_keys = {
        "pdsectorpe", "sectorpe", "sectorperatio", "sectoraveragepe",
        "sectorpevalue", "pdsectorperatio",
    }
    industry_values: list[float] = []
    sector_values: list[float] = []
    sector_indexes: list[str] = []
    as_of_values: list[str] = []

    def walk(node: Any, parent_keys: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            normalized_items = {
                re.sub(r"[^a-z0-9]", "", str(key).lower()): (key, value)
                for key, value in node.items()
            }
            # A nested `industryInfo: {pe: ...}` shape is accepted only when
            # the parent context itself is explicitly industry-related.
            industry_context = any("industry" in key for key in parent_keys[-2:])
            if industry_context:
                for key in ("pe", "peratio", "averagepe"):
                    if key in normalized_items:
                        number = safe_num(normalized_items[key][1])
                        if np.isfinite(number) and number > 0:
                            industry_values.append(float(number))
                            break
            for normalized, (original, value) in normalized_items.items():
                if normalized in exact_keys:
                    number = safe_num(value)
                    if np.isfinite(number) and number > 0:
                        industry_values.append(float(number))
                elif normalized in sector_keys:
                    number = safe_num(value)
                    if np.isfinite(number) and number > 0:
                        sector_values.append(float(number))
                elif normalized in {"pdsectorind", "sectorindex", "sectorbenchmark"} and value not in (None, ""):
                    sector_indexes.append(str(value).strip())
                elif normalized in {"lastupdatetime", "lastupdated", "asof", "date"} and value not in (None, ""):
                    as_of_values.append(str(value).strip())
                if isinstance(value, (dict, list)):
                    walk(value, parent_keys + (normalized,))
        elif isinstance(node, list):
            for item in node:
                walk(item, parent_keys)

    walk(payload)
    return {
        "industry_pe": industry_values[0] if industry_values else np.nan,
        "sector_pe": sector_values[0] if sector_values else np.nan,
        "sector_index": sector_indexes[0] if sector_indexes else "",
        "as_of": as_of_values[0] if as_of_values else "",
    }


def resolve_stock_industry_pe(
    info: dict[str, Any] | None,
    nse_pe_data: dict[str, Any] | None = None,
    heatmap_industry_entry: dict[str, Any] | None = None,
) -> tuple[float, str, str]:
    """Choose the best available industry benchmark for the stock detail card.

    Exact industry aggregates take precedence. NSE's `pdSectorPe` field is a
    sector benchmark rather than an industry aggregate, so it is resolved by
    the separate sector-P/E field instead of being substituted here.
    """
    details = info if isinstance(info, dict) else {}
    nse = nse_pe_data if isinstance(nse_pe_data, dict) else {}
    heat = heatmap_industry_entry if isinstance(heatmap_industry_entry, dict) else {}

    exact_nse = safe_num(nse.get("industry_pe"))
    if np.isfinite(exact_nse) and exact_nse > 0:
        return float(exact_nse), "Industry P/E", "NSE quote-equity · industry P/E"

    heat_pe = safe_num(heat.get("pe"))
    if np.isfinite(heat_pe) and heat_pe > 0:
        coverage = heat.get("coverage")
        stocks = heat.get("stocks")
        coverage_note = f" · {coverage}/{stocks} stocks with P/E" if coverage is not None and stocks is not None else ""
        source_note = str(heat.get("source") or "STOCKVISION industry aggregate · selected heatmap universe")
        return float(heat_pe), "Industry P/E", f"{source_note}{coverage_note}"

    exact_yahoo = next((
        safe_num(details.get(key)) for key in ("industryPE", "industryPe", "industry_pe", "industryPeRatio")
        if np.isfinite(safe_num(details.get(key))) and safe_num(details.get(key)) > 0
    ), np.nan)
    if np.isfinite(exact_yahoo):
        return float(exact_yahoo), "Industry P/E", "Yahoo Finance · provider-reported industry P/E"

    return np.nan, "Industry P/E", "Unavailable — no exact industry benchmark or peer-group aggregate returned"


def resolve_stock_sector_pe(
    nse_pe_data: dict[str, Any] | None = None,
    heatmap_sector_entry: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Resolve sector P/E from the selected heatmap universe, then NSE benchmark."""
    nse = nse_pe_data if isinstance(nse_pe_data, dict) else {}
    heat = heatmap_sector_entry if isinstance(heatmap_sector_entry, dict) else {}
    heat_pe = safe_num(heat.get("pe"))
    if np.isfinite(heat_pe) and heat_pe > 0:
        coverage = heat.get("coverage")
        stocks = heat.get("stocks")
        suffix = f" · {coverage}/{stocks} stocks with P/E" if coverage is not None and stocks is not None else ""
        return float(heat_pe), f"STOCKVISION sector aggregate · selected heatmap universe{suffix}"
    nse_pe = safe_num(nse.get("sector_pe"))
    if np.isfinite(nse_pe) and nse_pe > 0:
        sector_index = str(nse.get("sector_index") or "NSE sector benchmark").strip()
        return float(nse_pe), f"NSE quote benchmark · {sector_index}"
    return np.nan, "Unavailable — no sector P/E benchmark returned"


def resolve_stock_book_value(info: dict[str, Any] | None, latest_price: Any = np.nan) -> tuple[float, str]:
    """Resolve book value per share; derive from price/PB only as a fallback."""
    details = info if isinstance(info, dict) else {}
    for key in ("bookValue", "book_value", "bookValuePerShare", "book_value_per_share", "netAssetValuePerShare"):
        value = safe_num(details.get(key))
        if np.isfinite(value):
            return float(value), f"Provider-reported {key}"
    price = safe_num(latest_price)
    pb = safe_num(details.get("priceToBook"))
    if np.isfinite(price) and price > 0 and np.isfinite(pb) and pb > 0:
        return float(price / pb), "Derived as latest price ÷ P/B ratio"
    return np.nan, "Unavailable — provider did not supply book value or usable P/B"


def resolve_stock_statement_fundamentals(
    info: dict[str, Any] | None,
    latest_price: Any,
    market_cap: Any,
    nse_mcap_record: dict[str, Any] | None,
    annual_income_statement: pd.DataFrame | None,
    annual_balance_sheet: pd.DataFrame | None,
) -> dict[str, Any]:
    """Fill missing book value, P/B and ROE from reported annual statements.

    No financial metric is set to zero. Amounts are converted to INR only for
    book-value-per-share; ROE is a ratio and is scale invariant.
    """
    details = info if isinstance(info, dict) else {}
    income = annual_income_statement if isinstance(annual_income_statement, pd.DataFrame) else pd.DataFrame()
    balance = annual_balance_sheet if isinstance(annual_balance_sheet, pd.DataFrame) else pd.DataFrame()
    price = safe_num(latest_price)
    cap = safe_num(market_cap)
    mcap_record = nse_mcap_record if isinstance(nse_mcap_record, dict) else {}

    def ordered_statement_values(frame: pd.DataFrame, candidates: list[str]) -> pd.Series:
        if frame is None or frame.empty:
            return pd.Series(dtype=float)
        row = statement_row(frame, candidates)
        if row is None:
            return pd.Series(dtype=float)
        values = pd.to_numeric(row, errors="coerce")
        if isinstance(values, pd.DataFrame):
            values = values.iloc[0]
        values = pd.Series(values.to_numpy(), index=values.index).replace([np.inf, -np.inf], np.nan).dropna()
        parsed_dates = pd.to_datetime(values.index, errors="coerce")
        valid_dates = ~pd.isna(parsed_dates)
        if bool(np.asarray(valid_dates).any()):
            values = pd.Series(values.to_numpy()[valid_dates], index=pd.DatetimeIndex(parsed_dates[valid_dates]))
            values = values.loc[~values.index.duplicated(keep="last")].sort_index(ascending=False)
        return values

    equity_values = ordered_statement_values(balance, [
        "Common Stock Equity", "Stockholders Equity", "Total Stockholder Equity",
        "Total Equity Gross Minority Interest", "Total Equity",
    ])
    income_values = ordered_statement_values(income, [
        "Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operations",
        "Net Income Including Noncontrolling Interests", "Profit After Tax", "PAT",
    ])

    # Shares in issue from the official NSE MCAP report is preferred.
    shares = next((value for value in (
        _nse_mcap_number(mcap_record.get("issue_size")),
        safe_num(details.get("sharesOutstanding")),
        safe_num(details.get("impliedSharesOutstanding")),
        cap / price if np.isfinite(cap) and cap > 0 and np.isfinite(price) and price > 0 else np.nan,
    ) if np.isfinite(value) and value > 0), np.nan)

    equity_latest = safe_num(equity_values.iloc[0]) if len(equity_values) else np.nan
    equity_previous = safe_num(equity_values.iloc[1]) if len(equity_values) > 1 else np.nan
    income_latest = safe_num(income_values.iloc[0]) if len(income_values) else np.nan

    equity_unit = str(balance.attrs.get("amount_unit", "raw")).strip().lower() if not balance.empty else "raw"
    equity_raw_inr = equity_latest * 10_000_000.0 if equity_unit in {"cr", "crore", "crores"} and np.isfinite(equity_latest) else equity_latest

    book_value = next((value for value in (
        safe_num(details.get("bookValue")),
        safe_num(details.get("book_value")),
        safe_num(details.get("bookValuePerShare")),
        safe_num(details.get("book_value_per_share")),
    ) if np.isfinite(value)), np.nan)
    book_value_source = "Provider-reported book value" if np.isfinite(book_value) else "Unavailable"
    if not np.isfinite(book_value) and np.isfinite(equity_raw_inr) and np.isfinite(shares) and shares > 0:
        book_value = float(equity_raw_inr / shares)
        book_value_source = "Annual balance-sheet equity ÷ NSE/provider shares in issue"

    pb = safe_num(details.get("priceToBook"))
    pb_source = "Provider-reported P/B" if np.isfinite(pb) and pb > 0 else "Unavailable"
    if not (np.isfinite(pb) and pb > 0) and np.isfinite(price) and price > 0 and np.isfinite(book_value) and book_value > 0:
        pb = float(price / book_value)
        pb_source = "Latest price ÷ statement-derived book value per share"

    roe = safe_num(details.get("returnOnEquity"))
    roe_source = "Provider-reported ROE" if np.isfinite(roe) else "Unavailable"
    if not np.isfinite(roe) and np.isfinite(income_latest) and np.isfinite(equity_latest) and equity_latest != 0:
        denominator = (equity_latest + equity_previous) / 2.0 if np.isfinite(equity_previous) else equity_latest
        if denominator != 0:
            roe = float(income_latest / denominator)
            roe_source = "Annual net income ÷ average shareholder equity" if np.isfinite(equity_previous) else "Annual net income ÷ latest shareholder equity"

    return {
        "book_value_per_share": book_value,
        "book_value_source": book_value_source,
        "price_to_book": pb,
        "price_to_book_source": pb_source,
        "return_on_equity": roe,
        "return_on_equity_source": roe_source,
        "shares_outstanding": shares,
    }


def resolve_stock_eps_values(
    info: dict[str, Any] | None,
    latest_price: Any = np.nan,
    pe_ttm: Any = np.nan,
    annual_income_statement: pd.DataFrame | None = None,
) -> tuple[float, str, float, str]:
    """Resolve reported FY EPS and TTM EPS without silently duplicating the metrics."""
    details = info if isinstance(info, dict) else {}
    eps_fy = np.nan
    eps_fy_source = "Unavailable — latest FY EPS not supplied"
    for key in ("basicEPS", "basicEps", "earningsPerShare", "reportedEPS", "eps"):
        candidate = safe_num(details.get(key))
        if np.isfinite(candidate):
            eps_fy = float(candidate)
            eps_fy_source = f"Provider-reported {key}"
            break

    if not np.isfinite(eps_fy) and isinstance(annual_income_statement, pd.DataFrame) and not annual_income_statement.empty:
        eps_row = statement_row(
            annual_income_statement,
            ["Basic EPS", "Basic EPS from continuing operations", "Diluted EPS", "Earnings Per Share"],
        )
        if eps_row is not None:
            eps_values = pd.to_numeric(eps_row, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not eps_values.empty:
                parsed_dates = pd.to_datetime(eps_values.index, errors="coerce")
                if bool(np.asarray(~pd.isna(parsed_dates)).any()):
                    dated = pd.Series(eps_values.to_numpy(), index=pd.DatetimeIndex(parsed_dates))
                    dated = dated.loc[~dated.index.isna()].sort_index(ascending=False)
                    if not dated.empty:
                        eps_fy = safe_num(dated.iloc[0])
                else:
                    eps_fy = safe_num(eps_values.iloc[0])
                if np.isfinite(eps_fy):
                    eps_fy_source = "Latest annual income statement · reported EPS"

    eps_ttm = next((
        value for value in (
            safe_num(details.get("trailingEps")),
            safe_num(details.get("epsTrailingTwelveMonths")),
            safe_num(details.get("ttmEps")),
        ) if np.isfinite(value)
    ), np.nan)
    eps_ttm_source = "Provider-reported trailing EPS (TTM)" if np.isfinite(eps_ttm) else "Unavailable — TTM EPS not supplied"
    if not np.isfinite(eps_ttm):
        price = safe_num(latest_price)
        pe_value = safe_num(pe_ttm)
        if np.isfinite(price) and price > 0 and np.isfinite(pe_value) and abs(pe_value) > 1e-12:
            eps_ttm = float(price / pe_value)
            eps_ttm_source = "Derived as latest price ÷ TTM P/E"
    return eps_fy, eps_fy_source, eps_ttm, eps_ttm_source


def _nse_company_quote_equity_url(symbol: str) -> str:
    """Build the NSE quote-equity endpoint used for official valuation fields."""
    base_symbol = _nse_mcap_symbol(symbol)
    if not base_symbol:
        return ""
    return f"https://www.nseindia.com/api/quote-equity?{urlencode({'symbol': base_symbol})}"


@st.cache_data(ttl=900, max_entries=1200, show_spinner=False)
def get_nse_company_industry_pe(symbol: str) -> dict[str, Any]:
    """Fetch NSE classification and valuation for NSE symbols, including dual-listed .BO tickers."""
    raw_symbol = str(symbol or "").strip().upper()
    if not raw_symbol:
        return {"industry_pe": np.nan, "sector_pe": np.nan, "sector_index": "", "as_of": "", "source": "NSE symbol unavailable"}
    # .BO means the selected quote came from BSE. Many such companies are
    # also listed on NSE; _nse_company_quote_api_url strips the suffix.
    api_url = _nse_company_quote_api_url(raw_symbol)
    try:
        payload = _nse_get_json_browser_session(api_url)
        result = extract_nse_industry_pe(payload)
        result["classification"] = extract_nse_company_classification(payload)
        result["source"] = "NSE official GetQuoteApi"
        if result["classification"] and not (
            np.isfinite(safe_num(result.get("industry_pe")))
            or np.isfinite(safe_num(result.get("sector_pe")))
        ):
            result["source"] = "NSE official classification; no quote P/E benchmark returned"
        return result
    except Exception as exc:
        return {
            "industry_pe": np.nan,
            "sector_pe": np.nan,
            "sector_index": "",
            "as_of": "",
            "classification": {},
            "source": f"NSE quote unavailable — {type(exc).__name__}",
        }


def resolve_company_trailing_pe(
    info: dict[str, Any] | None,
    latest_price: Any,
    nse_pe_record: dict[str, Any] | None = None,
    nse_mcap_record: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Resolve company trailing P/E from NSE daily report, then vendor EPS/P-E.

    NSE's daily Symbol P/E is an end-of-day value. When the matching NSE MCAP
    close is available, scale it by latest_price / report_close so the displayed
    ratio tracks the current Kotak Neo quote without inventing earnings.
    """
    details = info if isinstance(info, dict) else {}
    official_pe = nse_pe_record if isinstance(nse_pe_record, dict) else {}
    official_cap = nse_mcap_record if isinstance(nse_mcap_record, dict) else {}
    price = safe_num(latest_price)
    report_close = safe_num(official_cap.get("close_price"))
    symbol_pe = safe_num(official_pe.get("symbol_pe"))
    adjusted_pe = safe_num(official_pe.get("adjusted_pe"))
    selected_pe = symbol_pe if np.isfinite(symbol_pe) and abs(symbol_pe) > 1e-12 else adjusted_pe
    pe_label = "NSE daily Symbol P/E" if np.isfinite(symbol_pe) and abs(symbol_pe) > 1e-12 else "NSE daily Adjusted P/E"
    if np.isfinite(selected_pe) and abs(selected_pe) > 1e-12:
        if np.isfinite(price) and price > 0 and np.isfinite(report_close) and report_close > 0:
            return float(selected_pe * price / report_close), f"{pe_label} · adjusted to latest price"
        return float(selected_pe), pe_label

    eps = safe_num(details.get("trailingEps"))
    if np.isfinite(price) and price > 0 and np.isfinite(eps) and abs(eps) > 1e-12:
        return float(price / eps), "Latest price ÷ provider trailing EPS"
    provider_pe = safe_num(details.get("trailingPE"))
    if np.isfinite(provider_pe) and abs(provider_pe) > 1e-12:
        return float(provider_pe), "Provider-reported trailing P/E"
    return np.nan, "Unavailable — NSE P/E / TTM EPS/P/E missing"


def calculate_group_pe_summary(
    frame: pd.DataFrame,
    group_columns: list[str] | tuple[str, ...],
    pe_column_name: str,
) -> pd.DataFrame:
    """Compute market-cap / gross TTM earnings for each sector or industry.

    Earnings for each member are inferred as market cap / current trailing P/E.
    Negative earnings are retained, matching the gross-earnings aggregation
    principle used in NSE index P/E methodology. Groups with non-positive total
    earnings have no meaningful positive P/E and are returned as NaN.
    """
    columns = list(group_columns)
    output_columns = columns + [
        "Stocks", "P/E coverage", "Coverage %", "Covered market cap (₹ Cr)",
        "TTM earnings (₹ Cr)", pe_column_name,
    ]
    if frame is None or frame.empty or not all(col in frame.columns for col in columns):
        return pd.DataFrame(columns=output_columns)
    working = frame.copy()
    working["_group_market_cap"] = pd.to_numeric(working.get("Market cap"), errors="coerce")
    working["_group_pe"] = pd.to_numeric(working.get("Company P/E"), errors="coerce")
    rows: list[dict[str, Any]] = []
    for group_key, group in working.groupby(columns, dropna=False, sort=False):
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        labels = {column: str(value) for column, value in zip(columns, key_values)}
        if any(value in {"", "Unclassified", "nan", "None"} for value in labels.values()):
            continue
        eligible = group.loc[
            np.isfinite(group["_group_market_cap"])
            & (group["_group_market_cap"] > 0)
            & np.isfinite(group["_group_pe"])
            & (group["_group_pe"].abs() > 1e-12)
        ].copy()
        covered_cap = float(eligible["_group_market_cap"].sum()) if not eligible.empty else 0.0
        gross_earnings = float((eligible["_group_market_cap"] / eligible["_group_pe"]).sum()) if not eligible.empty else 0.0
        group_pe = covered_cap / gross_earnings if covered_cap > 0 and gross_earnings > 0 else np.nan
        total_stocks = int(len(group))
        coverage = int(len(eligible))
        row = {
            **labels,
            "Stocks": total_stocks,
            "P/E coverage": coverage,
            "Coverage %": coverage / total_stocks * 100.0 if total_stocks else 0.0,
            "Covered market cap (₹ Cr)": covered_cap / 10_000_000.0,
            "TTM earnings (₹ Cr)": gross_earnings / 10_000_000.0,
            pe_column_name: group_pe,
        }
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=output_columns)
    return pd.DataFrame(rows, columns=output_columns).sort_values(
        "Covered market cap (₹ Cr)", ascending=False, kind="stable"
    ).reset_index(drop=True)


def build_heatmap_stock_peer_pe_lookup(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Bind already-calculated heatmap peer P/Es to each constituent symbol.

    The stock detail page should not have to reproduce sector/industry string
    matching. A symbol-level lookup is deterministic even when providers use
    different labels for the same classification.
    """
    if frame is None or frame.empty:
        return {}
    required = {"Exchange symbol", "Ticker", "Sector", "Industry", "Sector P/E", "Industry P/E"}
    if not required.issubset(set(frame.columns)):
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        sector = str(row.get("Sector") or "").strip()
        industry = str(row.get("Industry") or "").strip()
        entry = {
            "pe": safe_num(row.get("Industry P/E")),
            "sector_pe": safe_num(row.get("Sector P/E")),
            "sector": sector,
            "industry": industry,
            "coverage": None,
            "stocks": None,
            "source": "STOCKVISION heatmap peer aggregate · symbol matched",
        }
        raw_symbols = (row.get("Exchange symbol"), row.get("Ticker"))
        for raw_symbol in raw_symbols:
            raw = str(raw_symbol or "").strip().upper()
            if not raw:
                continue
            base = _nse_mcap_symbol(raw)
            for key in (raw, base, f"{base}.NS" if base else ""):
                if key:
                    lookup[key] = entry
    return lookup


def resolve_heatmap_market_cap(
    info: dict[str, Any] | None,
    latest_price: Any = np.nan,
    nse_record: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Return a genuine INR market cap and its derivation/source.

    Prefer NSE's official issue size multiplied by the newest available price
    (Kotak Neo when available). Otherwise use NSE's reported market cap, then
    provider fundamentals. Never invent a median/equal-weight cap.
    """
    details = info if isinstance(info, dict) else {}
    official_nse = nse_record if isinstance(nse_record, dict) else {}
    nse_issue_size = _nse_mcap_number(official_nse.get("issue_size"))
    nse_reported_cap = _nse_mcap_number(official_nse.get("market_cap"))
    price = next((
        value for value in (
            safe_num(details.get("currentPrice")),
            safe_num(details.get("regularMarketPrice")),
            safe_num(latest_price),
        ) if np.isfinite(value) and value > 0
    ), np.nan)
    report_date = str(official_nse.get("trade_date") or "").strip()
    date_note = f" · NSE {report_date}" if report_date else ""
    if np.isfinite(nse_issue_size) and nse_issue_size > 0 and np.isfinite(price) and price > 0:
        price_provider = str(details.get("_market_data_provider") or "latest available")
        return float(nse_issue_size * price), f"NSE issue size × {price_provider} price{date_note}"
    if np.isfinite(nse_reported_cap) and nse_reported_cap > 0:
        return float(nse_reported_cap), f"NSE official daily market cap{date_note}"

    shares = next((
        value for value in (
            safe_num(details.get("sharesOutstanding")),
            safe_num(details.get("impliedSharesOutstanding")),
        ) if np.isfinite(value) and value > 0
    ), np.nan)
    if np.isfinite(shares) and np.isfinite(price):
        provider = str(details.get("_market_data_provider") or "latest available quote")
        return float(shares * price), f"Shares outstanding × {provider} price"

    reported = next((
        value for value in (
            safe_num(details.get("marketCap")),
            safe_num(details.get("market_cap")),
        ) if np.isfinite(value) and value > 0
    ), np.nan)
    if np.isfinite(reported):
        return float(reported), str(details.get("_fundamentals_provider") or "Provider-reported market cap")

    # Explicit crore-denominated fields are converted to raw INR for treemap math.
    reported_crore = next((
        value for value in (
            safe_num(details.get("marketCapCrores")),
            safe_num(details.get("market_cap_crores")),
            safe_num(details.get("marketCapInCrores")),
        ) if np.isfinite(value) and value > 0
    ), np.nan)
    if np.isfinite(reported_crore):
        return float(reported_crore * 10_000_000.0), "Provider-reported market cap (₹ Cr converted to INR)"
    return np.nan, "Unavailable — no verified market-cap data"


def _risk_statement_series(frame: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Return a provider statement row ordered newest first where dates exist."""
    found = statement_row(frame, candidates)
    if found is None:
        return pd.Series(dtype=float)
    if isinstance(found, pd.DataFrame):
        found = found.iloc[0]
    values = pd.to_numeric(found, errors="coerce")
    try:
        parsed_dates = pd.to_datetime(values.index, errors="coerce")
        valid = ~pd.isna(parsed_dates)
        if bool(np.asarray(valid).any()):
            values = pd.Series(values.to_numpy()[valid], index=pd.DatetimeIndex(parsed_dates[valid]))
            values = values.loc[~values.index.duplicated(keep="last")].sort_index(ascending=False)
    except Exception:
        # Preserve the provider's original period order when labels cannot parse.
        pass
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _risk_latest_value(frame: pd.DataFrame, candidates: list[str]) -> float:
    values = _risk_statement_series(frame, candidates)
    return safe_num(values.iloc[0]) if not values.empty else np.nan


def _risk_latest_and_previous(frame: pd.DataFrame, candidates: list[str]) -> tuple[float, float]:
    values = _risk_statement_series(frame, candidates)
    latest = safe_num(values.iloc[0]) if len(values) else np.nan
    previous = safe_num(values.iloc[1]) if len(values) > 1 else np.nan
    return latest, previous


def _risk_first_info_value(info: dict[str, Any], *keys: str) -> float:
    """Read numeric fundamentals despite provider casing/spacing conventions."""
    if not isinstance(info, dict):
        return np.nan
    normalised = {
        re.sub(r"[^a-z0-9]", "", str(name).casefold()): value
        for name, value in info.items()
    }
    for key in keys:
        value = safe_num(info.get(key))
        if not np.isfinite(value):
            value = safe_num(normalised.get(re.sub(r"[^a-z0-9]", "", str(key).casefold())))
        if np.isfinite(value):
            return value
    return np.nan


def build_stock_risk_fundamentals(
    info: dict[str, Any],
    statements: dict[str, pd.DataFrame],
    market_price: float | None = None,
) -> dict[str, Any]:
    """Map free-source company information and annual statements to the 14 risk inputs.

    Financial statement ratios are preferred where the underlying line items are
    available. Missing provider data remains missing; this function never treats
    an unavailable value as zero.
    """
    info = info if isinstance(info, dict) else {}
    statements = statements if isinstance(statements, dict) else {}
    income = statements.get("Income statement", pd.DataFrame())
    balance = statements.get("Balance sheet", pd.DataFrame())
    cash_flow = statements.get("Cash flow", pd.DataFrame())

    revenue, revenue_prior = _risk_latest_and_previous(
        income, ["Total Revenue", "Operating Revenue", "Revenue"]
    )
    if not np.isfinite(revenue):
        revenue = _risk_first_info_value(info, "totalRevenue", "revenueTTM", "total_revenue")
    ebit = _risk_latest_value(income, ["EBIT", "Operating Income", "Operating Profit"])
    if not np.isfinite(ebit):
        ebit = _risk_first_info_value(info, "ebit", "operatingIncome", "operating_income")
    ebitda = _risk_latest_value(income, ["EBITDA", "Normalized EBITDA"])
    if not np.isfinite(ebitda):
        ebitda = _risk_first_info_value(info, "ebitda", "normalizedEbitda")
    net_income = _risk_latest_value(
        income, ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operations"]
    )
    if not np.isfinite(net_income):
        net_income = _risk_first_info_value(info, "netIncomeToCommon", "netIncome", "net_income")
    eps, eps_prior = _risk_latest_and_previous(
        income, ["Diluted EPS", "Basic EPS", "EPS", "Diluted Earnings Per Share", "Basic Earnings Per Share"]
    )
    if not np.isfinite(eps):
        eps = _risk_first_info_value(info, "trailingEps", "eps")
    interest_expense = _risk_latest_value(
        income, ["Interest Expense", "Interest Expense Non Operating", "Finance Costs", "Finance Cost"]
    )
    if not np.isfinite(ebit):
        profit_before_tax = _risk_latest_value(
            income, ["Profit Before Tax", "Profit Before Tax From Continuing Operations", "Profit Before Tax From Continuing And Discontinued Operation"]
        )
        # Finance costs are deducted before profit before tax. Adding them back
        # gives an EBIT proxy when an exchange taxonomy omits an explicit EBIT fact.
        if np.isfinite(profit_before_tax) and np.isfinite(interest_expense):
            ebit = profit_before_tax + abs(interest_expense)

    equity = _risk_latest_value(
        balance, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Total Stockholder Equity", "Total Equity"]
    )
    total_debt = _risk_latest_value(balance, ["Total Debt"])
    if not np.isfinite(total_debt):
        long_debt = _risk_latest_value(
            balance, ["Long Term Debt And Capital Lease Obligation", "Long Term Debt", "Long Term Borrowings"]
        )
        short_debt = _risk_latest_value(
            balance, ["Current Debt And Capital Lease Obligation", "Current Debt", "Short Term Borrowings"]
        )
        debt_parts = [v for v in (long_debt, short_debt) if np.isfinite(v)]
        total_debt = float(sum(debt_parts)) if debt_parts else np.nan

    current_assets = _risk_latest_value(balance, ["Current Assets", "Total Current Assets"])
    current_liabilities = _risk_latest_value(balance, ["Current Liabilities", "Total Current Liabilities"])
    total_assets = _risk_latest_value(balance, ["Total Assets"])
    cash = _risk_latest_value(balance, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash"])

    operating_cash_flow = _risk_latest_value(
        cash_flow, [
            "Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
            "Cash Flow From Operating Activities", "Cash From Operating Activities",
            "Total Cash From Operating Activities", "Net Cash Provided By Operating Activities",
            "Net Cash From Operating Activities", "Net Cash Generated From Operating Activities",
        ]
    )
    # Yahoo's quote fundamentals expose these two cash-flow fields even when
    # the annual cash-flow statement is not supplied. They are valid fallbacks
    # for coverage; the value is used by sign unless a revenue margin is known.
    if not np.isfinite(operating_cash_flow):
        operating_cash_flow = _risk_first_info_value(
            info, "operatingCashflow", "operatingCashFlow", "operating_cash_flow",
            "netCashProvidedByOperatingActivities", "totalCashFromOperatingActivities",
        )
    direct_free_cash_flow = _risk_latest_value(cash_flow, ["Free Cash Flow", "Free Cash Flow From Continuing Operations"])
    if not np.isfinite(direct_free_cash_flow):
        direct_free_cash_flow = _risk_first_info_value(
            info, "freeCashflow", "freeCashFlow", "free_cash_flow",
        )
    capex = _risk_latest_value(
        cash_flow, ["Capital Expenditure", "Capital Expenditures", "Purchase Of Property Plant And Equipment", "Capital Expenditure Reported"]
    )
    free_cash_flow = direct_free_cash_flow
    if not np.isfinite(free_cash_flow) and np.isfinite(operating_cash_flow) and np.isfinite(capex):
        free_cash_flow = operating_cash_flow - abs(capex)

    revenue_growth = np.nan
    if np.isfinite(revenue) and np.isfinite(revenue_prior) and revenue_prior != 0:
        revenue_growth = revenue / revenue_prior - 1.0
    if not np.isfinite(revenue_growth):
        revenue_growth = _risk_first_info_value(info, "revenueGrowth")

    roe = np.nan
    if np.isfinite(net_income) and np.isfinite(equity) and equity != 0:
        roe = net_income / equity
    if not np.isfinite(roe):
        roe = _risk_first_info_value(info, "returnOnEquity")

    debt_to_equity = np.nan
    if np.isfinite(total_debt) and np.isfinite(equity) and equity != 0:
        debt_to_equity = total_debt / equity
    if not np.isfinite(debt_to_equity):
        yahoo_debt_equity = _risk_first_info_value(info, "debtToEquity")
        if np.isfinite(yahoo_debt_equity):
            # Yahoo Finance reports debtToEquity in percentage points (e.g. 65 = 0.65x).
            debt_to_equity = yahoo_debt_equity / 100.0 if abs(yahoo_debt_equity) > 10 else yahoo_debt_equity

    interest_coverage = np.nan
    if np.isfinite(ebit) and np.isfinite(interest_expense) and abs(interest_expense) > 0:
        interest_coverage = ebit / abs(interest_expense)
    if not np.isfinite(interest_coverage):
        interest_coverage = _risk_first_info_value(info, "interestCoverage")

    current_ratio = np.nan
    if np.isfinite(current_assets) and np.isfinite(current_liabilities) and current_liabilities != 0:
        current_ratio = current_assets / current_liabilities
    if not np.isfinite(current_ratio):
        current_ratio = _risk_first_info_value(info, "currentRatio")

    capital_employed = total_assets - current_liabilities if np.isfinite(total_assets) and np.isfinite(current_liabilities) else np.nan
    if not np.isfinite(capital_employed) or capital_employed <= 0:
        capital_employed = (equity + total_debt - cash) if all(np.isfinite(v) for v in (equity, total_debt, cash)) else (equity + total_debt if np.isfinite(equity) and np.isfinite(total_debt) else np.nan)
    roce = ebit / capital_employed if np.isfinite(ebit) and np.isfinite(capital_employed) and capital_employed > 0 else np.nan
    if not np.isfinite(roce):
        roce = _risk_first_info_value(info, "returnOnCapitalEmployed", "roce")

    ebitda_margin = ebitda / revenue if np.isfinite(ebitda) and np.isfinite(revenue) and revenue != 0 else np.nan
    if not np.isfinite(ebitda_margin):
        ebitda_margin = _risk_first_info_value(info, "ebitdaMargins", "ebitdaMargin")

    eps_growth = np.nan
    if np.isfinite(eps) and np.isfinite(eps_prior) and eps_prior != 0:
        eps_growth = eps / eps_prior - 1.0
    if not np.isfinite(eps_growth):
        eps_growth = _risk_first_info_value(info, "epsGrowth", "earningsGrowth", "earningsQuarterlyGrowth", "quarterlyEarningsGrowth")

    pe_ratio = np.nan
    if not np.isfinite(pe_ratio):
        price = safe_num(market_price)
        if not np.isfinite(price) or price <= 0:
            price = _risk_first_info_value(info, "currentPrice", "regularMarketPrice", "lastPrice")
        # TTM EPS is derived from the same four reported quarters as revenue.
        # A non-positive EPS produces a negative P/E signal, not a fabricated ratio.
        if np.isfinite(price) and np.isfinite(eps) and abs(eps) > 1e-12:
            pe_ratio = price / eps
    if not np.isfinite(pe_ratio):
        pe_ratio = _risk_first_info_value(info, "trailingPE", "forwardPE")
    beta = _risk_first_info_value(info, "beta")
    promoter_pledging = _risk_first_info_value(
        info, "promoterPledgingPct", "promoterPledging", "promoterPledgedHoldingPercent",
        "pledgedPromoterHoldingPercent", "pledgedPromoterHoldingPct", "promoter_pledging_pct",
    )

    sector_and_industry = " ".join(
        str(value).strip() for value in (info.get("sector"), info.get("industry"))
        if value not in (None, "")
    )
    result: dict[str, Any] = {
        "sector": sector_and_industry,
        "debt_to_equity": debt_to_equity,
        "interest_coverage": interest_coverage,
        "current_ratio": current_ratio,
        "operating_cash_flow": operating_cash_flow,
        "free_cash_flow": free_cash_flow,
        "revenue_growth": revenue_growth,
        "roe": roe,
        "roce": roce,
        "ebitda_margin": ebitda_margin,
        "eps_growth": eps_growth,
        "pe_ratio": pe_ratio,
        "beta": beta,
        "promoter_pledging_pct": promoter_pledging,
    }
    if np.isfinite(revenue) and revenue != 0:
        if np.isfinite(operating_cash_flow):
            result["operating_cash_flow_margin"] = operating_cash_flow / revenue
        if np.isfinite(free_cash_flow):
            result["free_cash_flow_margin"] = free_cash_flow / revenue
    return result



def _risk_json_safe(value: Any) -> Any:
    """Convert pandas/NumPy payloads to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _risk_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_risk_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _risk_frame_as_of(frame: pd.DataFrame | None, period_end: pd.Timestamp) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    data = frame.copy()
    parsed = pd.to_datetime(list(data.columns), errors="coerce")
    valid_cols = [col for col, stamp in zip(data.columns, parsed) if not pd.isna(stamp) and pd.Timestamp(stamp).normalize() <= period_end]
    return data.loc[:, valid_cols].copy() if valid_cols else pd.DataFrame()


def _risk_price_as_of(frame: pd.DataFrame | None, period_end: pd.Timestamp) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    data = frame.copy()
    try:
        data.index = pd.to_datetime(data.index, errors="coerce")
        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_localize(None)
        data = data.loc[~pd.isna(data.index) & (data.index.normalize() <= period_end)].sort_index()
        return data
    except Exception:
        return pd.DataFrame()


def _persist_risk_history(
    symbol: str,
    risk_result: dict[str, Any],
    fundamentals: dict[str, Any],
    metadata: dict[str, Any],
    quarterly_history: dict[str, pd.DataFrame] | None,
    historical_prices: pd.DataFrame | None,
    benchmark_prices: pd.DataFrame | None,
    shareholding_history: pd.DataFrame | None,
    sector: str = "",
) -> None:
    """Persist filing versions and recompute every available historical TTM score.

    A corrected quarterly XBRL filing changes the source fingerprint. The full
    historical TTM series is rebuilt on each successful data refresh, so every
    dependent as-of quarter is upserted with its restated score. Filing versions
    remain in a separate audit table for traceability.
    """
    try:
        now = datetime.now(timezone.utc).isoformat()
        symbol_key = str(symbol or "").upper().strip()
        if not symbol_key:
            return
        statements = dict(quarterly_history or {})
        rows_to_store: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []

        # Recalculate every as-of period supported by four complete quarters.
        period_sets = []
        for label in ("Income statement", "Balance sheet", "Cash flow"):
            frame = statements.get(label)
            dates = set()
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                for col in frame.columns:
                    stamp = pd.to_datetime(col, errors="coerce")
                    if not pd.isna(stamp):
                        dates.add(pd.Timestamp(stamp).normalize())
            period_sets.append(dates)
        common_periods = sorted(set.intersection(*period_sets)) if all(period_sets) else []
        for period_end in common_periods[3:]:
            as_of_bundle = {
                label: _risk_frame_as_of(statements.get(label), period_end)
                for label in ("Income statement", "Balance sheet", "Cash flow")
            }
            ttm_bundle, ttm_meta = build_ttm_statement_bundle(as_of_bundle)
            if not ttm_meta.get("complete"):
                continue
            stock_prices_asof = _risk_price_as_of(historical_prices, period_end)
            benchmark_asof = _risk_price_as_of(benchmark_prices, period_end)
            if stock_prices_asof.empty or "Close" not in stock_prices_asof:
                continue
            close_values = pd.to_numeric(stock_prices_asof["Close"], errors="coerce").dropna()
            if close_values.empty:
                continue
            asof_fundamentals = build_stock_risk_fundamentals(
                {"sector": sector}, ttm_bundle, market_price=float(close_values.iloc[-1]),
            )
            asof_fundamentals["sector"] = sector
            if isinstance(shareholding_history, pd.DataFrame) and not shareholding_history.empty:
                history = shareholding_history.copy()
                history["as_on"] = pd.to_datetime(history["as_on"], errors="coerce")
                eligible = history.loc[history["as_on"].notna() & (history["as_on"].dt.normalize() <= period_end)]
                if not eligible.empty:
                    latest_holding = eligible.sort_values("as_on").iloc[-1]
                    pledge = safe_num(latest_holding.get("promoter_pledged_pct"))
                    if np.isfinite(pledge) and 0 <= pledge <= 100:
                        asof_fundamentals["promoter_pledging_pct"] = pledge
            historic_result = ml_model.calculate_stock_risk(
                asof_fundamentals,
                historical_prices=stock_prices_asof,
                benchmark_prices=benchmark_asof,
                sector=sector,
            )
            rows_to_store.append((
                str(period_end.date()),
                asof_fundamentals,
                historic_result,
                {
                    "source": "NSE public filings / Yahoo fallback as selected",
                    "reporting_basis": next((str(frame.attrs.get("reporting_basis")) for frame in statements.values() if frame.attrs.get("reporting_basis")), metadata.get("reporting_basis", "unavailable")),
                    "frequency": "TTM from four consecutive quarterly filings",
                    "period_end": str(period_end.date()),
                    "quarters_used": ttm_meta.get("quarters_used", []),
                    "restated_on_refresh": True,
                },
            ))

        # The latest card also contains current provider quote fallbacks. Upsert it last for the latest
        # reporting period; historical periods above remain strictly point-in-time.
        current_period = str(metadata.get("period_end") or "").strip()
        if current_period:
            rows_to_store.append((current_period, fundamentals, risk_result, metadata))

        filing_records = metadata.get("filing_records", []) if isinstance(metadata, dict) else []
        with db_connection() as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS stock_risk_filing_audit (
                    symbol TEXT NOT NULL,
                    period_end TEXT NOT NULL,
                    filing_date TEXT NOT NULL DEFAULT '',
                    reporting_basis TEXT NOT NULL DEFAULT '',
                    frequency TEXT NOT NULL DEFAULT '',
                    record_id TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT '',
                    source_hash TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL,
                    filing_json TEXT NOT NULL,
                    PRIMARY KEY(symbol, period_end, filing_date, record_id, source_hash)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS stock_risk_assessment_history (
                    symbol TEXT NOT NULL,
                    period_end TEXT NOT NULL,
                    computed_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    assessment_status TEXT NOT NULL,
                    coverage_pct REAL,
                    risk_score_10 REAL,
                    provisional_score_10 REAL,
                    input_hash TEXT NOT NULL,
                    fundamentals_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    source_metadata_json TEXT NOT NULL,
                    PRIMARY KEY(symbol, period_end)
                )
            """)
            for record in filing_records if isinstance(filing_records, list) else []:
                if not isinstance(record, dict):
                    continue
                payload = _risk_json_safe(record)
                serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                source_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
                con.execute("""
                    INSERT OR IGNORE INTO stock_risk_filing_audit
                    (symbol, period_end, filing_date, reporting_basis, frequency, record_id, source_url, source_hash, retrieved_at, filing_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?)
                """, (
                    symbol_key, str(record.get("period_end") or ""), str(record.get("filing_date") or ""),
                    str(record.get("basis") or metadata.get("reporting_basis") or ""),
                    str(record.get("frequency") or metadata.get("frequency") or ""),
                    str(record.get("record_id") or ""), str(record.get("source_url") or ""),
                    source_hash, now, serialized,
                ))
            for period_end, input_values, output_result, source_meta in rows_to_store:
                clean_inputs = _risk_json_safe(input_values)
                clean_result = _risk_json_safe(output_result)
                clean_meta = _risk_json_safe(source_meta)
                inputs_json = json.dumps(clean_inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                result_json = json.dumps(clean_result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                meta_json = json.dumps(clean_meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                input_hash = hashlib.sha256((inputs_json + meta_json).encode("utf-8")).hexdigest()
                con.execute("""
                    INSERT INTO stock_risk_assessment_history
                    (symbol, period_end, computed_at, model_version, assessment_status, coverage_pct,
                     risk_score_10, provisional_score_10, input_hash, fundamentals_json, result_json, source_metadata_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(symbol, period_end) DO UPDATE SET
                        computed_at=excluded.computed_at,
                        model_version=excluded.model_version,
                        assessment_status=excluded.assessment_status,
                        coverage_pct=excluded.coverage_pct,
                        risk_score_10=excluded.risk_score_10,
                        provisional_score_10=excluded.provisional_score_10,
                        input_hash=excluded.input_hash,
                        fundamentals_json=excluded.fundamentals_json,
                        result_json=excluded.result_json,
                        source_metadata_json=excluded.source_metadata_json
                """, (
                    symbol_key, period_end, now, str(output_result.get("model_version", ml_model.RISK_MODEL_VERSION)),
                    str(output_result.get("assessment_status", "INSUFFICIENT_DATA")),
                    safe_num(output_result.get("coverage_pct")),
                    safe_num(output_result.get("risk_score_10")),
                    safe_num(output_result.get("provisional_score_10")),
                    input_hash, inputs_json, result_json, meta_json,
                ))
    except Exception as exc:
        # The research page must remain usable if an older deployed database
        # connection cannot create the optional audit tables.
        warnings.warn(f"Risk history persistence skipped: {type(exc).__name__}: {exc}")


def _render_risk_history(symbol: str) -> None:
    """Show the restated historical quarterly risk series saved on refresh."""
    try:
        with db_connection() as con:
            rows = con.execute(
                "SELECT period_end, assessment_status, coverage_pct, risk_score_10, provisional_score_10, computed_at "
                "FROM stock_risk_assessment_history WHERE symbol=? ORDER BY period_end DESC LIMIT 12",
                (str(symbol or "").upper().strip(),),
            ).fetchall()
        if rows:
            frame = pd.DataFrame([dict(row) for row in rows])
            frame = frame.rename(columns={
                "period_end": "Period ended", "assessment_status": "Assessment",
                "coverage_pct": "Coverage %", "risk_score_10": "Official score / 10",
                "provisional_score_10": "Provisional score / 10", "computed_at": "Last recalculated",
            })
            sv_dataframe(frame, hide_index=True, width="stretch")
        else:
            st.caption("Historical scores will appear after quarterly filings have been collected.")
    except Exception as exc:
        st.caption(f"Risk history is not available in this database deployment ({type(exc).__name__}).")


def _risk_value_display(metric: str, value: Any) -> str:
    number = safe_num(value)
    if not np.isfinite(number):
        return "—"
    if metric in {"revenue_growth", "roe", "roce", "ebitda_margin", "eps_growth", "max_drawdown", "promoter_pledging_pct"}:
        shown = number * 100.0 if abs(number) <= 1 else number
        return f"{shown:.2f}%"
    if metric in {"operating_cash_flow", "free_cash_flow"}:
        return f"{number:,.2f} (provider units)"
    if metric == "beta":
        return f"{number:.2f}×"
    return f"{number:,.2f}"


def render_fundamental_risk_assessment(
    symbol: str,
    historical_prices: pd.DataFrame,
    benchmark_prices: pd.DataFrame | None = None,
    info: dict[str, Any] | None = None,
    key_prefix: str = "risk",
    *,
    show_card: bool = True,
    show_details: bool = True,
    include_manual_verification: bool = True,
) -> dict[str, Any] | None:
    """Render the risk card and/or its detailed 14-parameter evidence."""
    if not symbol:
        return None
    # The risk pipeline is free-source only: use Yahoo's public info fields as
    # secondary fallbacks, never any optional authenticated/paid partner fields.
    company_info = dict(_get_secondary_company_fundamentals(symbol) or {})
    if not company_info and isinstance(info, dict):
        # If Yahoo is temporarily unavailable, retain only identity/classification
        # fields from the caller. Numeric risk inputs remain missing rather than
        # silently importing the optional partner payload.
        for field in ("longName", "shortName", "sector", "industry"):
            if info.get(field) not in (None, ""):
                company_info[field] = info[field]
    statements, risk_data_metadata, quarterly_history = get_risk_statement_bundle(symbol)
    market_price = np.nan
    try:
        if historical_prices is not None and not historical_prices.empty:
            market_price = safe_num(pd.to_numeric(historical_prices["Close"], errors="coerce").dropna().iloc[-1])
    except Exception:
        market_price = np.nan
    if not np.isfinite(market_price):
        market_price = _risk_first_info_value(company_info, "currentPrice", "regularMarketPrice", "lastPrice")
    fundamentals = build_stock_risk_fundamentals(company_info, statements, market_price=market_price)

    # NSE shareholding XBRL is the official automatic source for promoter pledge.
    # Only a recent, explicitly disclosed value is scored; a missing tag is not zero.
    shareholding_history = pd.DataFrame()
    try:
        shareholding_history, _shareholding_status = fetch_shareholding_history(symbol)
        if isinstance(shareholding_history, pd.DataFrame) and not shareholding_history.empty:
            latest_holding = shareholding_history.sort_values("as_on").iloc[-1]
            pledge_value = safe_num(latest_holding.get("promoter_pledged_pct"))
            pledge_age = (pd.Timestamp.now().normalize() - pd.Timestamp(latest_holding.get("as_on")).normalize()).days
            if np.isfinite(pledge_value) and 0 <= pledge_value <= 100 and 0 <= pledge_age <= 120:
                fundamentals["promoter_pledging_pct"] = pledge_value
                fundamentals["_promoter_pledge_source"] = "NSE shareholding-pattern XBRL"
                fundamentals["_promoter_pledge_as_on"] = str(pd.Timestamp(latest_holding.get("as_on")).date())
    except Exception:
        pass

    fundamentals["_risk_data_metadata"] = risk_data_metadata
    benchmark = benchmark_prices if isinstance(benchmark_prices, pd.DataFrame) else pd.DataFrame()
    try:
        result = ml_model.calculate_stock_risk(
            fundamentals,
            historical_prices=historical_prices,
            benchmark_prices=benchmark,
            sector=str(fundamentals.get("sector") or ""),
        )
    except Exception as exc:
        st.warning(f"Fundamental risk scoring could not be completed: {exc}")
        return None

    _persist_risk_history(
        symbol, result, fundamentals, risk_data_metadata, quarterly_history,
        historical_prices if isinstance(historical_prices, pd.DataFrame) else pd.DataFrame(),
        benchmark, shareholding_history, str(fundamentals.get("sector") or company_info.get("sector") or ""),
    )

    if show_card:
        company_name = str(company_info.get("longName") or company_info.get("shortName") or symbol)
        # Render directly in the Streamlit page instead of a full-width iframe.
        # This keeps the card aligned with the 560px recommendation panel and
        # avoids iframe clipping / oversized background hosts.
        risk_card = ml_model.render_risk_card_markup(result, stock_name=company_name, ticker=symbol)
        st.markdown(risk_card, unsafe_allow_html=True)
        if result.get("assessment_status") != "ASSESSED":
            missing_inputs = result.get("missing_metrics", [])
            missing_note = (
                " Missing or unverified inputs: " + ", ".join(missing_inputs) + "."
                if missing_inputs else ""
            )
            st.warning(
                f"Official risk classification withheld: data coverage is below the "
                f"{result.get('minimum_coverage_pct', 70):.0f}% minimum. "
                "Review the inputs below rather than interpreting a provisional score as a confirmed assessment."
                + missing_note
            )

    if show_details:
        with st.expander("14-parameter risk breakdown", expanded=False):
            metric_rows = []
            for metric, details in result.get("metric_scores", {}).items():
                state = details.get("status", "missing_or_invalid")
                state_label = {
                    "scored": "Scored",
                    "missing_or_invalid": "Missing / not supplied",
                    "not_applicable_for_financial_sector": "Not applicable for financial sector",
                }.get(state, state)
                metric_rows.append({
                    "Parameter": details.get("label", metric),
                    "Observed value": _risk_value_display(metric, details.get("value")),
                    "Risk points / 100": details.get("risk_score") if details.get("risk_score") is not None else "—",
                    "Weight (%)": details.get("weight"),
                    "Data status": state_label,
                })
            if metric_rows:
                sv_dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")

            category_scores = result.get("category_scores", {})
            if category_scores:
                st.markdown("**Category scores · higher means more risk**")
                category_frame = pd.DataFrame([
                    {"Category": name, "Risk points / 100": value}
                    for name, value in category_scores.items()
                ]).sort_values("Risk points / 100", ascending=False)
                sv_dataframe(category_frame, hide_index=True, width="stretch")

            contributors = result.get("top_risk_contributors", [])
            if contributors:
                st.markdown("**Largest weighted risk contributors**")
                contributor_frame = pd.DataFrame([
                    {
                        "Parameter": item.get("label"),
                        "Metric risk / 100": item.get("risk_score"),
                        "Weight (%)": item.get("weight"),
                        "Weighted contribution": item.get("weighted_risk_points"),
                    }
                    for item in contributors
                ])
                sv_dataframe(contributor_frame, hide_index=True, width="stretch")
            missing = result.get("missing_metrics", [])
            if missing:
                st.caption("Not supplied by current feeds: " + ", ".join(missing))
            excluded = result.get("sector_excluded_metrics", [])
            if excluded:
                st.caption("Sector-adjusted exclusions: " + ", ".join(excluded))
            with st.expander("Historical risk scores · automatically restated after filing revisions", expanded=False):
                _render_risk_history(symbol)

    return result


def render_fixed_long_term_scenario_cards(
    scenarios: dict[int, dict[str, float]],
    spot: float,
    years: tuple[int, ...] = (3, 5),
) -> None:
    """Render fixed 320x236px scenario cards in a horizontal scroll strip."""
    cards: list[str] = []
    case_colors = {"Bear": C["red"], "Base": C["blue"], "Bull": C["green"]}
    for horizon_years in years:
        case_values = scenarios.get(horizon_years, {})
        rows: list[str] = []
        for case in ("Bear", "Base", "Bull"):
            if case not in case_values:
                continue
            cagr_value = safe_num(case_values[case])
            projected_price = spot * ((1 + cagr_value) ** horizon_years) if np.isfinite(spot) and np.isfinite(cagr_value) else np.nan
            color = case_colors[case]
            rows.append(
                "<div class='sv-fixed-scenario-row'>"
                f"<span style='color:{color};font-weight:800'>{case}</span>"
                "<span style='text-align:right'>"
                f"<b style='color:{C['text']}'>{pct(cagr_value, False)} CAGR</b><br>"
                f"<span style='font-size:12px;color:{C['muted']}'>{inr(projected_price)}</span>"
                "</span></div>"
            )
        cards.append(
            "<section class='sv-fixed-scenario-card'>"
            f"<div class='sv-fixed-scenario-card-title'>{horizon_years}-YEAR SCENARIO</div>"
            + "".join(rows)
            + "</section>"
        )
    if cards:
        st.markdown("<div class='sv-fixed-scenario-strip'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


# 09. COMPANY RESEARCH / TAB RENDERERS --------------------------------------

def render_donut(
    data: pd.DataFrame,
    title: str,
    centre_label: str,
    key_name: str,
    animation_epoch: int = 0,
    funding_by_category: dict[str, float] | None = None,
    value_format: str = "currency",
):
    """Render a browser-side interactive SVG donut without Streamlit reruns.

    The chart supports category focus/pop-out, dimming, hover tooltips, legend
    include/exclude, reset, a centre total, focused-category metrics, optional
    funding metrics and a sortable breakdown table. ``value_format='percent'``
    is used by shareholding analysis; the default remains suitable for rupee
    portfolio allocation charts.
    """
    st.subheader(title)
    if data is None or data.empty:
        st.info("No allocation data is available for this chart.")
        if funding_by_category is not None:
            st.metric("Funds Required to Reach Target", "₹0.00")
        return

    chart_data = data.copy().reset_index(drop=True)
    if not {"Category", "Value"}.issubset(chart_data.columns):
        st.info("The donut chart needs Category and Value columns.")
        return
    chart_data["Category"] = chart_data["Category"].astype(str).str.strip()
    chart_data["Value"] = pd.to_numeric(chart_data["Value"], errors="coerce")
    chart_data = chart_data.dropna(subset=["Category", "Value"])
    finite_values = np.isfinite(chart_data["Value"].to_numpy(dtype=float))
    chart_data = chart_data.loc[finite_values]
    chart_data = chart_data[(chart_data["Category"] != "") & (chart_data["Value"] > 0)]
    chart_data = chart_data.groupby("Category", as_index=False, sort=False)["Value"].sum()
    chart_data = chart_data.reset_index(drop=True)
    if chart_data.empty:
        st.info("No positive allocation values are available.")
        if funding_by_category is not None:
            st.metric("Funds Required to Reach Target", "₹0.00")
        return

    donut_colors = [C["blue"], C["gold"], C["green"], C["purple"], C["red"], C["accent"], "#53B8D8", "#D28BC6"]
    items = [{
        "label": str(row["Category"]),
        "value": float(row["Value"]),
        "color": donut_colors[index % len(donut_colors)],
    } for index, row in chart_data.iterrows()]

    funding_payload = None
    if funding_by_category is not None:
        funding_payload = {}
        for label, value in funding_by_category.items():
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                numeric_value = 0.0
            funding_payload[str(label)] = numeric_value if np.isfinite(numeric_value) else 0.0

    last_animated_epoch_key = f"{key_name}_last_animated_epoch"
    last_animated_epoch = st.session_state.get(last_animated_epoch_key)
    should_animate = last_animated_epoch != animation_epoch
    if should_animate:
        st.session_state[last_animated_epoch_key] = animation_epoch

    dashboard_theme = {
        "background": C["bg"],
        "panel": C["surface"],
        "text": C["text"],
        "muted": C["muted"],
        "grid": C["border"],
        "raisedPanel": C["surface2"],
        "headerPanel": C["surface2"],
        "type": "dark" if DARK else "light",
    }
    payload = {
        "items": items,
        "title": str(title),
        "centreLabel": str(centre_label),
        "storageKey": str(key_name),
        "animateOnMount": bool(should_animate),
        "fundingByCategory": funding_payload,
        "valueFormat": "percent" if value_format == "percent" else "currency",
        "theme": dashboard_theme,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload_json = (payload_json.replace("<", "\\u003c").replace(">", "\\u003e")
                    .replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))

    html_doc = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;--bg:#090D14;--panel:#141C28;--text:#E9EFF7;--muted:#91A0B4;--grid:#2C394B;--gold:#E6B85F;--raised:#1B2736;--header:#1B2736}
*{box-sizing:border-box}html,body{margin:0;padding:0;width:100%;background:var(--bg);color:var(--text);font:13px/1.45 Manrope,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.root{width:100%;padding:3px 4px 12px}.summary{color:var(--muted);margin:0 0 3px}.stage{position:relative;width:100%;min-height:360px}.chart{display:block;width:100%;max-width:540px;height:370px;margin:0 auto;overflow:visible}
.slice{cursor:pointer;outline:none;transition:opacity .15s ease,filter .15s ease}.slice:hover{filter:drop-shadow(0 2px 8px rgba(0,0,0,.4))}.slice:focus-visible{stroke:var(--text)!important;stroke-width:4px!important}
.centre-label{fill:var(--muted);font-size:14px;text-anchor:middle}.centre-total{fill:var(--text);font-size:21px;font-weight:700;text-anchor:middle}.tooltip{display:none;position:absolute;z-index:20;pointer-events:none;min-width:175px;max-width:min(280px,82vw);padding:10px 12px;border:1px solid var(--grid);border-radius:8px;background:var(--panel);color:var(--text);box-shadow:0 8px 24px rgba(0,0,0,.35);font-size:12px}
.tooltip-title{font-weight:700;margin-bottom:5px;overflow-wrap:anywhere}.tooltip-category{display:flex;align-items:center;gap:7px;margin-bottom:4px}.tooltip-dot{width:9px;height:9px;border-radius:50%;flex:0 0 9px}.focus-panel{display:none;grid-template-columns:1.5fr 1fr 1fr;gap:10px;padding:13px 14px;margin:0 0 12px;border:1px solid var(--grid);border-radius:10px;background:var(--panel)}
.focus-item{min-width:0}.focus-heading{color:var(--gold);font-size:11px;font-weight:700;margin-bottom:4px}.focus-value{font-size:15px;font-weight:650;overflow-wrap:anywhere}.button{border:1px solid var(--grid);border-radius:7px;color:var(--text);background:var(--raised);padding:7px 11px;font-size:12px;cursor:pointer;margin:0 0 10px}.button:hover{border-color:var(--muted)}.hint{color:var(--muted);font-size:12px;margin:0 0 12px}
.section-title{font-size:14px;font-weight:700;margin:5px 0 8px}.legend{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px 8px;margin-bottom:10px}.legend-button{display:flex;align-items:center;gap:8px;min-width:0;width:100%;padding:6px 5px;border:0;border-radius:6px;color:var(--text);background:transparent;text-align:left;cursor:pointer;font:inherit;font-size:12px}.legend-button:hover,.legend-button:focus-visible{background:var(--raised);outline:none}.legend-dot{width:6px;height:2.6em;border-radius:6px;flex:0 0 6px}.legend-label{min-width:0;overflow-wrap:anywhere}.legend-button.excluded .legend-dot{opacity:.3}.legend-button.excluded .legend-label{opacity:.45;text-decoration:line-through}
.funding{display:none;border:1px solid var(--grid);border-radius:9px;background:var(--panel);padding:10px 12px;margin:10px 0 14px}.funding-title{color:var(--muted);font-size:12px}.funding-value{font-size:18px;font-weight:700;margin-top:3px}.table-shell{max-height:300px;overflow:auto;border:1px solid var(--grid);border-radius:8px}table{width:100%;border-collapse:collapse;font-size:12px}thead{position:sticky;top:0;z-index:2;background:var(--header)}th{font-weight:700;text-align:left;padding:9px 10px;border-bottom:1px solid var(--grid)}th[data-sort]{cursor:pointer;user-select:none}th[data-sort]:hover{background:var(--raised)}td{padding:8px 10px;border-bottom:1px solid var(--grid);line-height:1.35}tbody tr:last-child td{border-bottom:0}tbody tr.focused{background:rgba(230,184,95,.1)}th.numeric,td.numeric{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}.empty{color:var(--muted);text-align:center;padding:16px}
@keyframes reveal{from{opacity:.1;transform:scale(.94)}to{opacity:1;transform:scale(1)}}.chart.reveal{animation:reveal .8s cubic-bezier(.2,.75,.25,1) both;transform-origin:center}
@media(max-width:600px){.stage{min-height:300px}.chart{height:315px}.legend{grid-template-columns:repeat(2,minmax(0,1fr))}.focus-panel{grid-template-columns:1fr 1fr}.focus-item:first-child{grid-column:1/-1}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style></head><body><div class="root">
<p class="summary" id="summary"></p><div class="stage" id="stage"><svg class="chart" id="chart" viewBox="0 0 520 370" role="img" aria-label="Interactive allocation donut chart" xmlns="http://www.w3.org/2000/svg"></svg><div class="tooltip" id="tooltip" role="status" aria-live="polite"></div></div>
<div class="focus-panel" id="focus-panel"><div class="focus-item"><div class="focus-heading">Focused category</div><div class="focus-value" id="focus-category"></div></div><div class="focus-item"><div class="focus-heading" id="value-heading">Value</div><div class="focus-value" id="focus-value"></div></div><div class="focus-item"><div class="focus-heading">Allocation</div><div class="focus-value" id="focus-allocation"></div></div></div>
<button class="button" id="clear-focus" type="button" style="display:none">Clear slice focus</button><p class="hint" id="hint">Select a slice to focus it. Click legend items to include or exclude categories.</p>
<div class="section-title">Categories</div><div class="legend" id="legend"></div><button class="button" id="reset" type="button" style="display:none">Reset selection</button>
<div class="funding" id="funding"><div class="funding-title">Funds Required to Reach Target</div><div class="funding-value" id="funding-value"></div></div>
<div class="section-title">Allocation Breakdown</div><div class="table-shell"><table><thead><tr><th data-sort="category" tabindex="0" role="button">Category ↕</th><th data-sort="value" tabindex="0" role="button" class="numeric" id="value-column">Value (₹) ↕</th><th data-sort="allocation" tabindex="0" role="button" class="numeric">Allocation (%) ↕</th></tr></thead><tbody id="breakdown"></tbody></table></div>
</div><script>(()=>{"use strict";const DATA=__PAYLOAD__;
const root=document.documentElement,theme=DATA.theme||{};for(const [k,v] of Object.entries({"--bg":theme.background,"--panel":theme.panel,"--text":theme.text,"--muted":theme.muted,"--grid":theme.grid,"--raised":theme.raisedPanel,"--header":theme.headerPanel,"--gold":"#E6B85F"})){if(v)root.style.setProperty(k,v)}root.style.colorScheme=theme.type||"dark";
const NS="http://www.w3.org/2000/svg",items=Array.isArray(DATA.items)?DATA.items:[],byLabel=new Map(items.map(x=>[x.label,x])),fmtMoney=v=>new Intl.NumberFormat("en-IN",{minimumFractionDigits:2,maximumFractionDigits:2}).format(Number(v)||0),fmtWhole=v=>new Intl.NumberFormat("en-IN",{maximumFractionDigits:0}).format(Number(v)||0),isPct=DATA.valueFormat==="percent",valueText=v=>isPct?`${(Number(v)||0).toFixed(2)}%`:`₹${fmtMoney(v)}`,pctText=v=>`${(Number(v)||0).toFixed(2)}%`,el=id=>document.getElementById(id),svg=el("chart"),stage=el("stage"),tip=el("tooltip");let excluded=[],focused=null,sortBy=null,sortDir=1,rendered=false;
const storeKey=`stockvision_donut_state:${DATA.storageKey}`;try{const saved=JSON.parse(sessionStorage.getItem(storeKey)||"{}");if(Array.isArray(saved.excluded))excluded=saved.excluded.filter(x=>byLabel.has(x));if(typeof saved.focused==="string"&&byLabel.has(saved.focused))focused=saved.focused}catch(e){}excluded=[...new Set(excluded)];if(excluded.includes(focused))focused=null;
const save=()=>{try{sessionStorage.setItem(storeKey,JSON.stringify({excluded,focused}))}catch(e){}};const included=()=>items.filter(x=>!excluded.includes(x.label));const total=rows=>rows.reduce((s,x)=>s+Number(x.value||0),0);const node=(tag,attrs={})=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,String(v)));return n};
function hideTip(){tip.style.display="none"}function positionTip(e){if(tip.style.display==="none")return;const r=stage.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,w=tip.offsetWidth||190,h=tip.offsetHeight||80;tip.style.left=`${Math.max(4,Math.min(x+13,r.width-w-4))}px`;tip.style.top=`${Math.max(4,Math.min(y+12,r.height-h-4))}px`}
function showTip(item,allocation,e){tip.replaceChildren();const title=document.createElement("div");title.className="tooltip-title";title.textContent=DATA.title;const cat=document.createElement("div");cat.className="tooltip-category";const dot=document.createElement("span");dot.className="tooltip-dot";dot.style.backgroundColor=item.color;const name=document.createElement("span");name.textContent=item.label;cat.append(dot,name);const v=document.createElement("div");v.textContent=`Value: ${valueText(item.value)}`;const a=document.createElement("div");a.textContent=`Allocation: ${pctText(allocation)}`;tip.append(title,cat,v,a);tip.style.display="block";positionTip(e)}
function attach(path,item,allocation){path.addEventListener("click",()=>{focused=focused===item.label?null:item.label;save();update()});path.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();focused=focused===item.label?null:item.label;save();update()}});path.addEventListener("pointerenter",e=>showTip(item,allocation,e));path.addEventListener("pointermove",positionTip);path.addEventListener("pointerleave",hideTip)}
function chart(rows,sum){svg.replaceChildren();const cx=260,cy=164,outer=132,inner=86;if(DATA.animateOnMount&&!rendered)svg.classList.add("reveal");if(!rows.length||sum<=0){const t=node("text",{x:cx,y:cy+5,fill:"var(--muted)","text-anchor":"middle"});t.textContent="No categories included";svg.append(t)}else if(rows.length===1){const item=rows[0],active=focused===item.label,dim=focused!==null&&!active;const c=node("circle",{cx,cy,r:(outer+inner)/2,fill:"none",stroke:item.color,"stroke-width":outer-inner,opacity:dim?.22:1,class:"slice",tabindex:0,role:"button","aria-label":`${item.label}, ${valueText(item.value)}, allocation 100%`});if(active)c.setAttribute("transform",`translate(0,-14)`);attach(c,item,100);svg.append(c)}else{let angle=-90;rows.forEach(item=>{const sweep=360*Number(item.value)/sum,start=angle,end=angle+sweep,mid=(start+end)/2*Math.PI/180,active=focused===item.label,dim=focused!==null&&!active,off=active?14:0,dx=Math.cos(mid)*off,dy=Math.sin(mid)*off,pt=(r,d)=>({x:cx+dx+r*Math.cos(d*Math.PI/180),y:cy+dy+r*Math.sin(d*Math.PI/180)}),p1=pt(outer,start),p2=pt(outer,end),p3=pt(inner,end),p4=pt(inner,start),large=sweep>180?1:0,d=`M ${p1.x} ${p1.y} A ${outer} ${outer} 0 ${large} 1 ${p2.x} ${p2.y} L ${p3.x} ${p3.y} A ${inner} ${inner} 0 ${large} 0 ${p4.x} ${p4.y} Z`,path=node("path",{d,fill:item.color,stroke:"var(--bg)","stroke-width":active?3:2.5,opacity:dim?.22:1,class:"slice",tabindex:0,role:"button","aria-label":`${item.label}, ${valueText(item.value)}, allocation ${pctText(item.value/sum*100)}`});if(active){path.setAttribute("stroke","var(--text)");path.setAttribute("stroke-width","3")}attach(path,item,item.value/sum*100);svg.append(path);angle=end})}const label=node("text",{x:cx,y:cy-5,class:"centre-label"});label.textContent=DATA.centreLabel;const value=node("text",{x:cx,y:cy+25,class:"centre-total"});value.textContent=isPct?`${sum.toFixed(2)}%`:`₹${fmtWhole(sum)}`;if(value.textContent.length>13)value.setAttribute("font-size","16");svg.append(label,value);rendered=true}
function renderFocus(rows,sum){const item=focused?byLabel.get(focused):null;if(!item||excluded.includes(focused)||sum<=0){focused=null;el("focus-panel").style.display="none";el("clear-focus").style.display="none";el("hint").style.display="block";return}el("focus-panel").style.display="grid";el("clear-focus").style.display="inline-block";el("hint").style.display="none";el("focus-category").textContent=item.label;el("focus-value").textContent=valueText(item.value);el("focus-allocation").textContent=pctText(item.value/sum*100)}
function renderLegend(){const box=el("legend");box.replaceChildren();items.forEach(item=>{const off=excluded.includes(item.label),b=document.createElement("button");b.type="button";b.className=`legend-button${off?" excluded":""}`;b.setAttribute("aria-pressed",String(!off));b.title=off?`Restore ${item.label}`:`Exclude ${item.label}`;const dot=document.createElement("span");dot.className="legend-dot";dot.style.backgroundColor=item.color;const label=document.createElement("span");label.className="legend-label";label.textContent=item.label;b.append(dot,label);b.addEventListener("click",()=>{if(off)excluded=excluded.filter(x=>x!==item.label);else{excluded.push(item.label);if(focused===item.label)focused=null}save();update()});box.append(b)});el("reset").style.display=excluded.length?"inline-block":"none"}
function renderTable(rows,sum){const body=el("breakdown");body.replaceChildren();document.querySelectorAll("th[data-sort]").forEach(h=>{const active=h.dataset.sort===sortBy,base=h.dataset.sort==="category"?"Category":h.dataset.sort==="value"?(isPct?"Value (%)":"Value (₹)"):"Allocation (%)";h.textContent=active?`${base} ${sortDir===1?"▲":"▼"}`:`${base} ↕`});if(!rows.length||sum<=0){const tr=document.createElement("tr"),td=document.createElement("td");td.colSpan=3;td.className="empty";td.textContent="All categories are excluded. Restore a category above to see the breakdown.";tr.append(td);body.append(tr);return}let sorted=[...rows];if(sortBy==="category")sorted.sort((a,b)=>a.label.localeCompare(b.label)*sortDir);else if(sortBy==="value")sorted.sort((a,b)=>(a.value-b.value)*sortDir);else if(sortBy==="allocation")sorted.sort((a,b)=>(a.value/sum-b.value/sum)*sortDir);sorted.forEach(item=>{const tr=document.createElement("tr");if(focused===item.label)tr.className="focused";const c=document.createElement("td"),v=document.createElement("td"),a=document.createElement("td");c.textContent=item.label;v.className="numeric";v.textContent=valueText(item.value);a.className="numeric";a.textContent=pctText(item.value/sum*100);tr.append(c,v,a);body.append(tr)})}
function renderFunding(rows){if(DATA.fundingByCategory===null)return;const amount=rows.reduce((s,x)=>s+(Number(DATA.fundingByCategory[x.label])||0),0);el("funding").style.display="block";el("funding-value").textContent=`₹${fmtMoney(amount)}`}
function update(){const rows=included(),sum=total(rows);el("summary").textContent=`Included: ${rows.length} of ${items.length} categories · Included value: ${valueText(sum)}`;chart(rows,sum);renderFocus(rows,sum);renderLegend();renderTable(rows,sum);renderFunding(rows)}
function sort(key){if(sortBy===key)sortDir*=-1;else{sortBy=key;sortDir=1}const rows=included();renderTable(rows,total(rows))}document.querySelectorAll("th[data-sort]").forEach(h=>{h.addEventListener("click",()=>sort(h.dataset.sort));h.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();sort(h.dataset.sort)}})});el("clear-focus").addEventListener("click",()=>{focused=null;save();update()});el("reset").addEventListener("click",()=>{excluded=[];focused=null;save();update()});stage.addEventListener("pointerleave",hideTip);update();})();</script></body></html>"""
    html_doc = html_doc.replace("__PAYLOAD__", payload_json)
    iframe_height = max(760, 650 + ((len(items) + 2) // 3) * 38)
    components.html(html_doc, height=iframe_height, scrolling=True)


def _shareholding_quarter_label(value: Any) -> str:
    """Return an Indian fiscal-quarter label for a reporting date."""
    stamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(stamp):
        return str(value)
    month = int(stamp.month)
    if month in (4, 5, 6):
        quarter, fy_end = "Q1", stamp.year + 1
    elif month in (7, 8, 9):
        quarter, fy_end = "Q2", stamp.year + 1
    elif month in (10, 11, 12):
        quarter, fy_end = "Q3", stamp.year + 1
    else:
        quarter, fy_end = "Q4", stamp.year
    return f"{quarter} FY{str(fy_end)[-2:]}"


def _shareholding_trend_summary(series: pd.Series, dates: pd.Series, label: str) -> str:
    """Return a compact comparison of the first and latest filed percentages."""
    values = pd.to_numeric(series, errors="coerce")
    valid = pd.DataFrame({"date": pd.to_datetime(dates, errors="coerce"), "value": values}).dropna()
    if valid.empty:
        return "No reported quarterly values"
    valid = valid.sort_values("date")
    first, last = valid.iloc[0], valid.iloc[-1]
    if len(valid) == 1:
        return f"{label}: {first['value']:.2f}% · {_shareholding_quarter_label(first['date'])}"
    change = float(last["value"] - first["value"])
    return f"{label}: {first['value']:.2f}% → {last['value']:.2f}% ({change:+.2f} pp)"


def render_research_shareholding(symbol: str) -> None:
    """Render detailed shareholding analysis from NSE quarterly filings."""
    st.markdown("### Shareholding analysis")
    clean_symbol = str(symbol or "").upper().replace(".NS", "").replace(".BO", "")
    filing_page = (
        "https://www.nseindia.in/companies-listing/corporate-filings-shareholding-pattern?"
        + urlencode({"symbol": clean_symbol, "tabIndex": "equity"})
    )

    def render_shareholding_footer() -> None:
        """Keep NSE actions at the bottom of the Shareholding section."""
        st.divider()
        action_col, source_col = st.columns([1.15, 3.0], vertical_alignment="center")
        with action_col:
            refresh_clicked = st.button(
                "↻ Refresh NSE data",
                key=f"sv_shareholding_refresh_{_slug(clean_symbol)}",
                width="stretch",
            )
        with source_col:
            st.markdown(f"[Open official NSE shareholding filings ↗]({filing_page})")
        if refresh_clicked:
            # The action is now at the end of the section. Clear the cache and
            # immediately rerun so the fetch at the top uses fresh exchange data.
            fetch_shareholding_history.clear()
            st.rerun()

    with st.spinner("Loading quarterly shareholding filings from NSE…"):
        history, status = fetch_shareholding_history(clean_symbol)

    if history.empty:
        st.warning(status)
        st.caption("No substitute or estimated ownership percentages or named shareholders are displayed.")
        render_shareholding_footer()
        return

    latest = history.iloc[0]
    previous = history.iloc[1] if len(history) > 1 else None

    def _percent_text(value: Any) -> str:
        number = safe_num(value)
        return f"{number:.2f}%" if np.isfinite(number) else "—"

    metric_columns = st.columns(4, gap="small")
    metric_items = [
        ("PROMOTER & PROMOTER GROUP", "promoter", "Ownership disclosed in the filing"),
        ("FII / FPI", "fii", "Foreign institutional ownership"),
        ("DII", "dii", "Includes mutual funds"),
        ("MUTUAL FUNDS", "mutual_funds", "Subset of DII; not additive"),
    ]
    for column, (label, field, help_text) in zip(metric_columns, metric_items):
        current_value = safe_num(latest.get(field))
        current_text = _percent_text(current_value)
        delta_value = np.nan
        if previous is not None:
            prior_value = safe_num(previous.get(field))
            if np.isfinite(current_value) and np.isfinite(prior_value):
                delta_value = current_value - prior_value

        if np.isfinite(delta_value):
            if delta_value > 0.005:
                delta_color = C["green"]
                delta_bg = "rgba(67, 201, 156, .12)"
                delta_text = f"↑ +{delta_value:.2f} pp vs last qtr"
            elif delta_value < -0.005:
                delta_color = C["red"]
                delta_bg = "rgba(239, 119, 125, .12)"
                delta_text = f"↓ −{abs(delta_value):.2f} pp vs last qtr"
            else:
                delta_color = C["muted"]
                delta_bg = "rgba(145, 160, 180, .10)"
                delta_text = "→ 0.00 pp vs last qtr"
        else:
            delta_color = C["muted"]
            delta_bg = "rgba(145, 160, 180, .10)"
            delta_text = "Last qtr unavailable"

        metric_html = (
            "<div title='" + html_escape(help_text, quote=True) + "' "
            "style='min-height:108px;padding:13px 14px;border:1px solid " + C["border"] + ";"
            "border-radius:13px;background:" + C["surface"] + ";box-sizing:border-box;'>"
            "<div style='font-size:9px;line-height:1.35;font-weight:800;letter-spacing:.10em;"
            "color:" + C["muted"] + ";min-height:25px;'>" + html_escape(label) + "</div>"
            "<div style='font-family:Manrope,sans-serif;font-size:25px;line-height:1.15;"
            "font-weight:800;letter-spacing:-.035em;color:" + C["text"] + ";margin:3px 0 8px;'>"
            + html_escape(current_text) + "</div>"
            "<div style='display:inline-block;max-width:100%;overflow:hidden;text-overflow:ellipsis;"
            "white-space:nowrap;box-sizing:border-box;padding:3px 7px;border-radius:7px;"
            "font-family:DM Mono,monospace;font-size:10px;line-height:1.35;font-weight:600;"
            "color:" + delta_color + ";background:" + delta_bg + ";'>"
            + html_escape(delta_text) + "</div></div>"
        )
        column.markdown(metric_html, unsafe_allow_html=True)

    as_on_label = pd.Timestamp(latest["as_on"]).strftime("%d %b %Y")
    submission_label = str(latest.get("submission_date") or "").strip()
    st.caption(
        f"Latest reporting date: {as_on_label}"
        + (f" · Submitted: {submission_label}" if submission_label else "")
        + " · Source: NSE corporate shareholding-pattern filings"
    )

    # Named holders are extracted from explicit XBRL shareholder dimensions.
    st.markdown("#### Detailed shareholder holdings")
    holder_records = latest.get("holders", [])
    if isinstance(holder_records, list) and holder_records:
        holder_frame = pd.DataFrame(holder_records)
        required = {"name", "category", "shares", "shares_pct"}
        if required.issubset(holder_frame.columns):
            holder_frame = holder_frame.rename(columns={
                "name": "NAME", "category": "CATEGORY", "shares": "SHARES", "shares_pct": "SHARES %",
            })
            holder_frame["SHARES"] = pd.to_numeric(holder_frame["SHARES"], errors="coerce")
            holder_frame["SHARES %"] = pd.to_numeric(holder_frame["SHARES %"], errors="coerce")
            search_col, category_col = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with search_col:
                holder_search = st.text_input(
                    "Search shareholders", key=f"sv_shareholder_search_{_slug(clean_symbol)}",
                    placeholder="Search company or institution name…",
                ).strip().casefold()
            with category_col:
                categories = ["All categories"] + sorted(holder_frame["CATEGORY"].dropna().astype(str).unique().tolist())
                selected_category = st.selectbox(
                    "Category", categories, key=f"sv_shareholder_category_{_slug(clean_symbol)}",
                )
            if holder_search:
                holder_frame = holder_frame[
                    holder_frame["NAME"].astype(str).str.casefold().str.contains(holder_search, na=False)
                ]
            if selected_category != "All categories":
                holder_frame = holder_frame[holder_frame["CATEGORY"] == selected_category]
            holder_frame = holder_frame.sort_values("SHARES %", ascending=False, na_position="last")
            sv_dataframe(
                holder_frame[["NAME", "CATEGORY", "SHARES", "SHARES %"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "SHARES": st.column_config.NumberColumn("SHARES", format="%,.0f"),
                    "SHARES %": st.column_config.NumberColumn("SHARES %", format="%.2f%%"),
                },
            )
            st.caption("Values are extracted from the latest linked NSE XBRL filing. Sort by a column heading to reorder the rows.")
        # If the filing has no usable named-holder dimensions, leave the section
        # intentionally quiet. Never invent names, categories or share counts.
    # An unavailable named-holder dimension is not rendered as a warning panel.

    promoter = safe_num(latest.get("promoter"))
    fii = safe_num(latest.get("fii"))
    dii = safe_num(latest.get("dii"))
    public = safe_num(latest.get("public"))
    other_public = safe_num(latest.get("other_public"))

    st.markdown("#### Latest ownership mix")
    if all(np.isfinite(value) for value in (promoter, fii, dii, public, other_public)):
        if min(promoter, fii, dii, public, other_public) >= 0 and abs((promoter + public) - 100.0) <= 1.5:
            mix = pd.DataFrame({
                "Category": ["Promoter", "FII / FPI", "DII", "Other public"],
                "Value": [promoter, fii, dii, other_public],
            })
            mix = mix[mix["Value"] > 0]
            render_donut(
                mix,
                title="Shareholding distribution · % of total equity",
                centre_label="Total ownership",
                key_name=f"{_slug(clean_symbol)}_shareholding_mix",
                animation_epoch=int(pd.Timestamp(latest["as_on"]).strftime("%Y%m%d")),
                value_format="percent",
            )
            st.caption("Mutual funds are shown separately in the metric above but are already included within DII.")
        else:
            st.info("The retrieved category totals do not reconcile closely enough for a distribution chart. Raw filed percentages remain available below.")
    else:
        st.info("A complete institutional split was not present in the retrieved filing, so no partial or estimated ownership chart is shown.")

    st.markdown("#### Historical shareholding trends")
    trend = history.sort_values("as_on", ascending=True).copy()
    trend["quarter_label"] = trend["as_on"].map(_shareholding_quarter_label)
    trend_specs = [
        ("promoter", "Historical Promoter Holding (%)", C["blue"]),
        ("fii", "Historical FII / FPI Holding (%)", C["gold"]),
        ("mutual_funds", "Historical Mutual Fund Holding (%)", C["purple"]),
    ]
    # Give the chart cards more visual weight while keeping each Plotly canvas
    # fixed-size. The parent cards remain column-sized (no forced CSS widths),
    # so they cannot spill into adjacent columns as the viewport changes.
    trend_columns = st.columns(2, gap="large")
    # Match the Financials chart-card behaviour: the card and Plotly canvas
    # stretch to the available column width, while the chart height stays fixed.
    # 330 px is 25% shorter than the previous 440 px setting.
    trend_chart_height = 330
    for chart_index, (field, chart_title, color) in enumerate(trend_specs):
        series = pd.to_numeric(trend[field], errors="coerce")
        with trend_columns[chart_index % 2]:
            with st.container(border=True):
                if not series.notna().any():
                    st.markdown(f"**{chart_title}**")
                    st.caption("Not available in the retrieved quarterly filings.")
                    continue
                trend_figure = go.Figure(go.Bar(
                    x=trend["quarter_label"],
                    y=series,
                    name=chart_title,
                    marker_color=color,
                    text=[_percent_text(value) if np.isfinite(safe_num(value)) else "" for value in series],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x}<br>Holding: %{y:.2f}%<extra></extra>",
                ))
                trend_figure.update_layout(
                    title=dict(text=chart_title, x=0.02, xanchor="left", font=dict(size=12)),
                    height=trend_chart_height,
                    autosize=True,
                    showlegend=False,
                    margin=dict(l=12, r=10, t=36, b=38),
                    bargap=0.28,
                )
                trend_figure.update_xaxes(
                    title_text="Quarter",
                    tickangle=-28,
                    tickfont=dict(size=9),
                    title_font=dict(size=10),
                    automargin=True,
                )
                trend_figure.update_yaxes(
                    title_text="Holding (%)",
                    ticksuffix="%",
                    tickfont=dict(size=9),
                    title_font=dict(size=10),
                    rangemode="tozero",
                    automargin=True,
                )
                render_chart(
                    chart_layout(trend_figure, trend_chart_height, legend=False),
                    width="stretch",
                    config={"displayModeBar": False},
                )
                trend_summary = _shareholding_trend_summary(
                    trend[field], trend["as_on"], chart_title.replace(" (%)", "")
                )
                st.markdown(
                    "<div style='min-height:34px;max-width:100%;white-space:normal;"
                    "overflow-wrap:anywhere;line-height:1.35;font-size:11px;"
                    "color:var(--text-color);opacity:.78;padding:3px 2px 0;'>"
                    f"{html_escape(trend_summary)}</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("#### Filing history")
    history_display = history.sort_values("as_on", ascending=False).copy()
    history_display["As on"] = history_display["as_on"].dt.strftime("%d %b %Y")
    history_display["Promoter %"] = history_display["promoter"].map(_percent_text)
    history_display["FII / FPI %"] = history_display["fii"].map(_percent_text)
    history_display["DII %"] = history_display["dii"].map(_percent_text)
    history_display["Mutual funds %"] = history_display["mutual_funds"].map(_percent_text)
    history_display["Public %"] = history_display["public"].map(_percent_text)
    history_display["Other public %"] = history_display["other_public"].map(_percent_text)
    display_columns = [
        "As on", "Promoter %", "FII / FPI %", "DII %",
        "Mutual funds %", "Public %", "Other public %",
    ]
    sv_dataframe(history_display[display_columns], width="stretch", hide_index=True)

    filing_rows = history_display[history_display["xbrl_url"].astype(str).str.startswith("https://")]
    if not filing_rows.empty:
        with st.expander("Source XBRL filing links"):
            for _, filing in filing_rows.iterrows():
                filing_date = pd.Timestamp(filing["as_on"]).strftime("%d %b %Y")
                st.markdown(f"- [{filing_date} · Open NSE XBRL filing]({filing['xbrl_url']})")

    st.caption(
        "Quarterly totals are taken from the NSE shareholding-pattern master feed. "
        "Named holders and institutional detail are shown only when exposed by the linked XBRL filing. "
        "FII/FPI and DII are components of public ownership; mutual funds are a subset of DII and are not added again. "
        "When the exchange does not provide a category or named-holder fact, StockVision leaves it unavailable."
    )
    render_shareholding_footer()


def render_research_forecasting(symbol: str) -> None:
    """Render the complete AI Forecasting workflow inside the stock Research tab."""
    st.markdown("### AI Forecasting")
    daily = fetch_or_warn(symbol, "10y") if symbol else None
    intraday = get_history(symbol, "1mo", "5m") if symbol else pd.DataFrame()
    try:
        benchmark_intraday = get_history("^NSEI", "1mo", "5m") if symbol else pd.DataFrame()
    except Exception:
        benchmark_intraday = pd.DataFrame()
    try:
        benchmark_daily = get_history("^NSEI", "10y") if symbol else pd.DataFrame()
    except Exception:
        benchmark_daily = pd.DataFrame()
    entry_zone = suggested_entry_range(daily) if daily is not None else {"spot": np.nan, "entry": np.nan, "low": np.nan, "high": np.nan}
    entry_price = safe_num(entry_zone.get("entry"))
    spot = safe_num(entry_zone.get("spot"))

    horizons = {"1 Month": 21, "3 Months": 63, "6 Months": 126}
    news_features = None
    if daily is not None and not daily.empty:
        try:
            news_features = build_news_feature_frame(
                daily.index,
                load_forecast_news_archive(symbol),
                load_forecast_news_polls(symbol),
            )
        except Exception:
            news_features = None
    latest_daily_stamp = str(pd.Timestamp(daily.index[-1]).date()) if daily is not None and not daily.empty else "no-daily-data"
    latest_intraday_stamp = str(pd.Timestamp(intraday.index[-1]).isoformat()) if intraday is not None and not intraday.empty else "no-intraday-data"
    latest_intraday_close = safe_num(intraday["Close"].iloc[-1]) if intraday is not None and not intraday.empty else np.nan
    try:
        intraday_hash = int(pd.util.hash_pandas_object(intraday[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in intraday]], index=True).sum()) if intraday is not None and not intraday.empty else 0
    except Exception:
        intraday_hash = 0
    intraday_fingerprint = f"{latest_intraday_stamp}|{len(intraday)}|{latest_intraday_close:.5f}|{intraday_hash}" if np.isfinite(latest_intraday_close) else f"{latest_intraday_stamp}|{intraday_hash}"
    latest_market_intraday_stamp = str(pd.Timestamp(benchmark_intraday.index[-1]).isoformat()) if benchmark_intraday is not None and not benchmark_intraday.empty else "no-market-intraday"
    latest_market_intraday_close = safe_num(benchmark_intraday["Close"].iloc[-1]) if benchmark_intraday is not None and not benchmark_intraday.empty else np.nan
    try:
        market_intraday_hash = int(pd.util.hash_pandas_object(benchmark_intraday[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in benchmark_intraday]], index=True).sum()) if benchmark_intraday is not None and not benchmark_intraday.empty else 0
    except Exception:
        market_intraday_hash = 0
    market_intraday_fingerprint = f"{latest_market_intraday_stamp}|{len(benchmark_intraday)}|{latest_market_intraday_close:.5f}|{market_intraday_hash}" if np.isfinite(latest_market_intraday_close) else f"{latest_market_intraday_stamp}|{market_intraday_hash}"
    benchmark_stamp = str(pd.Timestamp(benchmark_daily.index[-1]).date()) if benchmark_daily is not None and not benchmark_daily.empty else "no-market-benchmark"
    benchmark_close = safe_num(benchmark_daily["Close"].iloc[-1]) if benchmark_daily is not None and not benchmark_daily.empty else np.nan
    try:
        daily_hash = int(pd.util.hash_pandas_object(daily[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in daily]], index=True).sum()) if daily is not None and not daily.empty else 0
    except Exception:
        daily_hash = 0
    try:
        benchmark_hash = int(pd.util.hash_pandas_object(benchmark_daily[["Close"]], index=True).sum()) if benchmark_daily is not None and not benchmark_daily.empty else 0
    except Exception:
        benchmark_hash = 0
    try:
        news_hash = int(pd.util.hash_pandas_object(news_features, index=True).sum()) if news_features is not None and not news_features.empty else 0
    except Exception:
        news_hash = 0
    benchmark_fingerprint = f"{benchmark_stamp}|{len(benchmark_daily)}|{benchmark_close:.4f}|{benchmark_hash}" if np.isfinite(benchmark_close) else f"{benchmark_stamp}|{benchmark_hash}"
    forecast_key = f"{symbol}|{latest_daily_stamp}|{daily_hash}|{intraday_fingerprint}|{market_intraday_fingerprint}|{benchmark_fingerprint}|news:{news_hash}|research-inline-intraday-v5.0|{ml_model.MODEL_VERSION}"

    # Automatic, session-cached forecast: run when a stock/data snapshot is first
    # opened, not on every Streamlit rerun. Keep results for previously viewed
    # symbols so switching tabs and returning does not repeatedly fit models.
    forecast_cache = st.session_state.setdefault("sv_ai_forecast_research_cache", {})
    saved = forecast_cache.get(forecast_key)
    if daily is not None and not daily.empty and saved is None:
        try:
            results: dict[str, Any] = {}
            warnings_list: list[str] = []
            with st.spinner("Automatically calculating AI forecasts for this stock…"):
                if not intraday.empty and len(intraday) >= 500:
                    try:
                        results["Intraday"] = ml_model.choose_best_intraday_forecast(
                            intraday, horizon_bars=12,
                            benchmark_frame=benchmark_intraday if not benchmark_intraday.empty else None,
                        )
                    except Exception as exc:
                        warnings_list.append(f"Intraday forecast unavailable: {exc}")
                        results["Intraday"] = None
                else:
                    results["Intraday"] = None
                    warnings_list.append("Intraday forecast unavailable: provider history must contain at least 14 usable trading sessions and 500 labelled 5-minute candles.")
                for label, horizon in horizons.items():
                    try:
                        results[label] = choose_best_forecast(
                            daily, horizon, news_features=news_features,
                            benchmark_frame=benchmark_daily if not benchmark_daily.empty else None,
                        )
                    except Exception as exc:
                        results[label] = None
                        warnings_list.append(f"{label} forecast unavailable: {exc}")
            saved = {"key": forecast_key, "results": results, "warnings": warnings_list}
        except Exception as exc:
            saved = {"key": forecast_key, "error": str(exc), "results": {}, "warnings": []}
        forecast_cache[forecast_key] = saved
        # Bound the per-session cache so very long research sessions don't grow
        # without limit. The newest 12 stock/data snapshots are retained.
        if len(forecast_cache) > 12:
            for stale_key in list(forecast_cache.keys())[:-12]:
                forecast_cache.pop(stale_key, None)

    st.session_state["sv_ai_forecast_research_inline"] = saved
    if saved and saved.get("error"):
        st.warning(f"Automatic forecast could not be completed: {saved['error']}")
    elif daily is None or daily.empty:
        st.info("AI forecasts will appear automatically when sufficient historical data are available.")
    if saved and saved.get("key") == forecast_key and not saved.get("error") and daily is not None and np.isfinite(entry_price):
        results = saved.get("results", {})
        results["Intraday"] = remember_last_intraday_forecast(
            symbol, results.get("Intraday")
        )
        info = get_company_info(symbol)
        verdicts = {
            label: forecast_verdict(result, band)
            for label, result, band in [
                ("Intraday", results.get("Intraday"), .0015),
                ("1 Month", results.get("1 Month"), .01),
                ("3 Months", results.get("3 Months"), .02),
                ("6 Months", results.get("6 Months"), .03),
            ] if result
        }
        st.markdown("---")
        st.markdown("### Overall forecast verdict")
        for label in ["Intraday", "1 Month", "3 Months", "6 Months"]:
            result = results.get(label)
            view = verdicts.get(label)
            if result and view:
                raw = view["raw_tilt"]
                if not view["validation_passed"] and raw != "NEUTRAL":
                    verdict = "NOT VALIDATED"
                    color = "#9AA6B5"
                else:
                    verdict = raw
                    color = C["green"] if raw == "BULLISH" else C["red"] if raw == "BEARISH" else C["gold"]
                st.markdown(
                    f"<span style='color:{color};font-weight:800'>{label.upper()}: {verdict}</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f"**{label.upper()}:** Unavailable — insufficient provider history")

        st.markdown("---")
        st.markdown("### Intraday forecast")
        intraday_result = results.get("Intraday")
        render_intraday_forecast_panel(
            intraday,
            intraday_result,
            verdicts.get("Intraday"),
        )

        st.markdown("---")
        st.markdown("### Long-term projections")
        history5 = get_history(symbol, "5y")
        scenarios, _ = estimate_long_term_scenarios(info, spot, history5)
        render_fixed_long_term_scenario_cards(scenarios, spot, years=(3, 5))
        with st.expander("How these scenarios were estimated"):
            st.write("Based on available earnings, revenue, historical-return and quality/risk data. Illustrative scenarios, not analyst targets.")
        with st.expander("Forecast validation details"):
            all_items = [("Intraday", intraday_result)] if intraday_result is not None else []
            all_items += [(label, results[label]) for label in horizons if results.get(label)]
            for label, result in all_items:
                st.markdown(f"**{label} · automatically selected model diagnostics**")
                cols = st.columns(4)
                cols[0].metric("Holdout MAE", pct(result["mae"], False))
                cols[1].metric("Baseline MAE", pct(result["baseline_mae"], False))
                cols[2].metric("Directional accuracy", pct(result["directional_accuracy"], False))
                cols[3].metric("Holdout observations", f"{result['test_count']:,}")
                st.caption("News inputs included" if result.get("news_used") else "News inputs not included")
                st.caption(result.get("evaluation_scheme", "Chronological holdout evaluation."))
        if saved.get("warnings"):
            with st.expander("Forecast data availability"):
                for warning_text in saved["warnings"]:
                    st.write("• " + warning_text)
    elif saved and saved.get("key") != forecast_key:
        st.info("Stock changed. Run forecast to refresh.")

# =============================================================================
# 8. RISK ANALYSIS
# =============================================================================

def render_research_risk_card(symbol: str) -> None:
    """Place the compact Risk View directly beneath the recommendation card."""
    if not symbol:
        return
    risk_history = get_history(symbol, "5y")
    if risk_history.empty:
        return
    benchmark_history = get_history("^NSEI", "5y")
    render_fundamental_risk_assessment(
        symbol,
        risk_history,
        benchmark_history,
        info=get_company_info(symbol),
        key_prefix="research",
        show_card=True,
        show_details=False,
        include_manual_verification=False,
    )


def render_research_risk(symbol: str) -> None:
    """Render fundamental risk scoring alongside the existing historical risk view."""
    st.markdown("### Risk Analysis")
    risk_period_label = segmented_choice(
        "Risk lookback", ["6M", "1Y", "2Y", "5Y", "10Y"], "5Y",
        f"sv_research_risk_period_{_slug(symbol)}",
    )
    period = {"6M": "6mo", "1Y": "1y", "2Y": "2y", "5Y": "5y", "10Y": "10y"}[risk_period_label]
    frame = fetch_or_warn(symbol, period) if symbol else None
    if frame is not None:
        # Use a longer aligned sample for beta and maximum-drawdown inputs even
        # when the user selects a shorter historical-statistics lookback.
        risk_history = get_history(symbol, "5y")
        benchmark_history = get_history("^NSEI", "5y")
        section("Fundamental + market risk score", "14 financial, valuation, market and ownership inputs.")
        render_fundamental_risk_assessment(
            symbol,
            risk_history if not risk_history.empty else frame,
            benchmark_history,
            info=get_company_info(symbol),
            key_prefix="research",
            show_card=False,
            show_details=True,
            include_manual_verification=True,
        )

        stats = compute_risk(frame, None)
        if not stats:
            empty_state("Not enough valid observations to calculate historical risk statistics.")
        else:
            section("Historical risk statistics", "Daily returns · annualized over 252 sessions.")
            render_risk_stat_cards(stats)

            returns = frame.Close.pct_change().dropna()
            wealth = (1 + returns).cumprod()
            drawdown = wealth / wealth.cummax() - 1
            figure = go.Figure(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown.values,
                    name="Drawdown",
                    fill="tozeroy",
                    fillcolor="rgba(239,119,125,.22)",
                    line=dict(color="#ef777d", width=2.1),
                    hovertemplate="%{x|%d %b %Y}<br>Drawdown: %{y:.2%}<extra></extra>",
                )
            )
            figure.add_hline(y=0, line_width=1, line_color="#718197", opacity=.55)
            figure.update_layout(
                title=dict(text="Historical drawdown profile", font=dict(size=15, color="#e6edf6")),
                yaxis_tickformat=".0%",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=18, r=16, t=48, b=28),
                hovermode="x",
            )
            figure.update_xaxes(showgrid=False, zeroline=False, linecolor="#344153")
            figure.update_yaxes(gridcolor="rgba(126,145,166,.17)", zeroline=False)
            render_chart(chart_layout(figure, 410), width="stretch")

            render_return_distribution(returns, "Risk Analysis")
            st.caption("Historical risk only; VaR/CVaR are not maximum-loss limits.")
    else:
        st.info("Risk analysis is unavailable because sufficient price history was not returned.")


# 10. APP SHELL / NAVIGATION / PAGE ROUTING ---------------------------------
# Three top-level tabs only. Secondary feature dropdowns are intentionally hidden;
# their underlying page/component code remains in this file for later reintroduction.
def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

if "sv_dashboard_view" not in st.session_state:
    st.session_state.sv_dashboard_view = "Overview"
# Homepage index editing has its own state and does not change the dashboard view.
if "sv_show_home_index_editor" not in st.session_state:
    st.session_state.sv_show_home_index_editor = False

PAGE_TO_PRIMARY = {
    "Market Dashboard": "Markets",
    "News & Sentiment": "Stocks",
    "Explore Stocks": "Stocks",
    "Technical Analysis": "Stocks",
    "Fundamental Analysis": "Stocks",
    "Company Comparison": "Stocks",
    "AI Forecasting": "Stocks",
    "Risk Analysis": "Stocks",
    "Trading Planner": "Stocks",
    "AI Stock Scanner": "Stocks",
    "Watchlist & Alerts": "Watchlist",
    "Settings": "Watchlist",
}

PRIMARY_DEFAULTS = {
    "Markets": ("Market Dashboard", "Overview"),
    "Stocks": ("Explore Stocks", None),
    "Watchlist": ("Watchlist & Alerts", None),
}


def _set_primary_tab(primary: str) -> None:
    """Switch the primary area and reset it to that area's default workspace."""
    target_page, dashboard_view = PRIMARY_DEFAULTS[primary]
    st.session_state.sv_primary_tab = primary
    st.session_state.sv_page = target_page
    if dashboard_view is not None:
        st.session_state.sv_dashboard_view = dashboard_view


# Keep the selected top-level tab synchronized with global search and company links.
# The old Valuation Centre route was removed with its earnings-multiple/DCF cards.
if st.session_state.get("sv_page") == "Valuation Centre":
    st.session_state.sv_page = "Fundamental Analysis"
current_page = st.session_state.get("sv_page", "Market Dashboard")
st.session_state.sv_primary_tab = PAGE_TO_PRIMARY.get(current_page, "Markets")

# GLOBAL SEARCH · rendered before navigation for app-wide access.
# Google-style live search with instant suggestions and debounced provider enrichment.
def _kotak_neo_secret_lookup() -> tuple[str, str]:
    """Return (Consumer Key, source) without ever exposing the secret in UI/logs.

    Prefer root-level Streamlit Secrets and environment variables. Also accept
    common nested layouts because TOML assignments written after `[auth]` are
    parsed as auth-scoped values, which previously made a pasted key invisible.
    """
    key_names = ("NEO_CONSUMER_KEY", "KOTAK_NEO_CONSUMER_KEY", "KOTAK_CONSUMER_KEY")

    for key_name in key_names:
        value = str(os.getenv(key_name, "") or "").strip().strip('"').strip("'")
        if value:
            return value, f"environment:{key_name}"

    try:
        store = st.secrets
    except Exception:
        store = None

    if store is not None:
        # Correct and recommended location: a root-level TOML key.
        for key_name in key_names:
            try:
                value = str(store.get(key_name, "") or "").strip().strip('"').strip("'")
            except Exception:
                value = ""
            if value:
                return value, f"root:{key_name}"

        # Compatibility with keys accidentally pasted inside a TOML table,
        # especially `[auth]` when the key was appended below the auth fields.
        section_names = ("kotak", "kotak_neo", "broker", "api", "api_keys", "auth")
        for section_name in section_names:
            try:
                section = store.get(section_name, {})
            except Exception:
                section = {}
            if not hasattr(section, "get"):
                continue
            for key_name in key_names:
                try:
                    value = str(section.get(key_name, "") or "").strip().strip('"').strip("'")
                except Exception:
                    value = ""
                if value:
                    return value, f"{section_name}.{key_name}"
            # Also accept a short nested spelling, e.g. [kotak] consumer_key.
            for short_name in ("consumer_key", "consumerKey", "api_key"):
                try:
                    value = str(section.get(short_name, "") or "").strip().strip('"').strip("'")
                except Exception:
                    value = ""
                if value:
                    return value, f"{section_name}.{short_name}"
    return "", "not found"


def get_kotak_neo_consumer_key() -> str:
    """Read the Kotak Neo Consumer Key from deployment secrets/environment."""
    return _kotak_neo_secret_lookup()[0]








def find_kotak_equity_symbols(query: str, limit: int = 35) -> list[dict[str, str]]:
    """Search the Kotak NSE/BSE cash instrument master (primary provider)."""
    if len(str(query or "").strip()) < 2:
        return []
    key = get_kotak_neo_consumer_key()
    if not key:
        return []
    try:
        master = _cached_kotak_equity_master(key)
        matches = kotak_neo_equity.search_master(master, query, limit=limit)
        return matches.to_dict("records") if not matches.empty else []
    except Exception:
        return []


def build_live_search_options(query: str) -> list[dict[str, Any]]:
    """Global company search: local seed, Kotak primary, Yahoo secondary fallback."""
    options: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for name, symbol in COMPANY_DIRECTORY.items():
        listing = str(symbol).upper()
        if not listing.endswith((".NS", ".BO")):
            continue
        exchange = "BSE" if listing.endswith(".BO") else "NSE"
        key = ("company", listing)
        if key in seen:
            continue
        seen.add(key)
        options.append({
            "label": f"{name} ({exchange})",
            "subtitle": f"{exchange} · {listing}",
            "value": listing, "symbol": listing, "kind": "Company",
            "type": "company", "exchange": exchange,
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
                "value": name, "symbol": symbol, "kind": "Index", "type": "index",
            })

    # Official NSE ETF universe remains a useful local seed list.
    for etf in get_nse_etf_master():
        base = str(etf.get("symbol") or "").strip().upper()
        if not base:
            continue
        listing = f"{base}.NS"
        key = ("company", listing)
        if key in seen:
            continue
        seen.add(key)
        name = str(etf.get("name") or "").strip() or f"{base} ETF"
        underlying = str(etf.get("underlying") or "").strip()
        options.append({
            "label": f"{name} (ETF)",
            "subtitle": "NSE ETF" + (f" · {underlying}" if underlying else f" · {listing}"),
            "value": listing, "symbol": listing, "kind": "ETF", "type": "company",
            "exchange": "NSE", "is_etf": True,
        })

    q = str(query or "").strip()
    if len(q) >= 2:
        kotak_matches = find_kotak_equity_symbols(q, limit=35)
        if kotak_matches:
            for instrument in reversed(kotak_matches):
                symbol = str(instrument.get("canonical_symbol") or "").upper()
                if not symbol.endswith((".NS", ".BO")):
                    continue
                exchange = "BSE" if symbol.endswith(".BO") else "NSE"
                key = ("company", symbol)
                name = str(instrument.get("company_name") or instrument.get("description") or instrument.get("trading_symbol") or symbol)
                if key in seen:
                    for existing in options:
                        if existing.get("type") == "company" and str(existing.get("symbol", "")).upper() == symbol:
                            existing["subtitle"] = f"Kotak Neo · {exchange} · {symbol}"
                    continue
                seen.add(key)
                options.insert(0, {
                    "label": f"{name} ({exchange})",
                    "subtitle": f"Kotak Neo · {exchange} · {symbol}",
                    "value": symbol, "symbol": symbol, "kind": "Company", "type": "company",
                    "exchange": exchange,
                })
        else:
            # Secondary provider is queried only when Kotak has no matching row.
            try:
                for name, symbol in reversed(find_yahoo_equity_symbols(q)):
                    symbol = str(symbol).upper()
                    if not symbol.endswith((".NS", ".BO")):
                        continue
                    exchange = "BSE" if symbol.endswith(".BO") else "NSE"
                    key = ("company", symbol)
                    if key in seen:
                        continue
                    seen.add(key)
                    options.insert(0, {
                        "label": f"{name} ({exchange})",
                        "subtitle": f"Yahoo Finance · secondary fallback · {exchange} · {symbol}",
                        "value": symbol, "symbol": symbol, "kind": "Company", "type": "company",
                        "exchange": exchange,
                    })
            except Exception:
                pass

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
    return options



def route_live_search_selection(item: dict[str, Any]) -> None:
    """Route global-search selections to index or NSE/BSE company research."""
    item_type = str(item.get("type", "")).strip().lower()
    raw_value = str(item.get("value") or item.get("symbol") or item.get("label") or "").strip()
    resolved_index = next((name for name in INDEXES if name.casefold() == raw_value.casefold()), None)
    if resolved_index is None:
        clean_label = re.sub(r"\s*\(ETF proxy\)\s*$", "", raw_value, flags=re.I).strip()
        resolved_index = next((name for name in INDEXES if name.replace(" · ETF PROXY", "").casefold() == clean_label.casefold()), None)
    if resolved_index is None:
        resolved = resolve_company_or_index(str(item.get("label") or "").strip())
        if resolved and resolved[0] == "index":
            resolved_index = resolved[1]
    if item_type == "index" or resolved_index:
        if resolved_index in INDEXES:
            st.session_state["sv_dashboard_index_pick"] = [resolved_index]
            st.session_state["sv_dashboard_index_search_name"] = resolved_index
            st.session_state["sv_searched_index_detail_open"] = False
            st.session_state["sv_page"] = "Market Dashboard"
            st.session_state["sv_dashboard_view"] = "Overview"
            st.session_state["sv_dashboard_index_search_request"] = resolved_index
            st.session_state["sv_scroll_to_searched_index"] = True
        return
    if item_type == "company":
        symbol = str(item.get("symbol") or item.get("value") or "").upper().strip()
        if symbol.endswith((".NS", ".BO")):
            exchange = "BSE" if symbol.endswith(".BO") else "NSE"
            st.session_state["sv_explore_forced_etf_symbol"] = symbol if item.get("is_etf") else ""
            st.session_state.sv_global_symbol = symbol
            st.session_state.sv_global_exchange = exchange
            st.session_state["sv_explore_exchange"] = exchange
            st.session_state["sv_explore_last_symbol"] = symbol
            st.session_state.sv_page = "Explore Stocks"
            st.session_state.sv_primary_tab = "Stocks"
        return
    query = str(item.get("value") or item.get("label") or "")
    st.session_state["sv_news_search_query"] = query
    st.session_state["news_query_input"] = query
    st.session_state.sv_page = "News & Sentiment"



# Main-page product masthead. Keep it first in the page content, above ticker/search.
st.markdown(
    f"<div class='sv-app-masthead'>"
    f"<img class='sv-app-logo' src='{_SV_APP_LOGO_URI}' alt='STOCKVISION' />"
    f"<div class='sv-tagline'>{APP_TAGLINE}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# Account identity is visible on every page; sign-out starts a clean Streamlit session.
_account_initial = (CURRENT_USER_NAME[:1] or "U").upper()
_account_name_html = html_escape(CURRENT_USER_NAME)
_account_email_html = html_escape(CURRENT_USER_EMAIL)
with st.container(key="sv_account_controls"):
    _account_info_col, _account_logout_col = st.columns([8.7, 1.3], vertical_alignment="center")
    with _account_info_col:
        st.markdown(
            f"""
            <style>
            .sv-account-strip{{display:flex;align-items:center;justify-content:flex-end;gap:9px;
              width:100%;margin:-2px 0 8px;padding:0 2px;color:#dce7f3}}
            .sv-account-avatar{{width:28px;height:28px;border-radius:50%;display:flex;align-items:center;
              justify-content:center;background:rgba(22,143,224,.16);border:1px solid rgba(22,143,224,.48);
              color:#76cafa;font-size:12px;font-weight:850;flex:0 0 28px}}
            .sv-account-copy{{display:flex;flex-direction:column;line-height:1.2;min-width:0;text-align:right}}
            .sv-account-name{{font-size:11px;font-weight:750;color:#e7f0fa;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
            .sv-account-email{{font-size:9px;color:#8192a7;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
            div[class*="st-key-sv_account_controls"] [data-testid="stHorizontalBlock"]{{flex-wrap:nowrap!important;align-items:center!important;gap:8px!important}}
            div[class*="st-key-sv_account_controls"] [data-testid="column"]:first-child{{flex:1 1 0!important;width:auto!important;min-width:0!important;max-width:none!important}}
            div[class*="st-key-sv_account_controls"] [data-testid="column"]:last-child{{flex:0 0 92px!important;width:92px!important;min-width:92px!important;max-width:92px!important}}
            div[class*="st-key-sv_auth_signout"] button{{min-height:31px!important;height:31px!important;padding:0 8px!important;font-size:10px!important;white-space:nowrap!important}}
            @media(max-width:600px){{
              .sv-account-email{{display:none}}
              .sv-account-name{{max-width:130px}}
              .sv-account-strip{{margin-bottom:6px}}
              div[class*="st-key-sv_account_controls"] [data-testid="column"]:last-child{{flex-basis:78px!important;width:78px!important;min-width:78px!important;max-width:78px!important}}
            }}
            </style>
            <div class="sv-account-strip">
              <div class="sv-account-avatar">{html_escape(_account_initial)}</div>
              <div class="sv-account-copy">
                <span class="sv-account-name">{_account_name_html}</span>
                <span class="sv-account-email">{_account_email_html}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with _account_logout_col:
        if st.button("Sign out", key="sv_auth_signout", help="Sign out of STOCKVISION", width="stretch"):
            st.logout()

# The ticker is fixed at the top of the viewport and remains visible across every page.
render_market_index_ticker_ribbon()

control_cols = st.columns([1.0])
with control_cols[0]:
    search_query = st.session_state.get("sv_live_search_query", "")
    search_options = build_live_search_options(search_query)

    # Show bookmarks as saved when the instrument exists in any watchlist.
    global_saved_symbols = db_get_all_saved_watch_symbols()
    for option in search_options:
        option_symbol = str(option.get("symbol") or "").upper().strip()
        option_type = str(option.get("type") or "").lower()
        option["watchlist_bookmarkable"] = (
            bool(option_symbol) and option_type in {"company", "index"}
        )
        option["watchlist_saved"] = option_symbol in global_saved_symbols

    live_search_event = sv_live_search_component(
        options=search_options,
        query=search_query,
        dismissed_query=st.session_state.get("sv_live_search_dismissed_query", ""),
        key="sv_live_search_component",
        default=None,
    )

    if isinstance(live_search_event, dict):
        action = live_search_event.get("action")
        event_query = str(live_search_event.get("query", "")).strip()
        if action == "bookmark":
            item = live_search_event.get("item") or {}
            bookmark_symbol = str(item.get("symbol") or "").strip().upper()
            bookmark_type = str(item.get("type") or item.get("kind") or "").lower()
            event_id = str(live_search_event.get("event_id") or "")
            bookmark_event_key = (event_id, bookmark_symbol)

            if (
                bookmark_symbol
                and bookmark_type in {"company", "index"}
                and not st.session_state.get("sv_watchlist_picker_pending")
                and st.session_state.get("sv_global_search_bookmark_processed") != bookmark_event_key
            ):
                st.session_state["sv_global_search_bookmark_processed"] = bookmark_event_key
                bookmark_label = re.sub(
                    r"\s+\(NSE\)$", "",
                    str(item.get("label") or bookmark_symbol),
                    flags=re.I,
                )
                _open_watchlist_picker(bookmark_symbol, bookmark_label, source="global_search")
                st.rerun()

        elif action == "query" and event_query != st.session_state.get("sv_live_search_query", ""):
            st.session_state["sv_live_search_query"] = event_query
            # Start a fresh selection cycle, including when the same index is
            # selected again later in the session.
            st.session_state.pop("sv_live_search_processed", None)
            if event_query != st.session_state.get("sv_live_search_dismissed_query", ""):
                st.session_state["sv_live_search_dismissed_query"] = ""
            st.rerun()
        elif action in {"select", "submit"}:
            event_key = (action, event_query, str((live_search_event.get("item") or {}).get("value", "")))
            if st.session_state.get("sv_live_search_processed") != event_key:
                st.session_state["sv_live_search_processed"] = event_key
                if action == "select" and isinstance(live_search_event.get("item"), dict):
                    item = live_search_event["item"]
                    selected_label = str(item.get("label") or event_query).strip()
                    st.session_state["sv_live_search_query"] = selected_label
                    st.session_state["sv_live_search_dismissed_query"] = selected_label
                    route_live_search_selection(item)
                    st.rerun()
                elif event_query:
                    resolved = resolve_company_or_index(event_query)
                    if resolved and resolved[0] == "company":
                        route_live_search_selection({"type": "company", "symbol": resolved[1], "value": resolved[1], "label": event_query})
                        st.session_state["sv_live_search_query"] = event_query
                        st.session_state["sv_live_search_dismissed_query"] = event_query
                        st.rerun()
                    elif resolved and resolved[0] == "index":
                        route_live_search_selection({"type": "index", "value": resolved[1], "label": event_query})
                        st.session_state["sv_live_search_query"] = event_query
                        st.session_state["sv_live_search_dismissed_query"] = event_query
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
                        if not is_topic and re.fullmatch(r"[A-Z0-9&_.^=:-]{1,48}", compact):
                            try:
                                route_live_search_selection({"type": "company", "symbol": normalize_symbol(compact), "value": normalize_symbol(compact), "label": event_query})
                                st.session_state["sv_live_search_query"] = event_query
                                st.rerun()
                            except ValueError:
                                pass
                        st.session_state["sv_news_search_query"] = event_query
                        st.session_state["news_query_input"] = event_query
                        st.session_state.sv_page = "News & Sentiment"
                        st.session_state["sv_live_search_query"] = event_query
                        st.rerun()



@st.dialog(" ", width="small")
def _render_watchlist_picker_dialog() -> None:
    pending = st.session_state.get("sv_watchlist_picker_pending")
    if not isinstance(pending, dict):
        return
    symbol = str(pending.get("symbol") or "").strip().upper()
    label = str(pending.get("label") or symbol)
    picker_id = str(pending.get("picker_id") or "legacy")
    selected_lists = set(pending.get("selected_lists") or [])
    names = db_get_watchlist_names()
    watchlist_counts = db_get_watchlist_counts()

    # Initialize keys before st.checkbox() instantiates any widget. The unique
    # picker_id means these keys have not belonged to a previous picker render.
    for list_name in names:
        widget_key = _watchlist_picker_key(symbol, list_name, picker_id)
        if widget_key not in st.session_state:
            st.session_state[widget_key] = list_name in selected_lists

    with st.container(key="sv_watchlist_picker_root"):
        title_col, close_col = st.columns([5, .42], vertical_alignment="center")
        with title_col:
            st.markdown("<div class='sv-watch-picker-title'>Watchlists</div>", unsafe_allow_html=True)
        with close_col:
            if st.button("×", key="sv_watchlist_picker_close", help="Close"):
                st.session_state.pop("sv_watchlist_picker_pending", None)
                st.session_state.pop("sv_watchlist_picker_feedback", None)
                st.session_state.pop("sv_watchlist_picker_error", None)
                st.rerun()

        st.caption(f"Choose where to save {html_escape(label)} · {symbol}")
        st.caption("Changes are saved automatically when you select or clear a list.")

        with st.container(key="sv_watchlist_picker_list"):
            for list_index, list_name in enumerate(names):
                list_count = watchlist_counts.get(list_name, 0)
                with st.container(key=f"sv_watchlist_picker_row_{list_index}"):
                    name_col, count_col, check_col = st.columns([4.2, .9, .55], vertical_alignment="center")
                    with name_col:
                        st.markdown(
                            f"<div class='sv-watch-picker-name'>{html_escape(list_name)}</div>",
                            unsafe_allow_html=True,
                        )
                    with count_col:
                        count_class = "full" if list_count >= 50 else ""
                        st.markdown(
                            f"<span class='sv-watch-picker-count {count_class}'>{list_count}/50</span>",
                            unsafe_allow_html=True,
                        )
                    with check_col:
                        st.checkbox(
                            list_name,
                            key=_watchlist_picker_key(symbol, list_name, picker_id),
                            label_visibility="collapsed",
                            on_change=_save_watchlist_picker_change,
                            args=(symbol, label, tuple(names), list_name, picker_id),
                        )

        picker_error = st.session_state.pop("sv_watchlist_picker_error", None)
        if picker_error:
            st.error(picker_error)
        feedback = st.session_state.pop("sv_watchlist_picker_feedback", None)
        if feedback:
            st.caption(feedback)

    # No explicit Save button: checkbox changes persist immediately.


_pending_watchlist_picker = st.session_state.get("sv_watchlist_picker_pending")
if isinstance(_pending_watchlist_picker, dict):
    _pending_picker_source = _pending_watchlist_picker.get("source")
    _current_ui_page = st.session_state.get("sv_page")
    # Clear a stale request created by the old local-search route; that search
    # now writes directly to the selected list and must never show a modal.
    if _current_ui_page == "Watchlist & Alerts" and _pending_picker_source in (None, "watchlist_local"):
        st.session_state.pop("sv_watchlist_picker_pending", None)
        _pending_watchlist_picker = None
if _pending_watchlist_picker:
    _render_watchlist_picker_dialog()


# Main navigation is provided by the persistent bottom ribbon at the end of the page.

# The secondary Workspace selector has been removed from the visible UI.
# Existing research page implementations remain in the application code.

st.markdown("---")



page = st.session_state.sv_page
DEFAULT_SYMBOL = st.session_state.sv_global_symbol


# =============================================================================
# 1. MARKET DASHBOARD
# =============================================================================
# =============================================================================
# EQUITY RESEARCH ROUTES
# =============================================================================









if page == "Market Dashboard":
    # Keep the Market Overview masthead and segmented navigation mounted for
    # every Markets sub-view. This prevents Streamlit from cleaning up the
    # selector key while Index Performance is active, which previously caused
    # comparison-selector changes to fall back to Overview.
    dashboard_view = st.session_state.get("sv_dashboard_view", "Overview")
    page_header(
        "MARKET INTELLIGENCE / INDIA",
        "Market overview",
        "Indian benchmarks, selectable index comparisons and sector/thematic heatmaps.",
    )
    dashboard_view = segmented_choice(
        "Dashboard section", ["Overview", "Index performance", "Market heatmap"],
        "Overview", "sv_dashboard_view",
    )

    snapshot_names = get_dashboard_index_preferences()
    if dashboard_view == "Overview":
        st.caption(f"Dashboard indices · {len(snapshot_names)} of {DASHBOARD_INDEX_LIMIT} pinned")
        section("Market snapshot", "Pinned indices · unavailable quotes remain visible.")
        # The edit tile is appended after every pinned card, never inserted into the grid.
        snapshot_display_items = list(snapshot_names) + ["__SV_EDIT_HOMEPAGE_INDICES__"]
        for _row_start in range(0, len(snapshot_display_items), 4):
            _snapshot_columns = st.columns(4, gap="medium")
            for _offset, _index_name in enumerate(snapshot_display_items[_row_start:_row_start + 4]):
                with _snapshot_columns[_offset]:
                    if _index_name == "__SV_EDIT_HOMEPAGE_INDICES__":
                        if st.button(
                            "＋\nEdit indices", key="sv_home_edit_indices_tile",
                            type="secondary", width="stretch",
                            help="Choose and reorder the indices shown on the homepage",
                        ):
                            st.session_state.sv_show_home_index_editor = True
                            st.rerun()
                        continue
                    _ticker = INDEXES.get(_index_name)
                    _frame = get_history(_ticker, "5d") if _ticker else pd.DataFrame()
                    if _frame is not None and not _frame.empty and "Close" in _frame:
                        _close = pd.to_numeric(_frame["Close"], errors="coerce").dropna()
                    else:
                        _close = pd.Series(dtype=float)
                    if len(_close):
                        _last = float(_close.iloc[-1])
                        _prior = float(_close.iloc[-2]) if len(_close) > 1 else np.nan
                        _change = (_last / _prior - 1.0) if np.isfinite(_prior) and _prior else np.nan
                        _trend = "positive" if np.isfinite(_change) and _change >= 0 else "negative" if np.isfinite(_change) else "neutral"
                        _delta_text = pct(_change) if np.isfinite(_change) else "Change unavailable"
                        _arrow = "▲" if _trend == "positive" else "▼" if _trend == "negative" else ""
                        _value_text = nfmt(_last)
                    else:
                        _trend, _delta_text, _arrow, _value_text = "neutral", "Quote unavailable", "", "—"
                    _index_card_event = sv_home_index_card_component(
                        index_name=_index_name,
                        value_text=_value_text,
                        tone=_trend,
                        arrow=_arrow,
                        delta_text=_delta_text,
                        key=f"sv_home_index_card_{_slug(_index_name)}",
                        default=None,
                    )
                    if isinstance(_index_card_event, dict):
                        _index_card_event_id = str(_index_card_event.get("event_id") or "")
                        _index_card_event_key = f"sv_home_index_card_event_{_slug(_index_name)}"
                        if _index_card_event_id and st.session_state.get(_index_card_event_key) != _index_card_event_id:
                            st.session_state[_index_card_event_key] = _index_card_event_id
                            _clicked_index_name = str(_index_card_event.get("index_name") or "")
                            if _index_card_event.get("action") == "open_index" and _clicked_index_name == _index_name:
                                route_live_search_selection({
                                    "type": "index",
                                    "value": _index_name,
                                    "label": _index_name,
                                })
                                st.rerun()
            if _row_start + 4 < len(snapshot_display_items):
                st.markdown("<div class='sv-benchmark-row-gap'></div>", unsafe_allow_html=True)

        if st.session_state.get("sv_show_home_index_editor", False):
            with st.container(border=True):
                _editor_head, _editor_close = st.columns([8, 1], vertical_alignment="center")
                with _editor_head:
                    st.markdown("### Edit homepage indices")
                    st.caption("Pin up to 8 indices and drag to reorder.")
                with _editor_close:
                    if st.button("Close", key="sv_home_index_editor_close", width="stretch"):
                        st.session_state.sv_show_home_index_editor = False
                        st.rerun()

                _editor_pins = get_dashboard_index_preferences()
                _editor_event = sv_index_order_component(
                    items=_editor_pins,
                    key="sv_home_index_order_component",
                    height=min(520, max(90, 54 + len(_editor_pins) * 52)),
                )
                if process_dashboard_pin_order_event(_editor_event, _editor_pins):
                    st.rerun()

                st.markdown("**Add an index**")
                _add_cols = st.columns([4, 1.25], vertical_alignment="bottom")
                with _add_cols[0]:
                    _available_home_indices = available_dashboard_indices()
                    _selected_home_index = st.selectbox(
                        "Choose an index to pin",
                        options=_available_home_indices,
                        key="sv_home_index_add_picker",
                        format_func=lambda value: f"{value} · Pinned" if value in _editor_pins else value,
                        label_visibility="collapsed",
                    ) if _available_home_indices else None
                with _add_cols[1]:
                    _already_pinned = _selected_home_index in _editor_pins if _selected_home_index else True
                    _at_pin_limit = len(_editor_pins) >= DASHBOARD_INDEX_LIMIT
                    if st.button(
                        "Pin index", key="sv_home_index_add_button", width="stretch",
                        disabled=_already_pinned or _at_pin_limit or not _selected_home_index,
                    ):
                        _pin_ok, _pin_message = toggle_dashboard_index_pin(_selected_home_index)
                        if _pin_ok:
                            st.rerun()
                        else:
                            st.warning(_pin_message)
                if _at_pin_limit:
                    st.caption("All 8 slots are full. Remove an index to add another.")

        # Show the searched index chart after the benchmark cards and index editor,
        # so the pinned index snapshot consistently appears first on the Overview page.
        _searched_index_name = st.session_state.get("sv_dashboard_index_search_name")
        if _searched_index_name:
            render_searched_index_overview_chart(_searched_index_name)

    elif dashboard_view == "Index performance":
        render_market_performance_comparison()
        with st.expander("Browse indices and manage dashboard pins", expanded=False):
            # Reference-style Market indices screen: region tabs, search, category
            # chips, quote rows and one-tap dashboard pinning.
            _head_back, _head_title, _head_pin = st.columns([0.09, 0.61, 0.30], vertical_alignment="center")
            with _head_back:
                if st.button("←", key="sv_market_index_back", help="Back to market overview"):
                    st.session_state.sv_dashboard_view = "Overview"
                    st.rerun()
            with _head_title:
                st.markdown("<div class='sv-market-index-title'>Market indices</div>", unsafe_allow_html=True)
            with _head_pin:
                with st.popover("Pin indices", use_container_width=True, icon=":material/push_pin:"):
                    _pins = get_dashboard_index_preferences()
                    st.caption(f"Pinned on dashboard · {len(_pins)} / {DASHBOARD_INDEX_LIMIT}")
                    _pin_event = sv_index_order_component(
                        items=_pins, key="sv_dashboard_pin_order_component",
                        height=min(520, max(90, 54 + len(_pins) * 52)),
                    )
                    if process_dashboard_pin_order_event(_pin_event, _pins):
                        st.rerun()


            _region = st.session_state.get("sv_market_index_region", "Indian indices")
            _region_cols = st.columns(2, gap="small")
            with _region_cols[0]:
                if st.button("Indian indices", key="sv_market_region_indian", type="primary" if _region == "Indian indices" else "secondary"):
                    st.session_state.sv_market_index_region = "Indian indices"
                    st.rerun()
            with _region_cols[1]:
                if st.button("Global indices", key="sv_market_region_global", type="primary" if _region == "Global indices" else "secondary"):
                    st.session_state.sv_market_index_region = "Global indices"
                    st.rerun()

            _search_col, _search_spacer = st.columns([0.94, 0.06])
            with _search_col:
                _index_query = st.text_input(
                    "Search index", placeholder="⌕  Search index", key="sv_market_index_search",
                    label_visibility="collapsed",
                ).strip().casefold()

            _filter = st.session_state.get("sv_market_index_filter", "All")
            _filter_cols = st.columns([0.18, 0.31, 0.40], gap="small")
            for _col, _name, _key in zip(
                _filter_cols,
                ["All", "Key indices", "Sector-based indices"],
                ["all", "key", "sector"],
            ):
                with _col:
                    if st.button(
                        _name, key=f"sv_market_filter_{_key}",
                        type="primary" if _filter == _name else "secondary",
                    ):
                        st.session_state.sv_market_index_filter = _name
                        st.rerun()

            _catalogue = INDIAN_INDEX_EXPLORER if _region == "Indian indices" else GLOBAL_INDEX_EXPLORER
            _visible_indexes = [
                item for item in _catalogue
                if (_filter == "All" or (_filter == "Key indices" and item["group"] == "key")
                    or (_filter == "Sector-based indices" and item["group"] == "sector"))
                and (not _index_query or _index_query in item["label"].casefold() or _index_query in item["name"].casefold())
            ]
            _pinned_now = get_dashboard_index_preferences()

            def _render_market_index_group(_items: list[dict[str, str]], _group_title: str) -> None:
                if not _items:
                    return
                st.markdown(f"<div class='sv-market-index-heading'>{_group_title}</div>", unsafe_allow_html=True)
                _quotes: dict[str, dict[str, float | None]] = {}
                with ThreadPoolExecutor(max_workers=8) as _quote_pool:
                    _quote_jobs = {
                        _quote_pool.submit(get_history, _item["symbol"], "5d"): _item
                        for _item in _items
                    }
                    for _job in as_completed(_quote_jobs):
                        _item = _quote_jobs[_job]
                        try:
                            _frame = _job.result()
                            if _frame is None or _frame.empty:
                                _quotes[_item["name"]] = {"last": None, "change": None, "percent": None}
                                continue
                            _close = pd.to_numeric(_frame["Close"], errors="coerce").dropna()
                            if _close.empty:
                                _quotes[_item["name"]] = {"last": None, "change": None, "percent": None}
                                continue
                            _last_value = float(_close.iloc[-1])
                            if len(_close) > 1 and float(_close.iloc[-2]) != 0:
                                _difference = _last_value - float(_close.iloc[-2])
                                _percentage = _difference / float(_close.iloc[-2]) * 100.0
                            else:
                                _difference = None
                                _percentage = None
                            _quotes[_item["name"]] = {"last": _last_value, "change": _difference, "percent": _percentage}
                        except Exception:
                            _quotes[_item["name"]] = {"last": None, "change": None, "percent": None}

                for _row_no, _item in enumerate(_items):
                    _row = st.columns([0.61, 0.09, 0.30], vertical_alignment="center")
                    with _row[0]:
                        st.markdown(f"<div class='sv-index-name'>{_item['label']}</div>", unsafe_allow_html=True)
                    with _row[1]:
                        _is_pinned = _item["name"] in _pinned_now
                        if st.button(
                            " ", icon=":material/push_pin:",
                            type="primary" if _is_pinned else "secondary",
                            key=f"sv_market_pin_row_{_region}_{_item['name']}",
                            help="Unpin from dashboard" if _is_pinned else "Pin to dashboard",
                        ):
                            _ok, _message = toggle_dashboard_index_pin(_item["name"])
                            if _ok:
                                st.rerun()
                            else:
                                st.warning(_message)
                    with _row[2]:
                        _quote = _quotes.get(_item["name"], {})
                        _last_value = _quote.get("last")
                        _difference = _quote.get("change")
                        _percentage = _quote.get("percent")
                        if _last_value is None:
                            st.markdown("<div class='sv-index-quote'>—</div><div class='sv-index-change neutral'>Quote unavailable</div>", unsafe_allow_html=True)
                        else:
                            st.markdown(f"<div class='sv-index-quote'>{_last_value:.2f}</div>", unsafe_allow_html=True)
                            if _difference is None or _percentage is None:
                                st.markdown("<div class='sv-index-change neutral'>Change unavailable</div>", unsafe_allow_html=True)
                            else:
                                _direction = "positive" if _difference >= 0 else "negative"
                                st.markdown(
                                    f"<div class='sv-index-change {_direction}'>{_difference:+.2f} ({_percentage:+.2f}%)</div>",
                                    unsafe_allow_html=True,
                                )
                    st.markdown("<div class='sv-index-divider'></div>", unsafe_allow_html=True)

            if not _visible_indexes:
                st.info("No indices match this search and filter.")
            elif _filter == "All":
                _key_items = [item for item in _visible_indexes if item["group"] == "key"]
                _sector_items = [item for item in _visible_indexes if item["group"] == "sector"]
                _render_market_index_group(_key_items, "Key indices")
                _render_market_index_group(_sector_items, "Sector-based indices")
            elif _filter == "Key indices":
                _render_market_index_group(_visible_indexes, "Key indices")
            else:
                _render_market_index_group(_visible_indexes, "Sector-based indices")
    elif dashboard_view == "Market heatmap":
        panel("Market heatmap", "All loaded constituents are shown. Verified market caps determine tile area in the main map; companies with unavailable market caps appear in a separate equal-tile panel clearly marked as not to scale.")
        source_mode = segmented_choice("Heatmap source", ["Selected index", "My watchlist"], "Selected index", "market_heatmap_source")
        heat_symbols: list[str] = []
        selected_index = None
        index_symbol = None
        if source_mode == "Selected index":
            with st.spinner("Loading the supported index list and latest provider quotes…"):
                heatmap_index_symbols: dict[str, str] = {}
                for _index_category, _category_items in INDEX_CATALOG.items():
                    for _available_name in get_heatmap_available_indices(_index_category):
                        _available_symbol = _category_items.get(_available_name)
                        if _available_symbol:
                            heatmap_index_symbols[_available_name] = _available_symbol

                heatmap_index_quotes: dict[str, tuple[float | None, float | None, float | None]] = {}
                with ThreadPoolExecutor(max_workers=8) as _index_quote_pool:
                    _quote_jobs = {
                        _index_quote_pool.submit(get_index_quote_summary, _symbol): _name
                        for _name, _symbol in heatmap_index_symbols.items()
                    }
                    for _job in as_completed(_quote_jobs):
                        _name = _quote_jobs[_job]
                        try:
                            heatmap_index_quotes[_name] = _job.result()
                        except Exception:
                            heatmap_index_quotes[_name] = (None, None, None)

            index_names = list(heatmap_index_symbols.keys())
            heatmap_index_labels: dict[str, str] = {}
            for _name in index_names:
                _latest, _change, _percent = heatmap_index_quotes.get(_name, (None, None, None))
                if _latest is None:
                    heatmap_index_labels[_name] = f"{_name} · Quote unavailable"
                elif _change is None or _percent is None:
                    heatmap_index_labels[_name] = f"{_name} · {_latest:,.2f} · Change unavailable"
                else:
                    heatmap_index_labels[_name] = f"{_name} · {_latest:,.2f} · {_change:+,.2f} ({_percent:+.2f}%)"

            if not index_names:
                st.warning("No indices currently have a complete, retrievable constituent list. Use a saved watchlist or retry after the index-membership feed updates.")
            else:
                _stored_heatmap_index = st.session_state.get("heatmap_selected_index")
                if _stored_heatmap_index not in index_names:
                    st.session_state.pop("heatmap_selected_index", None)
                    _stored_heatmap_index = None
                _default_heatmap_index = _stored_heatmap_index if _stored_heatmap_index in index_names else ("NIFTY 50" if "NIFTY 50" in index_names else index_names[0])
                _heatmap_selector_options: list[dict[str, str]] = []
                for _name in index_names:
                    _latest, _change, _percent = heatmap_index_quotes.get(_name, (None, None, None))
                    if _latest is None:
                        _heatmap_selector_options.append({"name": _name, "last": "—", "change_text": "Quote unavailable", "direction": "neutral"})
                    else:
                        _direction = "positive" if _change is not None and _change >= 0 else "negative" if _change is not None else "neutral"
                        _change_text = (f"{_change:+,.2f} ({_percent:+.2f}%)" if _change is not None and _percent is not None else "Change unavailable")
                        _heatmap_selector_options.append({"name": _name, "last": f"{_latest:,.2f}", "change_text": _change_text, "direction": _direction})
                selected_index = render_index_quote_selector(
                    _heatmap_selector_options, _default_heatmap_index,
                    key="sv_heatmap_quote_index_selector",
                )
                st.session_state["heatmap_selected_index"] = selected_index
                index_symbol = heatmap_index_symbols.get(selected_index)
                heat_symbols = get_index_constituents(selected_index, index_symbol) if index_symbol else []
                expected = EXPECTED_INDEX_CONSTITUENTS.get(selected_index)
                if selected_index == "NIFTY 500" and len(heat_symbols) != 500:
                    st.error(f"NIFTY 500 heatmap requires all 500 constituents. Current complete list: {len(heat_symbols)}. This index is unavailable until all 500 are provided.")
                    heat_symbols = []
        else:
            names = db_get_watchlist_names()
            selected_watchlist = st.selectbox("Choose watchlist", names, key="market_heatmap_watchlist")
            saved_for_heat = db_get_watchlist(selected_watchlist)
            heat_symbols = saved_for_heat.symbol.tolist()
            if not heat_symbols:
                st.info("This watchlist is empty. Add stocks in the Watchlist tab to populate its heatmap.")

        heat_period_options = ["1D", "1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom"]
        heat_period_label = segmented_choice(
            "Period", heat_period_options, "1M", "market_heatmap_period"
        )
        heat_custom_start = None
        heat_custom_end = None
        heat_custom_valid = True

        if heat_period_label == "Custom":
            _heat_default_end = datetime.now().date()
            _heat_default_start = _heat_default_end - timedelta(days=365)
            _heat_custom_dates = st.date_input(
                "Custom heatmap date range",
                value=(_heat_default_start, _heat_default_end),
                key="sv_heatmap_custom_dates",
            )
            if isinstance(_heat_custom_dates, (tuple, list)) and len(_heat_custom_dates) == 2:
                heat_custom_start, heat_custom_end = _heat_custom_dates
                if heat_custom_start > heat_custom_end:
                    st.warning("The custom start date must be on or before the end date.")
                    heat_custom_valid = False
            else:
                st.info("Select both a start date and an end date for the custom heatmap range.")
                heat_custom_valid = False

            if heat_custom_valid:
                _custom_days = (heat_custom_end - heat_custom_start).days
                heat_interval = "1d" if _custom_days <= 730 else "1wk"
                heat_period = "custom"
            else:
                heat_interval = "1d"
                heat_period = "custom"
        else:
            # Weekly bars keep long multi-constituent requests responsive.
            heat_period, heat_interval = {
                "1D": ("5d", "1d"),
                "1W": ("1mo", "1d"),
                "1M": ("3mo", "1d"),
                "3M": ("6mo", "1d"),
                "6M": ("1y", "1d"),
                "1Y": ("2y", "1d"),
                "3Y": ("5y", "1wk"),
                "5Y": ("10y", "1wk"),
                "All": ("max", "1wk"),
            }[heat_period_label]

        heat_symbols = list(dict.fromkeys(heat_symbols))
        heat_rows = []
        if heat_symbols and heat_custom_valid:
            with st.spinner(f"Loading {len(heat_symbols)} heatmap constituents…"):
                close_frame = get_bulk_heatmap_closes(
                    tuple(heat_symbols),
                    heat_period,
                    heat_interval,
                    start_date=str(heat_custom_start) if heat_custom_start is not None else None,
                    end_date=str(heat_custom_end) if heat_custom_end is not None else None,
                )
                # Use NSE's official end-of-day MCAP report as the primary source
                # for shares in issue and market capitalisation. Kotak Neo continues
                # to supply the latest quote used for an updated intraday estimate.
                nse_market_cap_map, nse_market_cap_date, nse_market_cap_status = get_nse_market_cap_master()
                nse_pe_map, nse_pe_date, nse_pe_status = get_nse_company_pe_master()
                # Company name/sector and fallback fundamentals are still loaded
                # independently. A missing Yahoo record no longer blocks official
                # NSE market-cap coverage for an NSE-listed constituent.
                info_map: dict[str, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=6) as pool:
                    futures = {pool.submit(get_company_info, ticker): ticker for ticker in heat_symbols}
                    for future in as_completed(futures):
                        ticker = futures[future]
                        try:
                            info_map[ticker] = future.result() or {}
                        except Exception:
                            info_map[ticker] = {}

                # Yahoo classification is used immediately when available. For
                # missing sector/industry fields, fill from NSE's official
                # quote-equity classification endpoint and cache per symbol.
                nse_classification_map: dict[str, dict[str, str]] = {}
                nse_symbol_map = {
                    ticker: resolve_nse_security_for_stock(ticker, info_map.get(ticker, {})).get("symbol", "")
                    for ticker in heat_symbols
                }
                classification_lookup_symbols = [
                    ticker for ticker in heat_symbols
                    if nse_symbol_map.get(ticker) and (
                        _classification_text(info_map.get(ticker, {}).get("sector")) == ""
                        or _classification_text(info_map.get(ticker, {}).get("industry")) == ""
                    )
                ]
                if classification_lookup_symbols:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        class_futures = {
                            pool.submit(get_nse_company_classification, nse_symbol_map[ticker]): ticker
                            for ticker in classification_lookup_symbols
                        }
                        for future in as_completed(class_futures):
                            ticker = class_futures[future]
                            try:
                                nse_classification_map[ticker] = future.result() or {}
                            except Exception:
                                nse_classification_map[ticker] = {}

                for ticker in heat_symbols:
                    hist_close = close_frame[ticker].dropna() if ticker in close_frame.columns else pd.Series(dtype=float)
                    info = info_map.get(ticker, {})
                    history_last_price = float(hist_close.iloc[-1]) if len(hist_close) else np.nan
                    # get_company_info overlays Kotak's current quote when available.
                    latest_price = next((
                        value for value in (
                            safe_num(info.get("currentPrice")),
                            safe_num(info.get("regularMarketPrice")),
                            history_last_price,
                        ) if np.isfinite(value) and value > 0
                    ), np.nan)
                    period_return = heatmap_period_return(
                        hist_close,
                        heat_period_label,
                        custom_start=heat_custom_start,
                        custom_end=heat_custom_end,
                    )
                    ticker_base = nse_symbol_map.get(ticker, "")
                    # BSE numeric scrip codes are cross-referenced through NSE's
                    # equity master before looking up NSE daily reports.
                    nse_cap_record = nse_market_cap_map.get(ticker_base, {}) if ticker_base else {}
                    market_cap, market_cap_source = resolve_heatmap_market_cap(
                        info, latest_price, nse_record=nse_cap_record
                    )
                    market_cap_available = bool(np.isfinite(market_cap) and market_cap > 0)
                    company_name = (
                        info.get("shortName") or info.get("longName")
                        or nse_cap_record.get("security_name") or ticker
                    )
                    classification = resolve_company_classification(
                        info, nse_classification_map.get(ticker, {})
                    )
                    nse_pe_record = nse_pe_map.get(ticker_base, {}) if ticker_base else {}
                    company_pe, company_pe_source = resolve_company_trailing_pe(
                        info, latest_price, nse_pe_record=nse_pe_record, nse_mcap_record=nse_cap_record
                    )
                    heat_rows.append({
                        "Ticker": ticker.replace(".NS", "").replace(".BO", ""),
                        "Exchange symbol": str(ticker).strip().upper(),
                        "NSE symbol": ticker_base,
                        "Company": company_name,
                        "Macro sector": classification["macro_sector"],
                        "Sector": classification["sector"],
                        "Industry": classification["industry"],
                        "Basic industry": classification["basic_industry"],
                        "Classification source": classification["source"],
                        "Company P/E": company_pe,
                        "Company P/E source": company_pe_source,
                        "P/E data date": str(nse_pe_record.get("report_date") or nse_pe_date or ""),
                        "Return": period_return,
                        "Return %": period_return * 100.0 if np.isfinite(period_return) else np.nan,
                        # Keep the real cap only. Missing caps are NaN and are never
                        # replaced with a median/equal-size placeholder.
                        "Market cap": market_cap,
                        "Market cap (₹ Cr)": market_cap / 10_000_000.0 if market_cap_available else np.nan,
                        "Market cap source": market_cap_source,
                        "Price": latest_price,
                        "Quote available": bool(np.isfinite(latest_price)),
                        "Return available": bool(np.isfinite(period_return)),
                        "Market cap available": market_cap_available,
                    })

        if heat_rows:
            heat_df = pd.DataFrame(heat_rows)
            sector_pe_summary = calculate_group_pe_summary(heat_df, ["Sector"], "Sector P/E")
            industry_pe_summary = calculate_group_pe_summary(heat_df, ["Sector", "Industry"], "Industry P/E")
            sector_pe_lookup = (
                dict(zip(sector_pe_summary["Sector"], sector_pe_summary["Sector P/E"]))
                if not sector_pe_summary.empty else {}
            )
            industry_pe_lookup = (
                {(row["Sector"], row["Industry"]): row["Industry P/E"]
                 for _, row in industry_pe_summary.iterrows()}
                if not industry_pe_summary.empty else {}
            )
            # Keep the most recently calculated industry peer benchmarks in
            # the user's session so the individual stock Fundamentals card
            # can show the same peer-group metric when the stock is opened.
            st.session_state["sv_heatmap_industry_pe_lookup"] = {
                (normalize_industry_lookup_key(row["Sector"]), normalize_industry_lookup_key(row["Industry"])): {
                    "pe": safe_num(row["Industry P/E"]),
                    "coverage": int(row["P/E coverage"]),
                    "stocks": int(row["Stocks"]),
                }
                for _, row in industry_pe_summary.iterrows()
                if str(row["Sector"]).strip() and str(row["Industry"]).strip()
            }
            # Also persist an industry-name-only lookup. Stock detail providers
            # sometimes label the same industry under a different parent sector;
            # the exact (sector, industry) lookup can then miss a valid heatmap PE.
            industry_name_summary = calculate_group_pe_summary(heat_df, ["Industry"], "Industry P/E")
            st.session_state["sv_heatmap_industry_pe_by_name_lookup"] = {
                normalize_industry_lookup_key(row["Industry"]): {
                    "pe": safe_num(row["Industry P/E"]),
                    "coverage": int(row["P/E coverage"]),
                    "stocks": int(row["Stocks"]),
                }
                for _, row in industry_name_summary.iterrows()
                if str(row["Industry"]).strip() and str(row["Industry"]).strip().casefold() not in {"unclassified", "nan", "none"}
            }
            # Persist the sector roll-up too, so stock detail pages can display
            # the same sector P/E even after navigation away from the heatmap.
            st.session_state["sv_heatmap_sector_pe_lookup"] = {
                normalize_industry_lookup_key(row["Sector"]): {
                    "pe": safe_num(row["Sector P/E"]),
                    "coverage": int(row["P/E coverage"]),
                    "stocks": int(row["Stocks"]),
                }
                for _, row in sector_pe_summary.iterrows()
                if str(row["Sector"]).strip()
            }
            # Keep the exact classification used when each peer group was
            # calculated. Stock detail reuses this mapping to avoid Yahoo/NSE
            # naming differences breaking the industry-P/E lookup.
            _heatmap_stock_classification_lookup = {}
            for _, _classification_row in heat_df.iterrows():
                _classification_payload = {
                    "macro_sector": str(_classification_row["Macro sector"]),
                    "sector": str(_classification_row["Sector"]),
                    "industry": str(_classification_row["Industry"]),
                    "basic_industry": str(_classification_row["Basic industry"]),
                    "source": str(_classification_row["Classification source"]),
                }
                for _symbol_key in (
                    str(_classification_row.get("Exchange symbol") or "").strip().upper(),
                    str(_classification_row.get("NSE symbol") or "").strip().upper(),
                    str(_classification_row["Ticker"]).strip().upper(),
                ):
                    if _symbol_key:
                        _heatmap_stock_classification_lookup[_symbol_key] = _classification_payload
            st.session_state["sv_heatmap_stock_classification_lookup"] = _heatmap_stock_classification_lookup
            heat_df["Sector P/E"] = heat_df["Sector"].map(sector_pe_lookup)
            heat_df["Industry P/E"] = [
                industry_pe_lookup.get((row["Sector"], row["Industry"]), np.nan)
                for _, row in heat_df.iterrows()
            ]
            # Persist the completed peer benchmarks directly by security symbol.
            # This prevents stock detail from losing a valid heatmap P/E because
            # a Yahoo/NSE classification label differs by punctuation/spelling.
            st.session_state["sv_heatmap_stock_peer_pe_lookup"] = build_heatmap_stock_peer_pe_lookup(heat_df)
            expected_total = len(heat_symbols)
            quote_count = int(heat_df["Quote available"].sum())
            return_count = int(heat_df["Return available"].sum())
            cap_count = int(heat_df["Market cap available"].sum())
            st.markdown(
                f"**Constituents loaded: {len(heat_df):,} / {expected_total:,}** · "
                f"Quotes: {quote_count:,} · {heat_period_label} returns: {return_count:,} · "
                f"Market-cap values: {cap_count:,}"
            )
            st.caption(
                f"Market-cap reference: {nse_market_cap_status}. "
                "NSE issue size is multiplied by the latest available price where possible; "
                "otherwise the official NSE reported market cap is used. Yahoo/provider data is a fallback."
            )
            st.caption(
                f"Company P/E reference: {nse_pe_status}. "
                "NSE daily Symbol P/E is preferred and adjusted from the report close to the latest quote; "
                "provider trailing EPS/P-E is used only when the NSE report has no value."
            )
            classified_count = int((heat_df["Sector"] != "Unclassified").sum())
            industry_count = int((heat_df["Industry"] != "Unclassified").sum())
            nse_classified_count = int(heat_df["Classification source"].str.contains("NSE official", na=False).sum())
            st.markdown(
                f"**Classification coverage:** {classified_count:,}/{len(heat_df):,} sectors · "
                f"{industry_count:,}/{len(heat_df):,} industries · "
                f"{nse_classified_count:,} with NSE classification data"
            )
            st.caption(
                "Sector and industry labels prefer NSE's company classification when fetched; "
                "Yahoo Finance is used where NSE classification is unavailable. Industry P/E is "
                "calculated for this selected index/watchlist universe, not the entire exchange."
            )
            valuation_tab_sector, valuation_tab_industry = st.tabs(["Sector P/E", "Industry P/E"])
            with valuation_tab_sector:
                if sector_pe_summary.empty:
                    st.info("Sector P/E is unavailable because usable market-cap and trailing-earnings data is missing.")
                else:
                    sv_dataframe(
                        sector_pe_summary, width="stretch", hide_index=True,
                        column_config={
                            "Coverage %": st.column_config.NumberColumn(format="%.1f%%"),
                            "Covered market cap (₹ Cr)": st.column_config.NumberColumn(format="₹%,.2f Cr"),
                            "TTM earnings (₹ Cr)": st.column_config.NumberColumn(format="₹%,.2f Cr"),
                            "Sector P/E": st.column_config.NumberColumn(format="%.2f×"),
                        },
                    )
            with valuation_tab_industry:
                if industry_pe_summary.empty:
                    st.info("Industry P/E is unavailable because usable market-cap and trailing-earnings data is missing.")
                else:
                    sv_dataframe(
                        industry_pe_summary, width="stretch", hide_index=True,
                        column_config={
                            "Coverage %": st.column_config.NumberColumn(format="%.1f%%"),
                            "Covered market cap (₹ Cr)": st.column_config.NumberColumn(format="₹%,.2f Cr"),
                            "TTM earnings (₹ Cr)": st.column_config.NumberColumn(format="₹%,.2f Cr"),
                            "Industry P/E": st.column_config.NumberColumn(format="%.2f×"),
                        },
                    )
            if selected_index == "NIFTY 500" and len(heat_df) != 500:
                st.error("Incomplete NIFTY 500 constituent universe. A partial map is not labelled NIFTY 500.")
            # Treemap area is driven only by verified positive market-cap values.
            # Missing values are excluded from the size calculation rather than
            # silently replaced with the median, which previously made unrelated
            # companies appear to have similar market capitalisations.
            cap_df = heat_df.loc[
                heat_df["Market cap available"]
                & pd.to_numeric(heat_df["Market cap"], errors="coerce").gt(0)
            ].copy()
            missing_cap_count = int(len(heat_df) - len(cap_df))
            if not cap_df.empty:
                plot_returns = pd.to_numeric(cap_df["Return %"], errors="coerce").fillna(0.0)
                return_labels = [
                    f"{value:+.2f}%" if np.isfinite(value)
                    else ("Insufficient history" if bool(quote_ok) else "Quote unavailable")
                    for value, quote_ok in zip(cap_df["Return %"], cap_df["Quote available"])
                ]
                price_labels = [f"₹{value:,.2f}" if np.isfinite(value) else "Unavailable" for value in cap_df["Price"]]
                cap_labels = [f"₹{value:,.2f} Cr" for value in cap_df["Market cap (₹ Cr)"]]
                cap_total = float(pd.to_numeric(cap_df["Market cap"], errors="coerce").sum())
                cap_share_labels = [
                    f"{(value / cap_total * 100.0):.3f}% of mapped market cap" if cap_total > 0 else "—"
                    for value in pd.to_numeric(cap_df["Market cap"], errors="coerce")
                ]
                customdata = np.column_stack([
                    cap_df["Company"].astype(str), cap_df["Sector"].astype(str),
                    cap_df["Industry"].astype(str),
                    cap_df["Industry P/E"].map(lambda value: f"{value:.2f}×" if np.isfinite(value) else "Unavailable").astype(str),
                    np.array(return_labels, dtype=object), np.array(price_labels, dtype=object),
                    np.array(cap_labels, dtype=object), cap_df["Market cap source"].astype(str),
                    np.array(cap_share_labels, dtype=object),
                ])
                fig = go.Figure(go.Treemap(
                    labels=cap_df["Ticker"], parents=[""] * len(cap_df),
                    values=pd.to_numeric(cap_df["Market cap"], errors="coerce").astype(float),
                    customdata=customdata,
                    marker=dict(colors=plot_returns, colorscale=[[0,"#b83e4a"],[.5,"#323d4d"],[1,"#159b72"]], cmid=0, showscale=True, colorbar=dict(title="Return %")),
                    texttemplate="<b>%{label}</b><br>%{customdata[4]}",
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>%{label}<br>Sector: %{customdata[1]}"
                        "<br>Industry: %{customdata[2]}<br>Industry P/E: %{customdata[3]}"
                        "<br>Market cap: %{customdata[6]}<br>Mapped market-cap share: %{customdata[8]}"
                        "<br>Cap source: %{customdata[7]}<br>Return: %{customdata[4]}"
                        "<br>Price: %{customdata[5]}<extra></extra>"
                    ),
                    tiling=dict(packing="squarify", pad=3),
                ))
                fig.update_layout(height=650, margin=dict(l=8,r=8,t=12,b=8), paper_bgcolor=C["surface"], plot_bgcolor=C["surface"], autosize=True)
                render_chart(fig, width="stretch", config={"displayModeBar": False})
                st.caption(
                    f"Tile area is proportional to verified market capitalisation for {len(cap_df):,} companies. "
                    f"{missing_cap_count:,} companies without a verified cap are excluded from tile sizing, not assigned a fabricated weight."
                )
            else:
                st.warning(
                    "A market-cap-proportional heatmap cannot be drawn because no verified market-cap values were returned. "
                    "Check the fundamentals provider rather than assigning artificial tile sizes."
                )
            if missing_cap_count:
                # Keep all loaded index/watchlist constituents visible. Unknown market
                # caps must not be assigned invented weights in the proportional map,
                # so render them in a separate equal-tile panel with an explicit warning.
                missing_df = heat_df.loc[~heat_df["Market cap available"]].copy()
                missing_returns = pd.to_numeric(missing_df["Return %"], errors="coerce")
                missing_return_labels = [
                    f"{value:+.2f}%" if np.isfinite(value)
                    else ("Insufficient history" if bool(quote_ok) else "Quote unavailable")
                    for value, quote_ok in zip(missing_df["Return %"], missing_df["Quote available"])
                ]
                missing_price_labels = [
                    f"₹{value:,.2f}" if np.isfinite(value) else "Unavailable"
                    for value in missing_df["Price"]
                ]
                missing_customdata = np.column_stack([
                    missing_df["Company"].astype(str),
                    missing_df["Sector"].astype(str),
                    missing_df["Industry"].astype(str),
                    missing_df["Industry P/E"].map(lambda value: f"{value:.2f}×" if np.isfinite(value) else "Unavailable").astype(str),
                    np.array(missing_return_labels, dtype=object),
                    np.array(missing_price_labels, dtype=object),
                    missing_df["Market cap source"].astype(str),
                ])
                st.markdown("**Companies included, but market cap unavailable**")
                missing_fig = go.Figure(go.Treemap(
                    labels=missing_df["Ticker"],
                    parents=[""] * len(missing_df),
                    # Equal values are used only inside this separate panel to make
                    # every unknown-cap constituent visible; they are NOT market-cap
                    # estimates and are never mixed with verified-cap tiles.
                    values=np.ones(len(missing_df), dtype=float),
                    customdata=missing_customdata,
                    marker=dict(
                        colors=missing_returns.fillna(0.0),
                        colorscale=[[0,"#b83e4a"],[.5,"#323d4d"],[1,"#159b72"]],
                        cmid=0,
                        showscale=False,
                    ),
                    texttemplate="<b>%{label}</b><br>%{customdata[4]}",
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>%{label}<br>Sector: %{customdata[1]}"
                        "<br>Industry: %{customdata[2]}<br>Industry P/E: %{customdata[3]}"
                        "<br>Market cap: Unavailable"
                        "<br>Cap data status: %{customdata[6]}"
                        "<br>Return: %{customdata[4]}<br>Price: %{customdata[5]}<extra></extra>"
                    ),
                    tiling=dict(packing="squarify", pad=3),
                ))
                missing_fig.update_layout(
                    height=460,
                    margin=dict(l=8, r=8, t=8, b=8),
                    paper_bgcolor=C["surface"],
                    plot_bgcolor=C["surface"],
                    autosize=True,
                )
                render_chart(missing_fig, width="stretch", config={"displayModeBar": False})
                st.caption(
                    f"All {len(heat_df):,} loaded constituents are represented across the heatmap panels. "
                    f"The {missing_cap_count:,} tiles above have equal display sizes for visibility only; "
                    "their areas do not represent market capitalisation."
                )
            if st.checkbox("Show constituent list", value=False, key="sv_heatmap_show_constituents"):
                sv_dataframe(
                    heat_df[["Company", "Ticker", "Macro sector", "Sector", "Industry", "Basic industry", "Classification source", "Price", "Market cap (₹ Cr)", "Market cap source", "Company P/E", "Sector P/E", "Industry P/E", "Company P/E source", "P/E data date", "Return %", "Quote available", "Return available"]],
                    width="stretch", hide_index=True,
                    column_config={
                        "Price": st.column_config.NumberColumn(format="₹%.2f"),
                        "Market cap (₹ Cr)": st.column_config.NumberColumn(format="₹%,.2f Cr"),
                        "Company P/E": st.column_config.NumberColumn(format="%.2f×"),
                        "Sector P/E": st.column_config.NumberColumn(format="%.2f×"),
                        "Industry P/E": st.column_config.NumberColumn(format="%.2f×"),
                        "Return %": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )
        elif source_mode == "Selected index" and not heat_symbols:
            st.info("This index does not currently have a complete constituent list available for a heatmap. It has been excluded from the supported-index selector.")
        st.caption("Heatmaps use the full membership feed. NIFTY 500 is shown only when all 500 constituents are returned.")


# =============================================================================
# 2. EXPLORE STOCKS
# =============================================================================
elif page == "Explore Stocks":
    # Company research follows the quote header, company-specific tabs,
    # main price chart/actions, then the two-column market snapshot and fundamentals.
    # Other app pages remain
    # available from the Stocks navigation menu.
    # The global search at the top of the application is the single stock
    # selector. Do not render a second, redundant "Exchange ticker" input here.
    try:
        raw_symbol = normalize_symbol(DEFAULT_SYMBOL)
    except ValueError:
        raw_symbol = ""
    if raw_symbol:
        base_symbol = raw_symbol.rsplit(".", 1)[0] if raw_symbol.endswith((".NS", ".BO")) else raw_symbol
        default_exchange = "BSE" if raw_symbol.endswith(".BO") else "NSE"
        last_explore_symbol = st.session_state.get("sv_explore_last_symbol")
        if last_explore_symbol != raw_symbol:
            st.session_state.sv_explore_exchange = default_exchange
            st.session_state.sv_explore_last_symbol = raw_symbol
        elif st.session_state.get("sv_explore_exchange") not in {"NSE", "BSE"}:
            st.session_state.sv_explore_exchange = default_exchange
        header_left, header_right = st.columns([6.2, .8], gap="medium")
        with header_left:
            info = get_company_info(raw_symbol)
            company_name = info.get("longName") or info.get("shortName") or base_symbol
            # No empty back-button/logo placeholder beside the company name.
            st.markdown(f"<div style='font-size:1.35rem;font-weight:850;letter-spacing:-.03em'>{company_name}</div>", unsafe_allow_html=True)
        selected_exchange = "BSE" if raw_symbol.endswith(".BO") else "NSE"
        st.session_state.sv_explore_exchange = selected_exchange
        exchange_symbol = raw_symbol
        info = get_company_info(exchange_symbol) or info
        ticker_obj = yf.Ticker(exchange_symbol)
        header_frame = get_history(exchange_symbol, "5d")
        _live_market_quote = get_market_quote(exchange_symbol)
        _live_ltp = safe_num(_live_market_quote.get("ltp")) if _live_market_quote else np.nan
        header_price = _live_ltp if np.isfinite(_live_ltp) else (float(header_frame.Close.iloc[-1]) if not header_frame.empty else safe_num(info.get("regularMarketPrice")))
        header_prev = safe_num(_live_market_quote.get("close")) if _live_market_quote else np.nan
        if not np.isfinite(header_prev):
            header_prev = float(header_frame.Close.iloc[-2]) if len(header_frame) > 1 else safe_num(info.get("regularMarketPreviousClose"))
        header_change = (header_price / header_prev - 1) if np.isfinite(header_price) and np.isfinite(header_prev) and header_prev else np.nan
        header_symbol_saved = exchange_symbol.upper() in db_get_all_saved_watch_symbols()
        with header_right:
            with st.container(key="sv_stock_header_bookmark_saved" if header_symbol_saved else "sv_stock_header_bookmark_unsaved"):
                if st.button(
                    " ",
                    key="sv_stock_header_bookmark_button",
                    help="Manage this stock in your watchlists",
                    width="content",
                ):
                    _open_watchlist_picker(exchange_symbol, company_name, source="stock_header")
                    st.rerun()
        price_color = C["green"] if np.isfinite(header_change) and header_change >= 0 else C["red"]
        st.markdown(
            f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin:5px 0 13px'>"
            f"<span style='color:{C['muted']};font-size:11px;font-weight:800'>{exchange_symbol}</span>"
            f"<span style='font-size:1.55rem;font-weight:800;font-family:DM Mono,monospace'>{inr(header_price)}</span>"
            f"<span style='color:{price_color};font-weight:750'>{pct(header_change)}</span></div>",
            unsafe_allow_html=True,
        )
        _visible_price_source = (
            str((_live_market_quote or {}).get("data_source") or "").strip()
            or str((header_frame.attrs or {}).get("data_source") or "").strip()
            or str(info.get("_market_data_provider") or "Provider unavailable").strip()
        )
        st.caption(f"Market data source: {_visible_price_source}")

        # Streamlit widget state must be changed in a callback (before the next
        # script run), never after the radio widget with this key is instantiated.
        def _set_stock_detail_tab(tab_name: str) -> None:
            st.session_state["sv_stock_detail_tab"] = tab_name

        forced_etf_symbol = str(
            st.session_state.get("sv_explore_forced_etf_symbol") or ""
        ).upper()
        is_etf = (
            forced_etf_symbol == exchange_symbol.upper()
            or is_etf_instrument(exchange_symbol, info, company_name, ticker_obj)
        )
        stock_sections = (
            ["Overview", "Chart", "Technicals", "Constituents", "News"]
            if is_etf
            else ["Overview", "Chart", "Research", "Technicals", "Financials", "Shareholding", "News", "Events"]
        )
        if st.session_state.get("sv_stock_detail_tab") not in stock_sections:
            # Reset removed legacy destinations such as F&O when an existing
            # Streamlit session upgrades to this version.
            st.session_state.sv_stock_detail_tab = "Overview"
        # Native Streamlit buttons keep tab highlight and page content on one
        # canonical session-state value. No iframe/component value is involved.
        current_detail_tab = st.session_state.get("sv_stock_detail_tab", "Overview")
        if current_detail_tab not in stock_sections:
            current_detail_tab = "Overview"
            st.session_state["sv_stock_detail_tab"] = current_detail_tab
        active_detail_slug = _slug(current_detail_tab)

        st.markdown(
            f"""
            <style>
            div[class*="st-key-sv_stock_detail_tabs_native"] {{
                display:block!important;width:100%!important;max-width:100%!important;overflow:hidden!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stHorizontalBlock"] {{
                display:flex!important;flex-flow:row nowrap!important;align-items:stretch!important;
                justify-content:flex-start!important;column-gap:22px!important;row-gap:0!important;
                width:max-content!important;min-width:100%!important;max-width:100%!important;
                overflow-x:auto!important;overflow-y:hidden!important;scrollbar-width:none!important;
                padding:0 4px!important;margin:0!important;border:0!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar {{
                display:none!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
                display:block!important;flex:0 0 auto!important;width:max-content!important;
                min-width:max-content!important;max-width:max-content!important;
                padding:0!important;margin:0!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stVerticalBlock"] {{
                display:flex!important;flex-direction:column!important;gap:0!important;
                width:max-content!important;min-width:max-content!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stElementContainer"],
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stButton"] {{
                display:block!important;flex:0 0 auto!important;width:max-content!important;
                min-width:max-content!important;max-width:max-content!important;padding:0!important;margin:0!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stButton"] > button {{
                display:inline-flex!important;align-items:center!important;justify-content:center!important;
                width:max-content!important;min-width:max-content!important;max-width:none!important;
                height:40px!important;min-height:40px!important;padding:0 4px!important;
                border:0!important;border-bottom:2px solid transparent!important;border-radius:0!important;
                background:transparent!important;background-color:transparent!important;
                color:#aebdce!important;font-size:12px!important;font-weight:650!important;
                white-space:nowrap!important;box-shadow:none!important;outline:none!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] div[class*="st-key-sv_stock_detail_tab_item_{active_detail_slug}"] [data-testid="stButton"] > button {{
                background:transparent!important;background-color:transparent!important;
                color:#66c5f4!important;border:0!important;border-bottom:2px solid #168FE0!important;
                box-shadow:none!important;font-weight:800!important;
            }}
            div[class*="st-key-sv_stock_detail_tabs_native"] [data-testid="stButton"] > button:hover {{
                background:rgba(22,143,224,.045)!important;border:0!important;
                border-bottom:2px solid rgba(22,143,224,.55)!important;color:#eaf6ff!important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )

        tab_widths = [max(6, len(tab_name)) for tab_name in stock_sections]
        with st.container(key="sv_stock_detail_tabs_native"):
            tab_columns = st.columns(tab_widths, gap="small")
            for tab_column, tab_name in zip(tab_columns, stock_sections):
                with tab_column:
                    with st.container(key=f"sv_stock_detail_tab_item_{_slug(tab_name)}"):
                        st.button(
                            tab_name,
                            key=f"sv_stock_detail_tab_btn_{_slug(tab_name)}",
                            type="secondary",
                            width="content",
                            on_click=_set_stock_detail_tab,
                            args=(tab_name,),
                        )

        # Read the value after native widget callbacks have executed.
        detail_tab = st.session_state.get("sv_stock_detail_tab", "Overview")
        if detail_tab not in stock_sections:
            detail_tab = "Overview"
            st.session_state["sv_stock_detail_tab"] = detail_tab
        st.markdown("<div style='height:3px;border-bottom:1px solid #2c394b;margin:-5px 0 12px'></div>", unsafe_allow_html=True)

        if detail_tab == "Overview":
            overview_periods = {
                "1D": ("1d", "5m"), "1W": ("5d", "15m"),
                "1M": ("1mo", "1d"), "3M": ("3mo", "1d"),
                "6M": ("6mo", "1d"), "1Y": ("1y", "1d"),
                "3Y": ("3y", "1wk"), "5Y": ("5y", "1wk"), "All": ("max", "1wk"),
            }
            overview_period_key = "sv_stock_overview_period"
            overview_custom_key = f"sv_stock_overview_custom_dates_{_slug(exchange_symbol)}"
            if overview_period_key not in st.session_state:
                st.session_state[overview_period_key] = "5Y"
            _today_overview = datetime.now().date()
            st.session_state.setdefault(overview_custom_key, (_today_overview - timedelta(days=365), _today_overview))
            chart_period = st.session_state.get(overview_period_key, "5Y")
            custom_overview_dates = st.session_state.get(overview_custom_key)
            if chart_period == "Custom Range":
                chart_range, chart_interval = "max", "1d"
            else:
                chart_range, chart_interval = overview_periods.get(chart_period, overview_periods["5Y"])
            price_frame = get_history(exchange_symbol, chart_range, chart_interval)
            st.caption(f"Chart data source: {price_frame.attrs.get('data_source', 'Unavailable')}")
            if chart_period == "Custom Range" and not price_frame.empty and isinstance(custom_overview_dates, (tuple, list)) and len(custom_overview_dates) == 2:
                _start_date, _end_date = custom_overview_dates
                if _start_date <= _end_date:
                    _overview_index = pd.DatetimeIndex(pd.to_datetime(price_frame.index, errors="coerce"))
                    if _overview_index.tz is not None:
                        _overview_index = _overview_index.tz_localize(None)
                    price_frame = price_frame.copy()
                    price_frame.index = _overview_index
                    price_frame = price_frame.loc[(price_frame.index.date >= _start_date) & (price_frame.index.date <= _end_date)]
            if chart_period == "1W" and not price_frame.empty:
                _week_days = list(dict.fromkeys(pd.DatetimeIndex(price_frame.index).date))[-5:]
                price_frame = price_frame.loc[pd.Index(price_frame.index.date).isin(_week_days)]
            control, return_col = st.columns([3.0, 1.0])
            if not price_frame.empty:
                chart_return = selected_period_return(price_frame, chart_period, info.get("regularMarketPreviousClose"))
                return_color = C["green"] if np.isfinite(chart_return) and chart_return >= 0 else C["red"]
                with return_col:
                    st.markdown(f"<div style='text-align:right;font-size:10px;color:{C['muted']};font-weight:800'>{chart_period} RETURN</div><div style='text-align:right;color:{return_color};font-weight:800'>{pct(chart_return)}</div>", unsafe_allow_html=True)
                price_color = "#21bd82" if np.isfinite(chart_return) and chart_return >= 0 else "#ef626d"
                price_fill = "rgba(33,189,130,0.18)" if np.isfinite(chart_return) and chart_return >= 0 else "rgba(239,98,109,0.16)"
                price_fig = go.Figure(go.Scatter(
                    x=price_frame.index, y=price_frame.Close, mode="lines", name="Price",
                    line=dict(color=price_color, width=2), fill="tozeroy",
                    fillcolor=price_fill, connectgaps=False,
                    hovertemplate="%{x|%d %b %Y %H:%M}<br>₹%{y:,.2f}<extra></extra>"))
                price_range = _dynamic_price_range(price_frame.Close.to_numpy())
                price_fig.update_layout(title=None, height=310, showlegend=False,
                    margin=dict(l=10,r=10,t=12,b=16), xaxis_rangeslider_visible=False,
                    yaxis_title=None, xaxis_title=None)
                if price_range:
                    price_fig.update_yaxes(range=price_range, autorange=False, rangemode="normal")
                render_chart(chart_layout(price_fig, 310, False), width="stretch", config={"displayModeBar": False})
            else:
                st.info("Historical price chart is unavailable for this exchange/symbol.")
            # Intrinsic overall strip length; each period segment is sized by its label.
            overview_period_options = ["1D", "1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom Range"]
            selected_overview_period = _render_intrinsic_tabs(
                options=overview_period_options,
                selected=st.session_state.get(overview_period_key, chart_period),
                key=overview_period_key,
                tab_height=32,
            )
            if selected_overview_period in overview_period_options and selected_overview_period != st.session_state.get(overview_period_key, chart_period):
                st.session_state[overview_period_key] = selected_overview_period
                st.rerun()
            if st.session_state.get(overview_period_key) == "Custom Range":
                st.date_input("Custom chart range", value=custom_overview_dates, key=overview_custom_key)

            latest_daily = get_history(exchange_symbol, "1d", "5m")
            one_year = get_history(exchange_symbol, "1y", "1d")
            current_traded_quantity = (
                float(latest_daily.Volume.sum())
                if not latest_daily.empty and "Volume" in latest_daily.columns
                else safe_num(info.get("regularMarketVolume"))
            )
            with st.popover("Set alert", use_container_width=False):
                alert_scope_key = _slug(exchange_symbol)
                alert_panel_key = f"sv_quick_alert_panel_{alert_scope_key}"
                st.markdown(
                    f"""
                    <style>
                    .st-key-{alert_panel_key} {{ width:390px!important;max-width:min(90vw,390px)!important; }}
                    .st-key-{alert_panel_key} .sv-alert-title {{
                        font-size:18px;font-weight:750;color:#eef3f8;padding:2px 0 13px;
                        border-bottom:1px solid #35404c;margin-bottom:12px;
                    }}
                    .st-key-{alert_panel_key} .sv-alert-symbol {{
                        background:#111820;border:1px solid #46515e;border-radius:9px;
                        padding:9px 12px;margin:0 0 16px;line-height:1.5;
                    }}
                    .st-key-{alert_panel_key} .sv-alert-section {{
                        font-size:13px;font-weight:700;color:#e4eaf0;margin:12px 0 8px;
                    }}
                    .st-key-{alert_panel_key} [data-testid="stSelectbox"],
                    .st-key-{alert_panel_key} [data-testid="stNumberInput"],
                    .st-key-{alert_panel_key} [data-testid="stTextInput"] {{ margin-bottom:4px; }}
                    .st-key-{alert_panel_key} [data-testid="stButton"]>button {{
                        min-height:42px;border-radius:9px;font-weight:700;
                    }}
                    .st-key-{alert_panel_key} [data-testid="stSegmentedControl"] {{
                        width:100%!important;max-width:100%!important;
                    }}
                    </style>
                    """,
                    unsafe_allow_html=True,
                )
                with st.container(key=alert_panel_key):
                    st.markdown("<div class='sv-alert-title'>Create new alert</div>", unsafe_allow_html=True)
                    _alert_symbol_short = exchange_symbol.replace(".NS", "").replace(".BO", "")
                    _alert_exchange = "NSE" if exchange_symbol.endswith(".NS") else "BSE" if exchange_symbol.endswith(".BO") else "EQ"
                    _alert_change_color = "#31c48d" if np.isfinite(header_change) and header_change >= 0 else "#f06b78"
                    st.markdown(
                        f"<div class='sv-alert-symbol'><b>{company_name}</b> <span style='color:#94a3b3;font-size:11px'>{_alert_symbol_short} · {_alert_exchange} · EQ</span><br>"
                        f"<span style='color:#bdc7d2;font-size:12px'>{inr(header_price)}</span> "
                        f"<span style='color:{_alert_change_color};font-size:12px;font-weight:700'>{pct(header_change)}</span></div>",
                        unsafe_allow_html=True,
                    )

                    st.markdown("<div class='sv-alert-section'>Based on</div>", unsafe_allow_html=True)
                    _alert_basis_key = f"sv_alert_basis_{alert_scope_key}"
                    _alert_basis = render_alert_choice_buttons(
                        ["Price", "Quantity"],
                        default="Price",
                        key=_alert_basis_key,
                    )
                    _alert_type = "price" if _alert_basis == "Price" else "quantity"
                    _alert_current = header_price if _alert_type == "price" else current_traded_quantity
                    _alert_current_text = inr(_alert_current) if _alert_type == "price" else (
                        f"{int(_alert_current):,}" if _alert_current is not None and np.isfinite(_alert_current) else "Not available"
                    )

                    st.markdown("<div class='sv-alert-section'>Notify me when</div>", unsafe_allow_html=True)
                    _alert_notify_label = "Last traded price" if _alert_type == "price" else "Traded quantity"
                    st.selectbox(
                        "Notify me when", [_alert_notify_label],
                        key=f"sv_alert_notify_{alert_scope_key}_{_alert_type}",
                        label_visibility="collapsed",
                    )
                    st.caption(f"Currently at: {_alert_current_text}")

                    # "Hits" is only offered for price alerts; quantity alerts
                    # are limited to directional thresholds as requested.
                    _alert_condition_options = (
                        ["Moves above", "Moves below"]
                        if _alert_type == "quantity"
                        else ["Moves above", "Moves below", "Hits"]
                    )
                    _alert_condition_key = f"sv_alert_condition_{alert_scope_key}_{_alert_type}"
                    if st.session_state.get(_alert_condition_key) not in _alert_condition_options:
                        st.session_state[_alert_condition_key] = "Moves above"

                    _alert_condition_widths = (
                        [1, 1] if len(_alert_condition_options) == 2 else [1, 1, 0.58]
                    )
                    _alert_condition_label = render_alert_choice_buttons(
                        _alert_condition_options,
                        default="Moves above",
                        key=_alert_condition_key,
                        widths=_alert_condition_widths,
                    )
                    _alert_operator = {
                        "Moves above": "above", "Moves below": "below", "Hits": "hits"
                    }[_alert_condition_label]

                    st.markdown("<div class='sv-alert-section'>Value</div>", unsafe_allow_html=True)
                    _alert_threshold_default = (
                        float(header_price) if _alert_type == "price" and np.isfinite(header_price) and header_price > 0
                        else float(current_traded_quantity) if _alert_type == "quantity" and current_traded_quantity is not None and np.isfinite(current_traded_quantity) and current_traded_quantity > 0
                        else 100.0 if _alert_type == "price" else 1.0
                    )
                    _alert_threshold = st.number_input(
                        "Value",
                        min_value=0.01 if _alert_type == "price" else 1.0,
                        value=_alert_threshold_default,
                        step=0.05 if _alert_type == "price" else 1.0,
                        format="%.2f" if _alert_type == "price" else "%.0f",
                        key=f"sv_alert_threshold_{alert_scope_key}_{_alert_type}",
                        label_visibility="collapsed",
                    )
                    st.caption(
                        f"{abs((_alert_threshold / header_price - 1) * 100):.2f}% from LTP"
                        if _alert_type == "price" and np.isfinite(header_price) and header_price > 0
                        else "Quantity threshold is based on reported traded volume."
                    )
                    _alert_note = st.text_input(
                        "Add a note", placeholder="Add a note (optional)", max_chars=42,
                        key=f"sv_alert_note_{alert_scope_key}", label_visibility="collapsed",
                    )
                    st.caption("Alerts are checked when market data is refreshed.")
                    if st.button("Create alert", key=f"sv_create_quick_alert_{alert_scope_key}", type="primary", width="stretch"):
                        if _alert_type == "quantity" and (_alert_current is None or not np.isfinite(_alert_current)):
                            st.error("Traded quantity is not currently available for this symbol.")
                        else:
                            db_create_alert(
                                exchange_symbol, _alert_type, _alert_operator,
                                float(_alert_threshold), note=_alert_note,
                            )
                            st.success("Alert created and saved to Watchlist.")


            day_frame = latest_daily if not latest_daily.empty else price_frame.tail(1)
            today_high = float(day_frame.High.max()) if not day_frame.empty else np.nan
            today_low = float(day_frame.Low.min()) if not day_frame.empty else np.nan
            open_price = float(day_frame.Open.iloc[0]) if not day_frame.empty else safe_num(info.get("regularMarketOpen"))
            prev_close = safe_num(info.get("regularMarketPreviousClose"))
            if not np.isfinite(prev_close) and len(price_frame) > 1: prev_close = float(price_frame.Close.iloc[-2])
            total_volume = float(day_frame.Volume.sum()) if not day_frame.empty else np.nan
            if not latest_daily.empty and latest_daily.Volume.sum() > 0:
                typical = (latest_daily.High + latest_daily.Low + latest_daily.Close) / 3
                avg_traded = float((typical * latest_daily.Volume).sum() / latest_daily.Volume.sum())
                last_bar_volume = float(latest_daily.Volume.iloc[-1])
                last_time = pd.Timestamp(latest_daily.index[-1]).strftime("%d %b %Y · %H:%M")
            else:
                avg_traded, last_bar_volume = np.nan, np.nan
                last_time = pd.Timestamp(price_frame.index[-1]).strftime("%d %b %Y") if not price_frame.empty else "—"
            traded_value = avg_traded * total_volume if np.isfinite(avg_traded) and np.isfinite(total_volume) else np.nan
            week_high = safe_num(info.get("fiftyTwoWeekHigh")); week_low = safe_num(info.get("fiftyTwoWeekLow"))
            if not np.isfinite(week_high) and not one_year.empty: week_high = float(one_year.High.max())
            if not np.isfinite(week_low) and not one_year.empty: week_low = float(one_year.Low.min())
            st.markdown("---")
            left, right = st.columns([1.05, 1.0], gap="large")
            with left:
                st.markdown("<div style='color:#35a9e8;font-weight:750;margin-bottom:14px'>Live market snapshot</div>", unsafe_allow_html=True)
                a,b=st.columns(2); a.markdown(f"**Today's low**\n\n{inr(today_low)}"); b.markdown(f"**Today's high**\n\n{inr(today_high)}")
                st.markdown(range_bar_html(header_price,today_low,today_high,"Today's range"),unsafe_allow_html=True)
                a,b=st.columns(2); a.markdown(f"**52 weeks low**\n\n{inr(week_low)}"); b.markdown(f"**52 weeks high**\n\n{inr(week_high)}")
                st.markdown(range_bar_html(header_price,week_low,week_high,"52-week range"),unsafe_allow_html=True)
                a,b=st.columns(2); a.markdown(f"**Open**\n\n{inr(open_price)}"); b.markdown(f"**Prev. close**\n\n{inr(prev_close)}")
                a,b=st.columns(2); a.markdown(f"**Average traded price***\n\n{inr(avg_traded)}"); b.markdown(f"**Volume (shares)**\n\n{short_count(total_volume)}")
                a,b=st.columns(2); a.markdown(f"**Price range**\n\n{inr(today_low)} – {inr(today_high)}"); b.markdown(f"**Total traded value***\n\n₹{short_num(traded_value)}")
                a,b=st.columns(2); a.markdown(f"**Last traded date**\n\n{last_time}"); b.markdown(f"**Last bar quantity**\n\n{short_count(last_bar_volume)}")
            with right:
                if is_etf:
                    st.markdown(
                        "<div style='color:#35a9e8;font-weight:750;margin-bottom:14px'>Fundamentals</div>",
                        unsafe_allow_html=True,
                    )
                    etf_profile = get_etf_profile_data(exchange_symbol, company_name)
                    etf_profile_items = [
                        ("AUM", etf_profile["aum_display"], "aum"),
                        ("Expense ratio", etf_profile["expense_ratio_display"], "expense"),
                        ("Tracking error", etf_profile["tracking_error_display"], "tracking"),
                        ("Main Category", html_escape(etf_profile["main_category"]), "category"),
                        ("NAV Date", html_escape(etf_profile["nav_date"]), "nav-date"),
                        ("NAV", etf_profile["nav_display"], "nav"),
                        ("Benchmark index", html_escape(etf_profile["benchmark_index"]), "benchmark"),
                    ]
                    profile_html = [
                        "<div class='sv-etf-profile-grid'>"
                    ]
                    for label, value, kind in etf_profile_items:
                        full = " sv-etf-profile-full" if kind == "benchmark" else ""
                        profile_html.append(
                            f"<div class='sv-etf-profile-item{full}'>"
                            f"<div class='sv-etf-profile-label'>{label}</div>"
                            f"<div class='sv-etf-profile-value'>{value}</div>"
                            "</div>"
                        )
                    profile_html.append("</div>")
                    st.markdown("".join(profile_html), unsafe_allow_html=True)
                else:
                    st.markdown("<div style='color:#35a9e8;font-weight:750;margin-bottom:14px'>Fundamentals</div>", unsafe_allow_html=True)
                    # Pull the same official NSE daily masters used by the heatmap.
                    # These functions are cached for six hours, so this does not
                    # trigger a separate download for every rerun of the stock page.
                    _stock_nse_crosswalk = resolve_nse_security_for_stock(exchange_symbol, info)
                    _stock_ticker_base = str(_stock_nse_crosswalk.get("symbol") or "").strip().upper()
                    _stock_mcap_map, _stock_mcap_date, _stock_mcap_status = get_nse_market_cap_master()
                    _stock_nse_cap_record = _stock_mcap_map.get(_stock_ticker_base, {}) if _stock_ticker_base else {}
                    _stock_pe_map, _stock_pe_date, _stock_pe_status = get_nse_company_pe_master()
                    _stock_nse_pe_record = _stock_pe_map.get(_stock_ticker_base, {}) if _stock_ticker_base else {}
                    if exchange_symbol.upper().endswith(".BO") and not _stock_ticker_base:
                        _crosswalk_reason = _stock_nse_crosswalk.get("source", "BSE/NSE cross-reference unavailable")
                        _stock_mcap_status = f"No verified NSE listing for this BSE security — {_crosswalk_reason}"
                        _stock_pe_status = f"No verified NSE listing for this BSE security — {_crosswalk_reason}"

                    _nse_lookup_symbol = _stock_ticker_base or (exchange_symbol if exchange_symbol.upper().endswith(".NS") else "")
                    _nse_industry_pe_data = get_nse_company_industry_pe(_nse_lookup_symbol) if _nse_lookup_symbol else {}
                    _nse_detail_classification = _nse_industry_pe_data.get("classification", {})
                    if not _nse_detail_classification:
                        _nse_detail_classification = get_nse_company_classification(_nse_lookup_symbol) if _nse_lookup_symbol else {}
                    _stock_classification = resolve_company_classification(
                        info,
                        _nse_detail_classification,
                    )
                    # If this ticker was part of the last heatmap universe,
                    # reuse its exact sector/industry labels from that universe.
                    # This prevents a Yahoo-vs-NSE naming difference (for example,
                    # a broad Yahoo industry vs NSE basic industry) from hiding
                    # an already-calculated peer P/E in the stock detail page.
                    _heatmap_stock_classification_lookup = st.session_state.get(
                        "sv_heatmap_stock_classification_lookup", {}
                    )
                    _heatmap_stock_classification = (
                        _heatmap_stock_classification_lookup.get(exchange_symbol.upper())
                        or _heatmap_stock_classification_lookup.get(_stock_ticker_base, {})
                        or _heatmap_stock_classification_lookup.get(_stock_ticker_base + ".NS", {})
                    )
                    if _heatmap_stock_classification:
                        _stock_classification = merge_company_classification_with_heatmap(
                            _stock_classification, _heatmap_stock_classification
                        )
                    _sector_lookup_key = normalize_industry_lookup_key(_stock_classification.get("sector"))
                    _industry_lookup_key = (
                        _sector_lookup_key,
                        normalize_industry_lookup_key(_stock_classification.get("industry")),
                    )
                    _heatmap_stock_peer_lookup = st.session_state.get(
                        "sv_heatmap_stock_peer_pe_lookup", {}
                    )
                    _heatmap_stock_peer_entry = (
                        _heatmap_stock_peer_lookup.get(exchange_symbol.upper())
                        or _heatmap_stock_peer_lookup.get(_stock_ticker_base.upper())
                        or _heatmap_stock_peer_lookup.get(f"{_stock_ticker_base.upper()}.NS")
                        or {}
                    )
                    _heatmap_sector_entry = st.session_state.get(
                        "sv_heatmap_sector_pe_lookup", {}
                    ).get(_sector_lookup_key, {})
                    if np.isfinite(safe_num(_heatmap_stock_peer_entry.get("sector_pe"))) and safe_num(_heatmap_stock_peer_entry.get("sector_pe")) > 0:
                        _heatmap_sector_entry = {
                            "pe": safe_num(_heatmap_stock_peer_entry.get("sector_pe")),
                            "source": _heatmap_stock_peer_entry.get("source", "STOCKVISION heatmap peer aggregate · symbol matched"),
                        }
                    _heatmap_industry_entry = st.session_state.get(
                        "sv_heatmap_industry_pe_lookup", {}
                    ).get(_industry_lookup_key, {})
                    # Prefer symbol-linked peer valuation; fall back to normalized
                    # sector+industry and industry-name lookups for non-member stocks.
                    if np.isfinite(safe_num(_heatmap_stock_peer_entry.get("pe"))) and safe_num(_heatmap_stock_peer_entry.get("pe")) > 0:
                        _heatmap_industry_entry = _heatmap_stock_peer_entry
                    elif not (np.isfinite(safe_num(_heatmap_industry_entry.get("pe"))) and safe_num(_heatmap_industry_entry.get("pe")) > 0):
                        _heatmap_industry_entry = st.session_state.get(
                            "sv_heatmap_industry_pe_by_name_lookup", {}
                        ).get(normalize_industry_lookup_key(_stock_classification.get("industry")), {})
                    _industry_pe_value, _industry_pe_label, _industry_pe_source = resolve_stock_industry_pe(
                        info,
                        _nse_industry_pe_data,
                        _heatmap_industry_entry,
                    )
                    _sector_pe_value, _sector_pe_source = resolve_stock_sector_pe(
                        _nse_industry_pe_data,
                        _heatmap_sector_entry,
                    )
                    _company_pe_ttm, _company_pe_ttm_source = resolve_company_trailing_pe(
                        info,
                        header_price,
                        nse_pe_record=_stock_nse_pe_record,
                        nse_mcap_record=_stock_nse_cap_record,
                    )
                    _market_cap_info = dict(info)
                    if np.isfinite(safe_num(header_price)) and safe_num(header_price) > 0:
                        _market_cap_info["currentPrice"] = float(header_price)
                        _market_cap_info["regularMarketPrice"] = float(header_price)
                    _market_cap_value, _market_cap_source = resolve_heatmap_market_cap(
                        _market_cap_info,
                        header_price,
                        nse_record=_stock_nse_cap_record,
                    )

                    # Pull annual statements once when provider ratios are missing, then
                    # derive only ratios supported by reported income/balance-sheet data.
                    _eps_fy, _eps_fy_source, _eps_ttm, _eps_ttm_source = resolve_stock_eps_values(
                        info, header_price, _company_pe_ttm
                    )
                    _needs_annual_fundamentals = (
                        not np.isfinite(_eps_fy)
                        or not np.isfinite(safe_num(info.get("returnOnEquity")))
                        or not np.isfinite(safe_num(info.get("priceToBook")))
                        or not np.isfinite(safe_num(info.get("bookValue")))
                    )
                    _annual_stock_statements = {"Income statement": pd.DataFrame(), "Balance sheet": pd.DataFrame()}
                    if _needs_annual_fundamentals:
                        try:
                            _annual_stock_statements = get_statements(exchange_symbol, "annual")
                            _eps_fy, _eps_fy_source, _eps_ttm, _eps_ttm_source = resolve_stock_eps_values(
                                info,
                                header_price,
                                _company_pe_ttm,
                                _annual_stock_statements.get("Income statement", pd.DataFrame()),
                            )
                        except Exception:
                            pass

                    _statement_metrics = resolve_stock_statement_fundamentals(
                        info,
                        header_price,
                        _market_cap_value,
                        _stock_nse_cap_record,
                        _annual_stock_statements.get("Income statement", pd.DataFrame()),
                        _annual_stock_statements.get("Balance sheet", pd.DataFrame()),
                    )
                    _book_value_per_share = _statement_metrics["book_value_per_share"]
                    _book_value_source = _statement_metrics["book_value_source"]
                    _pe_ratio_display = safe_num(info.get("trailingPE"))
                    if not np.isfinite(_pe_ratio_display):
                        _pe_ratio_display = _company_pe_ttm
                    fields = [
                        ("Market cap", short_num(_market_cap_value)),
                        ("Book value / share", inr(_book_value_per_share)),
                        ("Sector name", _stock_classification["sector"]),
                        ("Sector P/E", nfmt(_sector_pe_value)),
                        (_industry_pe_label, nfmt(_industry_pe_value)),
                        ("P/E ratio", nfmt(_pe_ratio_display)),
                        ("P/E TTM", nfmt(_company_pe_ttm)),
                        ("EPS (FY)", inr(_eps_fy)),
                        ("EPS TTM", inr(_eps_ttm)),
                        ("ROE", pct(_statement_metrics["return_on_equity"], False)),
                        ("P/B ratio", nfmt(_statement_metrics["price_to_book"])),
                        ("Dividend yield", dividend_yield_display(info, header_price)),
                        ("Industry", _stock_classification["industry"]),
                    ]
                    for i in range(0, len(fields), 2):
                        left_field = fields[i]
                        right_field = fields[i + 1] if i + 1 < len(fields) else ("", "")
                        a, b = st.columns(2)
                        a.markdown(f"**{left_field[0]}**\n\n{left_field[1]}")
                        if right_field[0]:
                            b.markdown(f"**{right_field[0]}**\n\n{right_field[1]}")
                    st.caption(
                        f"Sector: {_stock_classification['sector']} · Industry: {_stock_classification['industry']} · "
                        f"Basic industry: {_stock_classification['basic_industry']} · "
                        f"Classification: {_stock_classification['source']}."
                    )
                    st.caption(
                        f"Market cap source: {_market_cap_source}. P/E TTM source: {_company_pe_ttm_source}. "
                        f"Sector P/E source: {_sector_pe_source}. Industry P/E source: {_industry_pe_source}. "
                        f"Book value source: {_book_value_source}. "
                        f"ROE source: {_statement_metrics['return_on_equity_source']}; "
                        f"P/B source: {_statement_metrics['price_to_book_source']}."
                    )
                    st.caption(
                        f"EPS sources: FY {_eps_fy_source}; TTM {_eps_ttm_source}. "
                        f"Official reference status: MCAP {_stock_mcap_status}; P/E {_stock_pe_status}."
                    )
                    if not (np.isfinite(safe_num(_industry_pe_value)) and safe_num(_industry_pe_value) > 0):
                        st.info(
                            f"Industry P/E for {_stock_classification['industry']} is not available from the "
                            "current peer data. Load an index or watchlist containing this stock in Market Heatmap "
                            "to calculate its peer-group benchmark. A sector P/E is shown separately and is not "
                            "substituted for industry P/E."
                        )
        elif detail_tab == "Chart":
            st.markdown("### Detailed price chart")
            st.caption(f"{company_name} · {exchange_symbol} · historical/provider data may be delayed")
            chart_period_options = {
                "1D": ("1d", "5m"), "1W": ("5d", "15m"),
                "1M": ("1mo", "1d"), "3M": ("3mo", "1d"),
                "6M": ("6mo", "1d"), "1Y": ("1y", "1d"),
                "3Y": ("3y", "1wk"), "5Y": ("5y", "1wk"), "All": ("max", "1wk"),
            }
            chart_period_key = f"sv_detailed_chart_period_{_slug(exchange_symbol)}"
            custom_dates_key = f"sv_detailed_chart_custom_dates_{_slug(exchange_symbol)}"
            if chart_period_key not in st.session_state:
                st.session_state[chart_period_key] = "6M"
            _today = datetime.now().date()
            st.session_state.setdefault(custom_dates_key, (_today - timedelta(days=365), _today))
            detailed_period = st.session_state.get(chart_period_key, "6M")
            custom_chart_dates = st.session_state.get(custom_dates_key)
            back_col = st.columns([1, 5])[0]
            with back_col:
                st.button(
                    "← Overview", key="sv_detailed_chart_back", width="stretch",
                    on_click=_set_stock_detail_tab, args=("Overview",),
                )
            if detailed_period == "Custom Range":
                history_period, history_interval = "max", "1d"
            else:
                history_period, history_interval = chart_period_options.get(detailed_period, chart_period_options["6M"])
            detailed_frame = get_history(exchange_symbol, history_period, history_interval)
            st.caption(f"Chart data source: {detailed_frame.attrs.get('data_source', 'Unavailable')}")
            if detailed_period == "Custom Range" and not detailed_frame.empty and isinstance(custom_chart_dates, (tuple, list)) and len(custom_chart_dates) == 2:
                _custom_start, _custom_end = custom_chart_dates
                _custom_index = pd.DatetimeIndex(pd.to_datetime(detailed_frame.index, errors="coerce"))
                if _custom_index.tz is not None:
                    _custom_index = _custom_index.tz_localize(None)
                detailed_frame = detailed_frame.copy()
                detailed_frame.index = _custom_index
                detailed_frame = detailed_frame.loc[(detailed_frame.index.date >= _custom_start) & (detailed_frame.index.date <= _custom_end)]
            if detailed_period == "1W" and not detailed_frame.empty:
                _trading_days = list(dict.fromkeys(pd.DatetimeIndex(detailed_frame.index).date))[-5:]
                detailed_frame = detailed_frame.loc[pd.Index(detailed_frame.index.date).isin(_trading_days)]
            if not detailed_frame.empty:
                detailed_frame = prepare_chart_bars(detailed_frame)
                if not detailed_frame.empty:
                    _chart_index = pd.DatetimeIndex(pd.to_datetime(detailed_frame.index, errors="coerce"))
                    if _chart_index.tz is not None:
                        _chart_index = _chart_index.tz_localize(None)
                    detailed_frame.index = _chart_index
                    detailed_frame = detailed_frame.loc[~detailed_frame.index.isna()]
                    detailed_frame = detailed_frame.loc[~detailed_frame.index.duplicated(keep="last")].sort_index()
                chart_type = segmented_choice("Chart type", ["Candlestick", "Line"], "Candlestick", f"sv_detailed_chart_type_{_slug(exchange_symbol)}")
                # Use ISO date strings for Plotly's date axis; this avoids browser
                # timezone coercion that can push bars outside a manually fixed range.
                _chart_x_values = [pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%S") for value in detailed_frame.index]
                chart_data = add_indicators(detailed_frame)
                if chart_type == "Candlestick":
                    detailed_fig = go.Figure()
                    # Close-price fallback keeps the price path visible even on
                    # Plotly/browser combinations that fail to paint candlestick glyphs.
                    detailed_fig.add_trace(go.Scatter(
                        x=_chart_x_values, y=detailed_frame.Close.astype(float),
                        mode="lines", name="Close trend", showlegend=False,
                        hoverinfo="skip", line=dict(width=1.15, color=C["muted"]),
                        opacity=0.58, connectgaps=False,
                    ))
                    detailed_fig.add_trace(go.Candlestick(
                        x=_chart_x_values,
                        open=detailed_frame.Open.astype(float).to_numpy(),
                        high=detailed_frame.High.astype(float).to_numpy(),
                        low=detailed_frame.Low.astype(float).to_numpy(),
                        close=detailed_frame.Close.astype(float).to_numpy(),
                        name=company_name,
                        increasing_line_color=C["green"], decreasing_line_color=C["red"],
                        increasing_fillcolor=C["green"], decreasing_fillcolor=C["red"],
                        whiskerwidth=0.5, uid="stockvision-detailed-ohlc-v4170",
                    ))
                    detailed_fig.update_layout(xaxis_rangeslider_visible=False, title=None, hovermode="x unified")
                    chart_values = pd.concat([detailed_frame.Low, detailed_frame.High], axis=0)
                else:
                    line_color = C["green"] if detailed_frame.Close.iloc[-1] >= detailed_frame.Close.iloc[0] else C["red"]
                    detailed_fig = go.Figure(go.Scatter(
                        x=_chart_x_values, y=detailed_frame.Close.astype(float).to_numpy(),
                        mode="lines", name="Close",
                        line=dict(color=line_color, width=2.2), connectgaps=False,
                        fill="tozeroy",
                        fillcolor="rgba(67,201,156,0.12)" if line_color == C["green"] else "rgba(239,119,125,0.12)",
                    ))
                    detailed_fig.update_layout(title=None, hovermode="x unified")
                    chart_values = detailed_frame.Close

                # Moving averages are selected directly from the Plotly legend.
                # SMA 20/50 are initially visible; SMA 100/200 start hidden in
                # the legend and can be switched on with a click.
                ma_configs = [
                    ("SMA 20", "SMA20", C["gold"], True),
                    ("SMA 50", "SMA50", C["blue"], True),
                    ("SMA 100", "SMA100", C["purple"], False),
                    ("SMA 200", "SMA200", C["accent"], False),
                ]
                visible_ma_values = []
                for ma_label, ma_column, ma_color, initially_visible in ma_configs:
                    if ma_column in chart_data and chart_data[ma_column].notna().any():
                        detailed_fig.add_trace(go.Scatter(
                            x=_chart_x_values,
                            y=chart_data[ma_column].astype(float).to_numpy(),
                            name=ma_label,
                            mode="lines",
                            line=dict(width=1.6, color=ma_color),
                            connectgaps=False,
                            visible=True if initially_visible else "legendonly",
                            legendgroup="moving-averages",
                            legendrank=20 + int(ma_column.replace("SMA", "")),
                        ))
                        if initially_visible:
                            visible_ma_values.append(chart_data[ma_column])
                if visible_ma_values:
                    chart_values = pd.concat([chart_values, *visible_ma_values], axis=0)

                chart_range = _dynamic_price_range(chart_values)
                if chart_range:
                    detailed_fig.update_yaxes(range=chart_range, autorange=False, rangemode="normal")
                detailed_fig.update_layout(
                    height=650, margin=dict(l=56, r=28, t=28, b=48),
                    xaxis_rangeslider_visible=False,
                    showlegend=True,
                    legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", itemclick="toggle", itemdoubleclick="toggleothers"),
                    uirevision=f"detail-v4170-{_slug(exchange_symbol)}-{detailed_period}-{len(detailed_frame)}-{float(detailed_frame.Close.iloc[-1]):.4f}",
                )
                # Let Plotly calculate the date domain from the actual returned
                # points instead of retaining an old pan/zoom range or rangebreak.
                detailed_fig.update_xaxes(type="date", autorange=True, rangeslider_visible=False, showgrid=False)
                detailed_fig.update_yaxes(autorange=False if chart_range else True, zeroline=False)
                detailed_fig = chart_layout(detailed_fig, 650, True)
                detailed_fig.update_xaxes(type="date", autorange=True, rangeslider_visible=False, showgrid=False)
                render_chart(
                    detailed_fig,
                    width="stretch",
                    key=f"sv_detailed_main_{_slug(exchange_symbol)}_{detailed_period}_{chart_type}",
                )
                st.caption(f"Latest close: {inr(float(detailed_frame.Close.iloc[-1]))} · Period return: {pct(selected_period_return(detailed_frame, detailed_period))} · Observations: {len(detailed_frame):,}")
            else:
                st.info("Detailed historical chart is unavailable for this symbol and timeframe.")
            # Intrinsic overall strip length; each period segment is sized by its label.
            detailed_period_options = ["1D", "1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "All", "Custom Range"]
            selected_detailed_period = _render_intrinsic_tabs(
                options=detailed_period_options,
                selected=st.session_state.get(chart_period_key, detailed_period),
                key=chart_period_key,
                tab_height=32,
            )
            if selected_detailed_period in detailed_period_options and selected_detailed_period != st.session_state.get(chart_period_key, detailed_period):
                st.session_state[chart_period_key] = selected_detailed_period
                st.rerun()
            detailed_period = st.session_state.get(chart_period_key, detailed_period)
            if detailed_period == "Custom Range":
                st.date_input(
                    "Custom chart range", value=custom_chart_dates,
                    key=custom_dates_key,
                )

        elif detail_tab == "Constituents" and is_etf:
            st.markdown(
                "<div class='sv-etf-holdings-title'>Portfolio/constituents</div>",
                unsafe_allow_html=True,
            )
            with st.spinner("Loading ETF holdings…"):
                etf_holdings = get_etf_constituents(exchange_symbol)

            if etf_holdings.empty:
                st.info(
                    "The current holdings provider did not return a portfolio for this ETF. "
                    "No constituent weights have been estimated."
                )
            else:
                holdings_source = html_escape(str(etf_holdings.attrs.get("source") or "Provider not identified"))
                holdings_as_of = html_escape(str(etf_holdings.attrs.get("as_of") or "Date not supplied"))
                st.caption(f"Source: {holdings_source} · As of: {holdings_as_of}")
                st.markdown(
                    "<div class='sv-etf-holdings-head'>"
                    "<span>Holdings</span><span>% Holdings</span></div>",
                    unsafe_allow_html=True,
                )
                holdings_rows_html = []
                for _, holding_row in etf_holdings.iterrows():
                    holding_name = html_escape(str(holding_row["Holdings"]))
                    holding_weight = safe_num(holding_row["% Holdings"])
                    weight_text = f"{holding_weight:.2f}%" if np.isfinite(holding_weight) else "—"
                    holdings_rows_html.append(
                        "<div class='sv-etf-holdings-row'>"
                        f"<span class='sv-etf-holding-name'>{holding_name}</span>"
                        f"<span class='sv-etf-holding-weight'>{weight_text}</span>"
                        "</div>"
                    )
                st.markdown(
                    "<div class='sv-etf-holdings-table'>"
                    + "".join(holdings_rows_html)
                    + "</div>",
                    unsafe_allow_html=True,
                )

        elif detail_tab == "Research":
            # Research combines the recommendation, forecasting and risk modules inline.
            research_history = get_history(exchange_symbol, "5y")
            if not research_history.empty:
                # Give the 560px recommendation/risk stack enough column width to
                # avoid spilling underneath the valuation card. Both left and right
                # shells cap at their column width, and the valuation card starts at
                # the left edge of the right column with a small consistent gutter.
                recommendation_col, valuation_col = st.columns([68, 32], gap="small")
                with recommendation_col:
                    research_rec = show_recommendation_panel(
                        research_history, "Our recommendation", exchange_symbol
                    )
                    render_research_risk_card(exchange_symbol)
                    render_recommendation_price_details(research_rec)
                with valuation_col:
                    render_fair_entry_price_card(research_rec)

                # A compact downloadable summary report complements the layout's
                # Summary report link without adding another dashboard/card section.
                if research_rec.get("action") != "UNAVAILABLE":
                    report_lines = [
                        f"STOCKVISION AI — Research summary",
                        f"Company: {company_name}",
                        f"Instrument: {exchange_symbol}",
                        f"Exchange: {selected_exchange}",
                        f"As of: {research_rec.get('call_date', datetime.now().strftime('%d %b %Y'))}",
                        "",
                        f"Research view: {research_rec.get('action', '—')}",
                        f"Rationale: {research_rec.get('reason', '—')}",
                        f"Latest available price: {inr(research_rec.get('spot'))}",
                        f"Recommended entry: {inr(research_rec.get('entry'))}",
                        f"Ideal entry range: {inr(research_rec.get('entry_low'))} - {inr(research_rec.get('entry_high'))}",
                        f"Target price: {inr(research_rec.get('target'))}",
                        f"Stop / exit level: {inr(research_rec.get('stop'))}",
                        f"Potential profit per share: {inr(research_rec.get('potential_profit_per_share'))}",
                        f"Potential return: {pct(research_rec.get('expected_return'), signed=False)}",
                        f"Estimated target timeline: {str(research_rec.get('target_timeframe_months')) + ' months' if research_rec.get('target_timeframe_months') else 'No reliable timeframe available'}",
                        f"Estimated target date: {research_rec.get('target_timeframe_date') or 'Not available'}",
                        f"Fair entry price (12% annual hurdle, within 12 months): {inr(research_rec.get('fair_entry_price')) if np.isfinite(safe_num(research_rec.get('fair_entry_price'))) else 'Not available'}",
                        f"Fair entry status: {research_rec.get('fair_entry_status', 'Not available')}",
                        "",
                        "This is a rule-based research summary, not a personalized recommendation or order instruction.",
                        "Provider data may be delayed or incomplete. Verify market data before making decisions.",
                    ]
                    st.download_button(
                        "↗ Summary report",
                        data="\n".join(report_lines),
                        file_name=f"{_slug(exchange_symbol)}_research_summary.txt",
                        mime="text/plain",
                        key="sv_company_research_summary_download",
                    )
            else:
                st.info("Research recommendation is unavailable because sufficient historical data were not returned.")

            st.markdown("---")
            render_research_forecasting(exchange_symbol)
            st.markdown("---")
            render_research_risk(exchange_symbol)

            st.markdown("### Company overview")
            st.write(info.get("longBusinessSummary") or "A company description is unavailable from the current provider.")
            _overview_classification = resolve_company_classification(
                info, get_nse_company_classification(
                    str(info.get("_nse_symbol") or exchange_symbol).replace(".NS", "").replace(".BO", "")
                )
            )
            st.caption(
                f"Sector: {_overview_classification.get('sector') or '—'} · "
                f"Industry: {_overview_classification.get('industry') or '—'} · "
                f"Exchange: {info.get('exchange') or '—'}"
            )

        elif detail_tab == "Technicals":
            # Screenshot-based compact technical intelligence dashboard.
            technical_history = get_history(exchange_symbol, "5y", "1d")
            if technical_history.empty or len(technical_history) < 25:
                st.info("Technical dashboard requires more daily history from the selected exchange/provider.")
            else:
                tech = technical_history.copy()
                close = pd.to_numeric(tech.Close, errors="coerce")
                last_close = safe_num(close.iloc[-1])
                ma_kind = segmented_choice("Moving average type", ["EMA", "SMA"], "EMA", f"sv_tech_ma_type_{_slug(exchange_symbol)}")
                periods = [5, 10, 12, 20, 26, 50, 100, 200]
                signals = []
                for period_n in periods:
                    average = close.ewm(span=period_n, adjust=False).mean().iloc[-1] if ma_kind == "EMA" else close.rolling(period_n, min_periods=period_n).mean().iloc[-1]
                    if not np.isfinite(average):
                        signal = "Neutral"
                    elif abs(last_close / average - 1) < 0.001:
                        signal = "Neutral"
                    else:
                        signal = "Bullish" if last_close > average else "Bearish"
                    signals.append((period_n, float(average) if np.isfinite(average) else np.nan, signal))
                bullish_count = sum(x[2] == "Bullish" for x in signals)
                bearish_count = sum(x[2] == "Bearish" for x in signals)
                neutral_count = sum(x[2] == "Neutral" for x in signals)
                left_top, right_top = st.columns([1.15, 1.0], gap="large")
                with left_top:
                    st.markdown(f"**{company_name.upper()} EMA & SMA**")
                    st.markdown(f"<div style='display:flex;justify-content:space-between;gap:10px;padding:5px 2px'><span>● Neutral</span><b>{neutral_count}</b></div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='display:flex;justify-content:space-between;gap:10px;padding:5px 2px;color:{C['green']}'><span>● Bullish</span><b>{bullish_count}</b></div>", unsafe_allow_html=True)
                    st.progress(bullish_count / max(len(signals), 1))
                    st.markdown(f"<div style='display:flex;justify-content:space-between;gap:10px;padding:5px 2px;color:{C['red']}'><span>● Bearish</span><b>{bearish_count}</b></div>", unsafe_allow_html=True)
                    st.progress(bearish_count / max(len(signals), 1))
                    avg_cols = st.columns(2)
                    for idx, (period_n, average, signal) in enumerate(signals):
                        with avg_cols[idx % 2]:
                            value_text = inr(average) if np.isfinite(average) else "—"
                            color = C["green"] if signal == "Bullish" else C["red"] if signal == "Bearish" else C["muted"]
                            st.markdown(f"<div style='display:flex;justify-content:space-between;border-bottom:1px solid {C['border']};padding:7px 2px'><span>{period_n} Day</span><b style='color:{color}'>{value_text}</b></div>", unsafe_allow_html=True)
                with right_top:
                    st.markdown(f"**{company_name.upper()} RESISTANCE AND SUPPORT**")
                    recent = technical_history.tail(20)
                    hi, lo, close_now = float(recent.High.max()), float(recent.Low.min()), last_close
                    pivot = (hi + lo + close_now) / 3
                    levels = [("Pivot", pivot), ("First Resistance", 2*pivot-lo), ("Second Resistance", pivot+(hi-lo)), ("Third Resistance", hi+2*(pivot-lo)), ("First Support", 2*pivot-hi), ("Second Support", pivot-(hi-lo)), ("Third Support", lo-2*(hi-pivot))]
                    for i in range(0, len(levels), 2):
                        a, b = st.columns(2)
                        left_item = levels[i]
                        a.markdown(f"<div style='border-bottom:1px solid {C['border']};padding:7px 2px'><span style='font-size:11px;color:{C['muted']}'>{left_item[0]}</span><br><b style='color:{C['red'] if 'Resistance' in left_item[0] else C['green'] if 'Support' in left_item[0] else C['text']}'>{inr(left_item[1])}</b></div>", unsafe_allow_html=True)
                        if i + 1 < len(levels):
                            right_item = levels[i+1]
                            b.markdown(f"<div style='border-bottom:1px solid {C['border']};padding:7px 2px'><span style='font-size:11px;color:{C['muted']}'>{right_item[0]}</span><br><b style='color:{C['red'] if 'Resistance' in right_item[0] else C['green'] if 'Support' in right_item[0] else C['text']}'>{inr(right_item[1])}</b></div>", unsafe_allow_html=True)
                    latest_ind = add_indicators(technical_history).iloc[-1]
                    mom_a, mom_b = st.columns(2)
                    mom_a.markdown(f"**Day RSI**  {nfmt(latest_ind.RSI)}")
                    mom_b.markdown(f"**Day MACD**  {nfmt(latest_ind.MACD)}")
                    mom_a.markdown(f"**Day MFI**  {nfmt(latest_ind.MFI)}")
                    mom_b.markdown(f"**MACD signal**  {nfmt(latest_ind.MACDSignal)}")
                    with st.expander("More indicators"):
                        st.write(f"ADX: **{nfmt(latest_ind.ADX)}** · ATR: **{inr(latest_ind.ATR)}** · Bollinger upper: **{inr(latest_ind.BBUpper)}** · lower: **{inr(latest_ind.BBLower)}**")

                st.markdown("---")
                left_bottom, right_bottom = st.columns([1.15, 1.0], gap="large")
                with left_bottom:
                    st.markdown(f"**{company_name.upper()} TRADED VOLUME**")
                    daily_volume = float(technical_history.tail(1).Volume.iloc[-1]) if len(technical_history) else np.nan
                    weekly_volume = float(technical_history.tail(5).Volume.sum()) if len(technical_history) else np.nan
                    monthly_volume = float(technical_history.tail(21).Volume.sum()) if len(technical_history) else np.nan
                    volume_fig = go.Figure(go.Bar(x=["Latest day", "Week", "Month"], y=[daily_volume, weekly_volume, monthly_volume], marker_color="#159ed2", text=[short_count(x) for x in [daily_volume, weekly_volume, monthly_volume]], textposition="outside"))
                    volume_fig.update_layout(height=230, title="Traded volume · not delivery volume", showlegend=False, margin=dict(l=10,r=10,t=42,b=22))
                    render_chart(chart_layout(volume_fig, 230, False), width="stretch", config={"displayModeBar": False})
                    delivery = partner_latest_ohlcv(exchange_symbol)
                    delivery_qty = safe_num(delivery.get("delivQty"))
                    delivery_pct = safe_num(delivery.get("delivPct"))
                    if np.isfinite(delivery_qty) or np.isfinite(delivery_pct):
                        st.caption(f"Latest reported delivery quantity: {short_count(delivery_qty) if np.isfinite(delivery_qty) else '—'} · Delivery %: {f'{delivery_pct:.2f}%' if np.isfinite(delivery_pct) else '—'} · Trade date: {delivery.get('tradeDate', '—')}")
                    else:
                        st.caption("Official delivery quantity and delivery percentage are unavailable from the connected source. Traded volume is not substituted for delivery data.")
                    st.markdown(f"**Average delivery percentage**  —  {f'{delivery_pct:.2f}%' if np.isfinite(delivery_pct) else 'Not available'}")
                with right_bottom:
                    st.markdown(f"**{company_name.upper()} BETA**")
                    beta_rows = []
                    for label, period_name in [("1 Month", "1mo"), ("3 Months", "3mo"), ("1 Year", "1y"), ("3 Years", "3y")]:
                        asset_hist = get_history(exchange_symbol, period_name, "1d")
                        bench_hist = get_history("^NSEI", period_name, "1d")
                        stats = compute_risk(asset_hist, bench_hist) if not asset_hist.empty and not bench_hist.empty else {}
                        beta_rows.append((label, stats.get("Beta vs benchmark", np.nan)))
                    for i in range(0, len(beta_rows), 2):
                        a, b = st.columns(2)
                        for col, item in zip((a,b), beta_rows[i:i+2]):
                            col.markdown(f"<div style='border-bottom:1px solid {C['border']};padding:8px 2px'><span style='color:{C['muted']};font-size:11px'>{item[0]}</span><br><b>{nfmt(item[1])}</b></div>", unsafe_allow_html=True)
                    st.markdown(f"**{company_name.upper()} PRICE CHANGE ANALYSIS**")
                    for label, period_name in [("1 Month", "1mo"), ("3 Months", "3mo"), ("6 Months", "6mo"), ("1 Year", "1y")]:
                        pframe = get_history(exchange_symbol, period_name, "1d")
                        if pframe.empty or len(pframe) < 2:
                            st.caption(f"{label}: price history unavailable")
                            continue
                        p_return = selected_period_return(pframe, label)
                        p_low, p_high = float(pframe.Low.min()), float(pframe.High.max())
                        st.markdown(f"<div style='display:flex;justify-content:space-between;font-size:11px'><span>{label}</span><b style='color:{C['green'] if p_return >= 0 else C['red']}'>{pct(p_return)}</b></div>", unsafe_allow_html=True)
                        st.markdown(range_bar_html(float(pframe.Close.iloc[-1]), p_low, p_high, label), unsafe_allow_html=True)

        elif detail_tab == "Financials":
            st.markdown("### Financials")
            statement_choice = segmented_choice("Financial statement", ["Quarterly P&L", "Annual P&L", "Cash Flow", "Balance Sheet", "Ratios"], "Quarterly P&L", f"sv_detail_fin_statement_{_slug(exchange_symbol)}")
            # Use the provider's default available reporting basis automatically.
            # The old Standalone/Consolidated controls were misleading when the
            # data provider supplied only one basis for a given company/period.
            reporting_basis = "standalone"
            if statement_choice == "Ratios":
                annual_statements = get_statements(exchange_symbol, "annual")
                ratios = ratio_history_from_statements(annual_statements.get("Income statement", pd.DataFrame()), annual_statements.get("Balance sheet", pd.DataFrame()), info)
                if ratios.empty:
                    st.info("Historical ratio values are not available from the current provider for this company.")
                else:
                    ratios = ratios.tail(5).sort_index()
                    display = ratios.T.copy()
                    display.columns = [pd.Timestamp(x).strftime("%b '%y") for x in display.columns]
                    sv_dataframe(display, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in display.columns})
                    render_financial_metric_charts(ratios.tail(5), currency=False, key_prefix=f"detail_ratios_{_slug(exchange_symbol)}", chart_height=340, columns_count=2)
            else:
                frequency = "quarterly" if statement_choice == "Quarterly P&L" else "annual"
                statements = get_statements(exchange_symbol, frequency, reporting_basis)
                if statement_choice in {"Quarterly P&L", "Annual P&L"}:
                    statement = statements.get("Income statement", pd.DataFrame())
                    defs = {"Revenue": ["Total Revenue", "Operating Revenue", "Total Operating Revenue"], "Operating expenses": ["Operating Expense", "Total Expenses"], "Operating profit": ["Operating Income", "EBIT"], "Depreciation": ["Reconciled Depreciation", "Depreciation And Amortization"], "Interest": ["Interest Expense", "Interest Expense Non Operating"], "Tax": ["Tax Provision"], "Net profit": ["Net Income", "Net Income Common Stockholders"]}
                    bottom_defaults = ["Operating expenses", "Operating profit", "Net profit"]
                elif statement_choice == "Cash Flow":
                    statement = statements.get("Cash flow", pd.DataFrame())
                    defs = {"Operating cash flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], "Investing cash flow": ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"], "Financing cash flow": ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"], "Free cash flow": ["Free Cash Flow"]}
                    bottom_defaults = list(defs)[:3]
                else:
                    statement = statements.get("Balance sheet", pd.DataFrame())
                    defs = {"Total assets": ["Total Assets"], "Total debt": ["Total Debt"], "Net debt": ["Net Debt"], "Shareholders' equity": ["Stockholders Equity", "Total Equity Gross Minority Interest"], "Working capital": ["Working Capital"]}
                    bottom_defaults = list(defs)[:3]
                display = statement_period_frame(statement, defs)
                statement_fallback_note = ""
                if display.empty and statement_choice == "Quarterly P&L":
                    # Several public feeds omit quarterly Indian-company rows.
                    # If so, show the genuine annual provider statement rather
                    # than leaving the Financials page blank or fabricating data.
                    annual_statements = get_statements(exchange_symbol, "annual", reporting_basis)
                    annual_statement = annual_statements.get("Income statement", pd.DataFrame())
                    annual_display = statement_period_frame(annual_statement, defs)
                    if not annual_display.empty:
                        statement = annual_statement
                        display = annual_display
                        statement_fallback_note = "Quarterly P&L was unavailable; showing provider-reported annual P&L instead."
                if display.empty:
                    st.info("The selected financial statement is not available from the current provider. Try Annual P&L or another statement tab.")
                else:
                    if statement_fallback_note:
                        st.info(statement_fallback_note)
                    table = display.T.copy()
                    table.columns = [pd.Timestamp(x).strftime("%b '%y") for x in table.columns]
                    table.insert(0, "Indicator", table.index)
                    sv_dataframe(table, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="₹%.2f Cr") for c in table.columns if c != "Indicator"})
                    render_financial_metric_charts(display, currency=True, key_prefix=f"detail_fin_{statement_choice}_{_slug(exchange_symbol)}", chart_height=340, columns_count=2)
                with st.expander("Raw provider statement · values in ₹ Cr"):
                    if statement.empty: st.info("No raw statement returned.")
                    else: sv_dataframe(raw_statement_as_crore(statement), width="stretch")
            st.caption("Financial statement amounts are displayed in ₹ Crores (Cr). Provider-reported figures only; confirm reporting basis with company filings.")

        elif detail_tab == "Shareholding":
            try:
                render_research_shareholding(exchange_symbol)
            except Exception as exc:
                # Keep the rest of the research terminal usable even if a
                # provider response or a chart-rendering dependency changes.
                st.error("Shareholding analysis could not be rendered.")
                with st.expander("Technical details"):
                    st.code(f"{type(exc).__name__}: {exc}")
                st.markdown(
                    "[Open official NSE shareholding filings ↗]"
                    "(https://www.nseindia.in/companies-listing/corporate-filings-shareholding-pattern)"
                )

        elif detail_tab == "News":
            st.markdown("### ETF news" if is_etf else "### Company news")
            company_query=re.sub(r"[^A-Za-z0-9 +&.-]"," ",str(company_name)).strip().replace(" ","+")
            _news_term = "ETF" if is_etf else "stock"
            feed_url=f"https://news.google.com/rss/search?q={company_query}+{_news_term}+India&hl=en-IN&gl=IN&ceid=IN:en"
            try:
                with st.spinner("Retrieving company headlines…"):
                    headlines=fetch_rss_entries(feed_url,10)
                if not headlines: st.info("No company headlines were returned for this query.")
                for item in headlines:
                    sentiment, positive_count, negative_count = classify_news_sentiment(item.get("title", ""), item.get("summary", ""))
                    with st.container(border=True):
                        news_cols = st.columns([5, 1])
                        with news_cols[0]:
                            st.markdown(f"**{item.get('title','Untitled headline')}**")
                            st.caption(f"{item.get('source','Publisher unavailable')} · {item.get('published','Date unavailable')}")
                            if item.get("link"): st.markdown(f"[Read original article]({item['link']})")
                        with news_cols[1]:
                            render_sentiment_badge(sentiment)
            except Exception as exc:
                st.warning(f"Company news is currently unavailable: {exc}")

        elif detail_tab == "Events":
            st.markdown("### Corporate actions & events")
            st.caption("Company-specific dividends, bonus issues, rights issues and board meetings. Dates are shown as reported by the source exchange.")

            event_cols = st.columns([1.2, 1.0, 1.0], gap="small", vertical_alignment="bottom")
            with event_cols[0]:
                event_type = segmented_choice(
                    "Event category", ["Dividend", "Bonus", "Rights", "Board Meetings"],
                    "Dividend", f"sv_events_category_{_slug(exchange_symbol)}"
                )
            with event_cols[1]:
                years_label = st.selectbox(
                    "History", ["1 year", "3 years", "5 years"], index=2,
                    key=f"sv_events_years_{_slug(exchange_symbol)}"
                )
                years_back = {"1 year": 1, "3 years": 3, "5 years": 5}[years_label]
            with event_cols[2]:
                event_status_filter = st.selectbox(
                    "Date filter", ["All dates", "Upcoming", "Past"], index=0,
                    key=f"sv_events_status_{_slug(exchange_symbol)}"
                )

            if event_type == "Board Meetings":
                with st.spinner("Loading board-meeting disclosures from NSE…"):
                    meeting_rows, source_status = fetch_nse_board_meetings(exchange_symbol, years_back)
                if not meeting_rows:
                    # Existing configured partner adapter remains a fallback;
                    # it is never represented as an NSE-sourced record.
                    try:
                        partner_rows = partner_board_meetings(exchange_symbol)
                    except Exception:
                        partner_rows = []
                    for item in partner_rows:
                        if not isinstance(item, dict):
                            continue
                        meeting_rows.append({
                            "symbol": str(_corporate_pick(item, "symbol", default=base_symbol)),
                            "meeting_date": _corporate_date(_corporate_pick(item, "meetingDate", "bm_date", "date")),
                            "announcement_date": _corporate_date(_corporate_pick(item, "announcementDate", "broadcastDateTime")),
                            "purpose": str(_corporate_pick(item, "purpose", "description", default="Board meeting")),
                            "outcome": str(_corporate_pick(item, "outcome", "details", default="—")),
                            "source": "Configured partner feed",
                        })
                meeting_frame = pd.DataFrame(meeting_rows)
                if not meeting_frame.empty:
                    meeting_dates = pd.to_datetime(meeting_frame["meeting_date"], errors="coerce", dayfirst=True)
                    today = pd.Timestamp.now().normalize()
                    if event_status_filter == "Upcoming":
                        meeting_frame = meeting_frame.loc[meeting_dates >= today].copy()
                    elif event_status_filter == "Past":
                        meeting_frame = meeting_frame.loc[meeting_dates < today].copy()
                    if not meeting_frame.empty:
                        meeting_frame["_sort"] = pd.to_datetime(meeting_frame["meeting_date"], errors="coerce", dayfirst=True)
                        meeting_frame = meeting_frame.sort_values("_sort", ascending=False, na_position="last")
                        display = meeting_frame.rename(columns={
                            "meeting_date": "Meeting Date",
                            "purpose": "Purpose", "outcome": "Outcome", "source": "Source",
                        })[["Meeting Date", "Purpose", "Outcome", "Source"]]
                        sv_dataframe(display, width="stretch", hide_index=True)
                        st.caption(f"{len(display)} board-meeting record(s) · Source: {', '.join(sorted(set(meeting_frame['source'].astype(str))))}")
                    else:
                        st.info(f"No {event_status_filter.lower()} board meetings were found in the selected period.")

                # Outcomes are separate corporate announcements, not assumed
                # from the meeting-intimation row. Show them only when NSE has
                # published a matching filing for this company.
                with st.spinner("Checking board-meeting outcome announcements…"):
                    company_announcements, announcement_status = fetch_nse_company_announcements(exchange_symbol, years_back)
                outcome_rows = [item for item in company_announcements if (
                    "board meeting" in item.get("subject", "").casefold()
                    and ("outcome" in item.get("subject", "").casefold()
                         or "outcome" in item.get("details", "").casefold())
                )]
                if outcome_rows:
                    st.markdown("#### Board meeting outcomes & related filings")
                    for item in outcome_rows[:20]:
                        with st.container(border=True):
                            st.markdown(f"**{html_escape(item['subject'])}**")
                            st.caption(f"Broadcast: {item['broadcast_date']} · NSE")
                            if item["details"] != "—":
                                st.write(item["details"])
                            if item["attachment_url"]:
                                st.markdown(f"[Open NSE filing attachment ↗]({item['attachment_url']})")
                elif not meeting_rows:
                    st.caption(
                        f"No separate board-meeting outcome filing was returned. "
                        f"Announcement feed status: {announcement_status}."
                    )
            else:
                with st.spinner("Loading corporate-action records from NSE…"):
                    action_rows, source_status = fetch_nse_corporate_actions(exchange_symbol, years_back)
                selected_rows = [row for row in action_rows if row.get("type") == event_type]
                if not selected_rows:
                    # Use partner records for the requested category when the
                    # NSE feed returned other event types but omitted this one.
                    selected_rows = _corporate_actions_fallback(exchange_symbol, event_type)

                # Yahoo Finance has ex-date and cash amount history, but not the
                # record date or announcement detail. Use it only as a clearly
                # labelled dividend-history fallback when no exchange record exists.
                if not selected_rows and event_type == "Dividend":
                    try:
                        actions = ticker_obj.actions if ticker_obj is not None else pd.DataFrame()
                    except Exception:
                        actions = pd.DataFrame()
                    if isinstance(actions, pd.DataFrame) and not actions.empty and "Dividends" in actions.columns:
                        dividend_series = pd.to_numeric(actions["Dividends"], errors="coerce")
                        for ex_date, amount in dividend_series[dividend_series > 0].items():
                            selected_rows.append({
                                "type": "Dividend", "subject": "Historical cash dividend",
                                "announcement_date": "—", "ex_date": _corporate_date(ex_date),
                                "record_date": "—", "payment_date": "—",
                                "book_closure_start": "—", "book_closure_end": "—",
                                "detail": inr(amount), "instrument": "Equity Share",
                                "source": "Yahoo Finance · ex-date history",
                            })

                if selected_rows:
                    frame = pd.DataFrame(selected_rows)
                    date_col = pd.to_datetime(frame["ex_date"], errors="coerce", dayfirst=True)
                    today = pd.Timestamp.now().normalize()
                    if event_status_filter == "Upcoming":
                        frame = frame.loc[date_col >= today].copy()
                    elif event_status_filter == "Past":
                        frame = frame.loc[date_col < today].copy()
                    frame["_sort"] = pd.to_datetime(frame["ex_date"], errors="coerce", dayfirst=True)
                    frame = frame.sort_values("_sort", ascending=False, na_position="last")
                    display = frame.rename(columns={
                        "announcement_date": "Announcement Date", "ex_date": "Ex-Date",
                        "record_date": "Record Date", "payment_date": "Payment Date",
                        "book_closure_start": "Book Closure Start", "book_closure_end": "Book Closure End",
                        "detail": "Amount / Ratio", "subject": "Announcement / Purpose",
                        "instrument": "Instrument", "source": "Source",
                    })
                    # Dividend and Bonus views intentionally keep only the
                    # key trading dates; Rights retains its full available dates.
                    if event_type in {"Dividend", "Bonus"}:
                        visible_columns = [
                            "Ex-Date", "Record Date", "Amount / Ratio",
                            "Announcement / Purpose", "Instrument", "Source",
                        ]
                    else:
                        visible_columns = [
                            "Announcement Date", "Ex-Date", "Record Date",
                            "Payment Date", "Book Closure Start", "Book Closure End",
                            "Amount / Ratio", "Announcement / Purpose", "Instrument", "Source",
                        ]
                    display = display[visible_columns]
                    sv_dataframe(display, width="stretch", hide_index=True)
                    st.caption(f"{len(display)} {event_type.lower()} record(s) · Source: {', '.join(sorted(set(frame['source'].astype(str))))}")
                else:
                    st.info(f"No {event_type.lower()} records were returned for this company and date range.")
                    st.caption(f"NSE feed status: {source_status}. No dates or terms have been inferred.")

            st.divider()
            st.markdown(
                "[Open official NSE corporate actions ↗]"
                "(https://www.nseindia.in/companies-listing/corporate-filings-actions)"
                "  ·  [Open NSE board meetings ↗]"
                "(https://www.nseindia.in/companies-listing/corporate-filings-board-meetings)"
                "  ·  [Open company announcements ↗]"
                "(https://www.nseindia.in/companies-listing/corporate-filings-announcements)"
            )
            refresh_event_col, _event_spacer = st.columns([1.1, 3.0], vertical_alignment="center")
            with refresh_event_col:
                if st.button("↻ Refresh corporate actions", key=f"sv_events_refresh_{_slug(exchange_symbol)}", width="stretch"):
                    fetch_nse_corporate_actions.clear()
                    fetch_nse_board_meetings.clear()
                    fetch_nse_company_announcements.clear()
                    st.rerun()
    else:
        st.warning("Enter a valid company ticker to open its research workspace.")

# =============================================================================
# 3. TECHNICAL ANALYSIS
# =============================================================================
elif page == "Technical Analysis":
    page_header("CHARTING / TECHNICAL INTELLIGENCE", "Technical analysis", "Interactive chart, simple signal summary and indicator controls.")
    symbol = symbol_input("technical_symbol", DEFAULT_SYMBOL)
    tf = st.selectbox("Chart timeframe", ["Intraday · 5 min", "1 Week · 5 min", "1 month · 1 hour", "6 months · 1 day", "1 year · 1 day", "5 years · 1 week"], index=3, key="ta_timeframe")
    history_args = {"Intraday · 5 min": ("1d", "5m"), "1 Week · 5 min": ("5d", "5m"), "1 month · 1 hour": ("1mo", "1h"), "6 months · 1 day": ("6mo", "1d"), "1 year · 1 day": ("1y", "1d"), "5 years · 1 week": ("5y", "1wk")}
    per, interval = history_args[tf]
    frame = get_history(symbol, per, interval) if symbol else pd.DataFrame()
    if frame.empty:
        st.info("Chart history is unavailable for this symbol and timeframe.")
    else:
        if tf == "1 Week · 5 min":
            frame = add_intraday_gap_breaks(frame.tail(5 * 75), 45)
        control_cols = st.columns(6)
        show_sma20 = control_cols[0].checkbox("SMA 20", True, key="ta_sma20")
        show_sma50 = control_cols[1].checkbox("SMA 50", True, key="ta_sma50")
        show_sma200 = control_cols[2].checkbox("SMA 200", False, key="ta_sma200")
        show_ema20 = control_cols[3].checkbox("EMA 20", False, key="ta_ema20")
        show_ema50 = control_cols[4].checkbox("EMA 50", False, key="ta_ema50")
        show_volume = control_cols[5].checkbox("Volume", True, key="ta_volume")
        overlays = [name for name, enabled in [("SMA20",show_sma20),("SMA50",show_sma50),("SMA200",show_sma200),("EMA20",show_ema20),("EMA50",show_ema50)] if enabled]
        data = add_indicators(frame)
        last = data.iloc[-1]
        chart = technical_chart(frame, f"{symbol} · candlestick chart", overlays, show_volume)
        if len(frame) >= 20:
            hi, lo, close_now = float(frame.High.tail(60).max()), float(frame.Low.tail(60).min()), float(frame.Close.iloc[-1])
            pivot = (hi + lo + close_now) / 3
            chart.add_hline(y=2*pivot-lo, row=1, col=1, line_dash="dot", line_color=C["red"], annotation_text="R1")
            chart.add_hline(y=2*pivot-hi, row=1, col=1, line_dash="dot", line_color=C["green"], annotation_text="S1")
        render_chart(chart, width="stretch", config={"scrollZoom":False,"displaylogo":False})
        rsi = safe_num(last.RSI)
        trend = "Bullish" if pd.notna(last.SMA50) and pd.notna(last.SMA200) and last.Close > last.SMA50 > last.SMA200 else "Bearish" if pd.notna(last.SMA50) and last.Close < last.SMA50 else "Sideways / mixed"
        rsi_text = "Overbought" if np.isfinite(rsi) and rsi >= 70 else "Oversold" if np.isfinite(rsi) and rsi <= 30 else "Neutral"
        macd_text = "Bullish momentum" if last.MACD > last.MACDSignal else "Bearish momentum"
        st.markdown(f"**Trend:** {trend}　·　**RSI:** {nfmt(rsi)} ({rsi_text})　·　**MACD:** {macd_text}　·　**MFI:** {nfmt(last.MFI)}　·　**ADX:** {nfmt(last.ADX)}　·　**ATR:** {inr(last.ATR)}")
        with st.expander("Momentum charts and indicator guide"):
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08, row_heights=[.5,.5])
            fig.add_trace(go.Scatter(x=data.index,y=data.RSI,name="RSI 14",line=dict(color=C["purple"],width=1.8)),row=1,col=1)
            fig.add_hline(y=70,line_dash="dot",line_color=C["red"],row=1,col=1); fig.add_hline(y=30,line_dash="dot",line_color=C["green"],row=1,col=1)
            fig.add_trace(go.Scatter(x=data.index,y=data.MACD,name="MACD",line=dict(color=C["accent"],width=1.8)),row=2,col=1)
            fig.add_trace(go.Scatter(x=data.index,y=data.MACDSignal,name="Signal",line=dict(color=C["gold"],width=1.4)),row=2,col=1)
            fig.add_trace(go.Bar(x=data.index,y=data.MACDHist,name="Histogram",opacity=.35),row=2,col=1)
            fig.update_yaxes(title_text="RSI",range=[0,100],row=1,col=1); fig.update_yaxes(title_text="MACD",row=2,col=1)
            render_chart(chart_layout(fig,470),width="stretch")
            st.write("**RSI:** momentum oscillator. **MACD:** momentum and trend measure. **SMA/EMA:** average closing price. **ATR:** historical volatility. **ADX:** trend strength, not direction. **MFI:** volume-weighted momentum.")
        data_note(frame)

# =============================================================================
# 4. FUNDAMENTAL ANALYSIS
# =============================================================================
elif page == "Fundamental Analysis":
    page_header("COMPANY INTELLIGENCE / FINANCIALS", "Fundamental analysis", "Compact financial overview, statements, ratios and available ownership information.")
    symbol=symbol_input("fund_symbol",DEFAULT_SYMBOL)
    info=get_company_info(symbol) if symbol else {}
    frame=get_history(symbol,"2y") if symbol else pd.DataFrame()
    if not info: empty_state("Fundamental information was not returned for this ticker. Verify the symbol or retry later.")
    else:
        st.markdown(f"### {info.get('longName') or symbol}")
        overview_groups={
            "Valuation":[("Market cap",short_num(info.get("marketCap"))),("P/E",nfmt(info.get("trailingPE"))),("Forward P/E",nfmt(info.get("forwardPE"))),("P/B",nfmt(info.get("priceToBook")))],
            "Profitability":[("ROE",pct(info.get("returnOnEquity"),False)),("ROA",pct(info.get("returnOnAssets"),False)),("Operating margin",pct(info.get("operatingMargins"),False)),("Net margin",pct(info.get("profitMargins"),False))],
            "Financial health":[("Debt / equity",nfmt(info.get("debtToEquity"))),("Current ratio",nfmt(info.get("currentRatio"))),("Free cash flow",short_num(info.get("freeCashflow")))],
            "Growth and shareholder returns":[("Revenue growth",pct(info.get("revenueGrowth"),False)),("Earnings growth",pct(info.get("earningsGrowth"),False)),("EPS",inr(info.get("trailingEps"))),("Dividend yield",dividend_yield_display(info,safe_num(info.get("regularMarketPrice"))))],
        }
        for group,items in overview_groups.items():
            st.markdown(f"**{group}**")
            cols=st.columns(len(items))
            for col,(label,value) in zip(cols,items):
                col.markdown(f"<div style='padding:3px 0 8px'><div style='font-size:11px;color:#91a0b4'>{label}</div><div style='font-size:19px;font-weight:700;color:#e9eff7'>{value}</div></div>",unsafe_allow_html=True)
        st.markdown("---")
        period_choice=segmented_choice("Financial statements",["Quarterly P&L","Annual P&L","Cash Flow","Balance Sheet","Ratios"],"Quarterly P&L","fund_statement_period_v5")
        if False:
            st.markdown("### Shareholding summary")
            # Yahoo Finance supports insider/institutional ownership and top institutional holders
            # for some symbols, but does not consistently provide Indian promoter/FII/DII quarter histories.
            insider=safe_num(info.get("heldPercentInsiders")); institutions=safe_num(info.get("heldPercentInstitutions"))
            ownership=[]
            if np.isfinite(insider): ownership.append(("Insiders / promoters proxy",max(0,insider*100)))
            if np.isfinite(institutions): ownership.append(("Institutions",max(0,institutions*100)))
            if np.isfinite(insider) or np.isfinite(institutions):
                remaining=max(0,100-sum(v for _,v in ownership)); ownership.append(("Other / public float (approx.)",remaining))
                l,r=st.columns([.8,1.3])
                with l:
                    donut=go.Figure(go.Pie(labels=[x[0] for x in ownership],values=[x[1] for x in ownership],hole=.62,textinfo="label+percent"))
                    donut.update_layout(title="Available ownership split",height=340,margin=dict(l=5,r=5,t=45,b=5))
                    render_chart(donut,width="stretch")
                with r:
                    st.markdown("**Top reported institutional holders**")
                    try:
                        holders=yf.Ticker(symbol).institutional_holders
                    except Exception: holders=pd.DataFrame()
                    if isinstance(holders,pd.DataFrame) and not holders.empty:
                        sv_dataframe(holders,width="stretch",hide_index=True)
                    else: st.info("The provider did not return a named institutional-holder table for this company.")
            else:
                st.info("Ownership percentages are unavailable for this symbol from the current provider.")
            st.caption("Provider limitation: this feed does not reliably split Indian ownership into promoter, FII, DII and mutual-fund categories or supply quarterly historical holding series. No such figures or trends are invented.")
            with st.expander("Detailed ownership data"):
                try:
                    major=yf.Ticker(symbol).major_holders
                    if isinstance(major,pd.DataFrame) and not major.empty: sv_dataframe(major,width="stretch")
                    else: st.info("No additional ownership details returned.")
                except Exception: st.info("No additional ownership details returned.")
        elif period_choice=="Ratios":
            with st.spinner("Building available historical ratios from provider statements…"):
                annual=get_statements(symbol,"annual")
                income=annual.get("Income statement",pd.DataFrame()); balance=annual.get("Balance sheet",pd.DataFrame())
                ratios=ratio_history_from_statements(income,balance,info)
            if ratios.empty:
                st.info("Historical ratio components are not available. The current provider may expose only latest company ratios.")
                rows=[("ROE",info.get("returnOnEquity")),("Operating margin",info.get("operatingMargins")),("Debt / equity",info.get("debtToEquity")),("P/E",info.get("trailingPE")),("P/B",info.get("priceToBook"))]
                sv_dataframe(pd.DataFrame({"Indicator":[r[0] for r in rows],"Latest value":[nfmt(r[1]) for r in rows]}),width="stretch",hide_index=True)
            else:
                display=ratios.copy(); display.index=[pd.Timestamp(x).strftime("%b '%y") for x in display.index]
                st.markdown("**INDICATOR**")
                sv_dataframe(display.T.rename_axis("Indicator"),width="stretch",column_config={c:st.column_config.NumberColumn(format="%.2f") for c in display.index})
                render_financial_metric_charts(ratios.tail(5), currency=False, key_prefix="fund_ratios", chart_height=340, columns_count=2)
                st.caption("Historical ratios are calculated only from rows exposed by the provider. Missing metrics are omitted; ratios may differ from exchange filings.")
        else:
            frequency="quarterly" if period_choice=="Quarterly P&L" else "annual"
            with st.spinner("Retrieving provider-reported statements…"):
                statements=get_statements(symbol,frequency)
            if period_choice in {"Quarterly P&L","Annual P&L"}:
                statement=statements.get("Income statement",pd.DataFrame())
                defs={"Revenue":["Total Revenue","Operating Revenue","Total Operating Revenue"],"Operating expenses":["Operating Expense","Total Expenses"],"Operating profit":["Operating Income","EBIT"],"Depreciation":["Reconciled Depreciation","Depreciation And Amortization"],"Interest":["Interest Expense","Interest Expense Non Operating"],"Tax":["Tax Provision"],"Net profit":["Net Income","Net Income Common Stockholders"]}
            elif period_choice=="Cash Flow":
                statement=statements.get("Cash flow",pd.DataFrame())
                defs={"Operating cash flow":["Operating Cash Flow","Cash Flow From Continuing Operating Activities"],"Investing cash flow":["Investing Cash Flow","Cash Flow From Continuing Investing Activities"],"Financing cash flow":["Financing Cash Flow","Cash Flow From Continuing Financing Activities"],"Free cash flow":["Free Cash Flow"]}
            else:
                statement=statements.get("Balance sheet",pd.DataFrame())
                defs={"Total assets":["Total Assets"],"Total debt":["Total Debt"],"Net debt":["Net Debt"],"Shareholders' equity":["Stockholders Equity","Total Equity Gross Minority Interest"],"Working capital":["Working Capital"]}
            display=statement_period_frame(statement,defs)
            if display.empty: st.info("The selected statement rows are unavailable from the current provider.")
            else:
                table=display.T.copy(); table.columns=[pd.Timestamp(x).strftime("%b '%y") for x in table.columns]
                sv_dataframe(table,width="stretch",column_config={c:st.column_config.NumberColumn(format="₹%.2f Cr") for c in table.columns})
                render_financial_metric_charts(display, currency=True, key_prefix=f"fund_stmt_{period_choice}", chart_height=340, columns_count=2)
            with st.expander("Raw provider statement · values in ₹ Cr"):
                if statement.empty: st.info("No raw statement returned.")
                else: sv_dataframe(raw_statement_as_crore(statement),width="stretch")
            st.caption("Statement amounts are displayed in ₹ Crores (Cr). Provider-reported figures; reporting basis must be checked against company filings.")
        with st.expander("Company profile"):
            st.write(info.get("longBusinessSummary") or "No company description is available from the provider.")
            st.caption(f"Sector: {info.get('sector') or '—'} · Industry: {info.get('industry') or '—'} · Website: {info.get('website') or '—'}")

# =============================================================================
# 5. COMPANY COMPARISON
# =============================================================================
elif page == "Company Comparison":
    page_header("RELATIVE ANALYSIS / MULTI-COMPANY", "Company comparison", "Compare selected companies side by side with one common relative-performance chart.")
    default_names=["Reliance Industries","Tata Consultancy Services","HDFC Bank","ICICI Bank"]
    selected_names=st.multiselect("Search and select companies",options=list(COMPANY_DIRECTORY.keys()),default=default_names,max_selections=10,key="company_comparison_names")
    extra=st.text_input("Add other NSE tickers (comma-separated)",placeholder="e.g. ZOMATO, TRENT, BEL")
    symbols=[COMPANY_DIRECTORY[n] for n in selected_names]
    for token in extra.split(","):
        if token.strip():
            try: symbols.append(normalize_symbol(token))
            except ValueError: st.warning(f"Skipped invalid symbol: {token.strip()}")
    symbols=list(dict.fromkeys(symbols))[:10]
    if len(symbols)<2: st.info("Select at least two companies to compare.")
    else:
        period_choice=segmented_choice("Price performance period",["1M","3M","6M","1Y","3Y","5Y"],"1Y","company_comparison_period")
        months={"1M":1,"3M":3,"6M":6,"1Y":12,"3Y":36,"5Y":60}[period_choice]
        company_cols={}; relative={}; rec_rows=[]
        with st.spinner("Loading company comparisons…"):
            for sym in symbols:
                info=get_company_info(sym); hist=get_history(sym,"5y")
                ticker=sym.replace(".NS","").replace(".BO","")
                last=float(hist.Close.iloc[-1]) if not hist.empty else np.nan
                values={"Share price":inr(last),"Market cap":short_num(info.get("marketCap")),"P/E":nfmt(info.get("trailingPE")),"P/B":nfmt(info.get("priceToBook")),"ROE":pct(info.get("returnOnEquity"),False),"ROCE":pct(info.get("returnOnCapitalEmployed"),False),"Revenue growth":pct(info.get("revenueGrowth"),False),"Earnings growth":pct(info.get("earningsGrowth"),False),"Net margin":pct(info.get("profitMargins"),False),"Debt / equity":nfmt(info.get("debtToEquity")),"Dividend yield":dividend_yield_display(info,last)}
                if not hist.empty and last>0:
                    cutoff=pd.Timestamp(hist.index[-1])-pd.DateOffset(months=months); base=hist.loc[hist.index<=cutoff]
                    if not base.empty:
                        values[f"{period_choice} return"]=pct(last/float(base.Close.iloc[-1])-1)
                    rel=hist.loc[hist.index>=cutoff]
                    if rel.empty: rel=hist.tail(1)
                    relative[ticker]=rel.Close/rel.Close.iloc[0]*100
                else: values[f"{period_choice} return"]="—"
                try: rec=recommendation_for_stock(hist)
                except Exception: rec={"action":"Unavailable"}
                values["AI view"]=rec.get("action","—")
                values["Entry price"]=inr(rec.get("entry")) if rec.get("entry") is not None else "—"
                values["Target price"]=inr(rec.get("target")) if rec.get("target") is not None else "—"
                values["Exit / stop"]=inr(rec.get("stop")) if rec.get("stop") is not None else "—"
                company_cols[f"{info.get('shortName') or info.get('longName') or ticker} ({ticker})"]=values
        if company_cols:
            compare_table=pd.DataFrame(company_cols).fillna("—")
            st.markdown("### Side-by-side fundamentals and performance")
            sv_dataframe(compare_table,width="stretch",column_config={c:st.column_config.TextColumn(c) for c in compare_table.columns})
        if relative:
            fig=go.Figure()
            comparison_values = []
            for name,series in relative.items():
                fig.add_trace(go.Scatter(x=series.index,y=series.values,name=name,mode="lines",line=dict(width=2),connectgaps=False))
                comparison_values.extend(pd.to_numeric(series,errors="coerce").dropna().astype(float).tolist())
            fig.update_layout(title=f"Relative price performance · {period_choice} · first observation = 100",yaxis_title="Indexed price",hovermode="x unified",legend=dict(orientation="h",y=1.05))
            comparison_range = _dynamic_price_range(comparison_values)
            if comparison_range:
                fig.update_yaxes(range=comparison_range,autorange=False,rangemode="normal")
            render_chart(chart_layout(fig,480),width="stretch")
        st.caption("Missing values appear as —. Signals are general research indicators; peer ratios may vary by sector.")

# =============================================================================
# 6. AI FORECASTING
# =============================================================================
elif page == "AI Forecasting":
    page_header("QUANT RESEARCH", "AI forecasting", "")
    symbol = symbol_input("forecast_symbol", DEFAULT_SYMBOL)
    daily = fetch_or_warn(symbol, "10y") if symbol else None
    intraday = get_history(symbol, "1mo", "5m") if symbol else pd.DataFrame()
    try:
        benchmark_intraday = get_history("^NSEI", "1mo", "5m") if symbol else pd.DataFrame()
    except Exception:
        benchmark_intraday = pd.DataFrame()
    try:
        benchmark_daily = get_history("^NSEI", "10y") if symbol else pd.DataFrame()
    except Exception:
        benchmark_daily = pd.DataFrame()
    entry_zone = suggested_entry_range(daily) if daily is not None else {"spot": np.nan, "entry": np.nan, "low": np.nan, "high": np.nan}
    entry_price = safe_num(entry_zone.get("entry"))
    spot = safe_num(entry_zone.get("spot"))

    horizons = {"1 Month": 21, "3 Months": 63, "6 Months": 126}
    latest_forecast_stamp = str(pd.Timestamp(daily.index[-1]).date()) if daily is not None and not daily.empty else "no-daily-data"
    latest_intraday_stamp = str(pd.Timestamp(intraday.index[-1]).isoformat()) if intraday is not None and not intraday.empty else "no-intraday-data"
    latest_intraday_close = safe_num(intraday["Close"].iloc[-1]) if intraday is not None and not intraday.empty else np.nan
    try:
        intraday_hash = int(pd.util.hash_pandas_object(intraday[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in intraday]], index=True).sum()) if intraday is not None and not intraday.empty else 0
    except Exception:
        intraday_hash = 0
    intraday_fingerprint = f"{latest_intraday_stamp}|{len(intraday)}|{latest_intraday_close:.5f}|{intraday_hash}" if np.isfinite(latest_intraday_close) else f"{latest_intraday_stamp}|{intraday_hash}"
    latest_market_intraday_stamp = str(pd.Timestamp(benchmark_intraday.index[-1]).isoformat()) if benchmark_intraday is not None and not benchmark_intraday.empty else "no-market-intraday"
    latest_market_intraday_close = safe_num(benchmark_intraday["Close"].iloc[-1]) if benchmark_intraday is not None and not benchmark_intraday.empty else np.nan
    try:
        market_intraday_hash = int(pd.util.hash_pandas_object(benchmark_intraday[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in benchmark_intraday]], index=True).sum()) if benchmark_intraday is not None and not benchmark_intraday.empty else 0
    except Exception:
        market_intraday_hash = 0
    market_intraday_fingerprint = f"{latest_market_intraday_stamp}|{len(benchmark_intraday)}|{latest_market_intraday_close:.5f}|{market_intraday_hash}" if np.isfinite(latest_market_intraday_close) else f"{latest_market_intraday_stamp}|{market_intraday_hash}"
    benchmark_stamp = str(pd.Timestamp(benchmark_daily.index[-1]).date()) if benchmark_daily is not None and not benchmark_daily.empty else "no-market-benchmark"
    benchmark_close = safe_num(benchmark_daily["Close"].iloc[-1]) if benchmark_daily is not None and not benchmark_daily.empty else np.nan
    try:
        daily_hash = int(pd.util.hash_pandas_object(daily[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in daily]], index=True).sum()) if daily is not None and not daily.empty else 0
    except Exception:
        daily_hash = 0
    try:
        benchmark_hash = int(pd.util.hash_pandas_object(benchmark_daily[["Close"]], index=True).sum()) if benchmark_daily is not None and not benchmark_daily.empty else 0
    except Exception:
        benchmark_hash = 0
    benchmark_fingerprint = f"{benchmark_stamp}|{len(benchmark_daily)}|{benchmark_close:.4f}|{benchmark_hash}" if np.isfinite(benchmark_close) else f"{benchmark_stamp}|{benchmark_hash}"
    forecast_key = f"{symbol}|{latest_forecast_stamp}|{daily_hash}|{intraday_fingerprint}|{market_intraday_fingerprint}|{benchmark_fingerprint}|news-aware-v4.28|{ml_model.MODEL_VERSION}"
    if daily is not None and st.button("Run complete AI forecast", type="primary", key="run_complete_forecast_v42"):
        try:
            results: dict[str, Any] = {}
            warnings_list: list[str] = []
            news_refresh_note = ""
            with st.spinner("Collecting timestamped company news and testing forecast models…"):
                try:
                    company_info_for_news = get_company_info(symbol)
                    company_name_for_news = str(company_info_for_news.get("longName") or company_info_for_news.get("shortName") or "")
                    news_entries, inserted_news, _ = refresh_forecast_news(symbol, company_name_for_news)
                    news_refresh_note = f"Retrieved {len(news_entries)} headlines; archived {inserted_news} new timestamped articles."
                except Exception as news_exc:
                    warnings_list.append(f"News feed refresh failed: {news_exc}")
                    news_refresh_note = "News feed refresh failed; previously archived news will be used if available."
                archived_news = load_forecast_news_archive(symbol)
                archived_polls = load_forecast_news_polls(symbol)
                news_features = build_news_feature_frame(daily.index, archived_news, archived_polls)
                news_summary = summarize_recent_news(archived_news)
                if not intraday.empty and len(intraday) >= 500:
                    try:
                        results["Intraday"] = ml_model.choose_best_intraday_forecast(
                            intraday, horizon_bars=12,
                            benchmark_frame=benchmark_intraday if not benchmark_intraday.empty else None,
                        )
                    except Exception as exc:
                        warnings_list.append(f"Intraday: {exc}")
                        results["Intraday"] = None
                else:
                    results["Intraday"] = None
                for label, horizon in horizons.items():
                    results[label] = choose_best_forecast(
                        daily, horizon, news_features=news_features,
                        benchmark_frame=benchmark_daily if not benchmark_daily.empty else None,
                    )
            st.session_state["sv_ai_forecast_v42"] = {
                "key": forecast_key, "results": results, "warnings": warnings_list,
                "news_summary": news_summary, "news_refresh_note": news_refresh_note,
            }
            st.toast("Forecast calculations completed", icon="✅")
        except Exception as exc:
            st.session_state.pop("sv_ai_forecast_v42", None)
            st.error(f"Forecast could not be completed: {exc}")

    saved = st.session_state.get("sv_ai_forecast_v42")
    if saved and saved.get("key") == forecast_key and daily is not None and np.isfinite(entry_price):
        results = saved["results"]
        results["Intraday"] = remember_last_intraday_forecast(
            symbol, results.get("Intraday")
        )
        info = get_company_info(symbol)
        verdicts = {
            label: forecast_verdict(result, band)
            for label, result, band in [
                ("Intraday", results.get("Intraday"), .0015),
                ("1 Month", results["1 Month"], .01),
                ("3 Months", results["3 Months"], .02),
                ("6 Months", results["6 Months"], .03),
            ] if result
        }
        st.markdown("---")
        render_forecast_news_intelligence(symbol, saved.get("news_summary"))
        st.markdown("---")
        st.markdown("### Overall forecast verdict")
        for label in ["Intraday", "1 Month", "3 Months", "6 Months"]:
            result = results.get(label)
            view = verdicts.get(label)
            if result and view:
                raw = view["raw_tilt"]
                if not view["validation_passed"] and raw != "NEUTRAL":
                    verdict = "NOT VALIDATED"
                    color = "#9AA6B5"
                else:
                    verdict = raw
                    color = C["green"] if raw == "BULLISH" else C["red"] if raw == "BEARISH" else C["gold"]
                st.markdown(
                    f"<span style='color:{color};font-weight:800'>{label.upper()}: {verdict}</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f"**{label.upper()}:** Unavailable — insufficient provider history")

        st.markdown("---")
        st.markdown("### Intraday forecast")
        intraday_result = results.get("Intraday")
        render_intraday_forecast_panel(
            intraday,
            intraday_result,
            verdicts.get("Intraday"),
        )

        st.markdown("---")
        st.markdown("### Long-term projections")
        history5 = get_history(symbol, "5y")
        scenarios, _ = estimate_long_term_scenarios(info, spot, history5)
        render_fixed_long_term_scenario_cards(scenarios, spot, years=(3, 5))
        with st.expander("How these scenarios were estimated"):
            st.write("Based on available earnings, revenue, historical-return and quality/risk data. Illustrative scenarios, not analyst targets.")
        with st.expander("Forecast validation details"):
            all_items = [("Intraday", intraday_result)] if intraday_result is not None else []
            all_items += [(label, results[label]) for label in horizons]
            for label, result in all_items:
                st.markdown(f"**{label} · automatically selected model diagnostics**")
                cols = st.columns(4)
                cols[0].metric("Holdout MAE", pct(result["mae"], False))
                cols[1].metric("Baseline MAE", pct(result["baseline_mae"], False))
                cols[2].metric("Directional accuracy", pct(result["directional_accuracy"], False))
                cols[3].metric("Holdout observations", f"{result['test_count']:,}")
                st.caption("News inputs included" if result.get("news_used") else "News inputs not included")
    elif saved and saved.get("key") != forecast_key:
        st.info("Stock changed. Run forecast to refresh.")

# =============================================================================
# 8. VALUATION CENTRE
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
        risk_period_label = segmented_choice("Lookback period", ["6M", "1Y", "2Y", "5Y", "10Y"], "5Y", "sv_risk_lookback_period")
        period = {"6M": "6mo", "1Y": "1y", "2Y": "2y", "5Y": "5y", "10Y": "10y"}[risk_period_label]
    frame = fetch_or_warn(symbol, period) if symbol else None
    if frame is not None:
        benchmark_name = st.selectbox("Benchmark", list(INDEXES.keys()), index=0)
        benchmark = get_history(INDEXES[benchmark_name], period)
        risk_history = get_history(symbol, "5y")
        benchmark_risk_history = get_history(INDEXES[benchmark_name], "5y")
        section("Fundamental + market risk score", "14 parameters · higher scores indicate higher risk.")
        render_fundamental_risk_assessment(
            symbol,
            risk_history if not risk_history.empty else frame,
            benchmark_risk_history if not benchmark_risk_history.empty else benchmark,
            info=get_company_info(symbol),
            key_prefix="risk_page",
        )
        stats = compute_risk(frame, benchmark)
        if not stats:
            empty_state("Not enough valid observations to calculate risk statistics.")
        else:
            section("Risk statistics", "Daily returns · annualized over 252 sessions.")
            render_risk_stat_cards(stats)

            returns = frame.Close.pct_change().dropna()
            wealth = (1 + returns).cumprod()
            drawdown = wealth / wealth.cummax() - 1
            figure = go.Figure(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown.values,
                    name="Drawdown",
                    fill="tozeroy",
                    fillcolor="rgba(239,119,125,.22)",
                    line=dict(color="#ef777d", width=2.1),
                    hovertemplate="%{x|%d %b %Y}<br>Drawdown: %{y:.2%}<extra></extra>",
                )
            )
            figure.add_hline(y=0, line_width=1, line_color="#718197", opacity=.55)
            figure.update_layout(
                title=dict(text="Historical drawdown profile", font=dict(size=15, color="#e6edf6")),
                yaxis_tickformat=".0%",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=18, r=16, t=48, b=28),
                hovermode="x",
            )
            figure.update_xaxes(showgrid=False, zeroline=False, linecolor="#344153")
            figure.update_yaxes(gridcolor="rgba(126,145,166,.17)", zeroline=False)
            render_chart(chart_layout(figure, 410), width="stretch")

            render_return_distribution(returns, "Risk Analysis")
            st.caption("Historical risk only; VaR/CVaR are not maximum-loss limits.")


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
            planner_default_side = st.session_state.get("planner_side", "Long")
            direction = left.selectbox("Position direction", ["Long", "Short"], index=0 if planner_default_side == "Long" else 1, key="planner_direction")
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
                        rec_view = recommendation_for_stock(history)
                        results.append({
                            "Ticker": symbol.replace(".NS", ""),
                            "AI view": rec_view.get("action", "—"),
                            "Entry": rec_view.get("entry", np.nan),
                            "Target": rec_view.get("target", np.nan),
                            "Stop / exit": rec_view.get("stop", np.nan),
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
            sv_dataframe(
                result,
                width="stretch",
                hide_index=True,
                column_config={
                    "Last close": st.column_config.NumberColumn(format="₹%.2f"),
                    "Entry": st.column_config.NumberColumn(format="₹%.2f"),
                    "Target": st.column_config.NumberColumn(format="₹%.2f"),
                    "Stop / exit": st.column_config.NumberColumn(format="₹%.2f"),
                    "RSI": st.column_config.NumberColumn(format="%.2f"),
                    "1M momentum": st.column_config.NumberColumn(format="%.2%"),
                },
            )
            export_csv(result, "stockvision_scanner_results.csv")
        else:
            st.info("No symbols matched the selected rules, or provider data was unavailable.")
    st.caption("Scans the entered universe only; not a complete NSE search or investment recommendation.")


# =============================================================================
# 12. WATCHLIST & ALERTS
# =============================================================================
elif page == "Watchlist & Alerts":
    st.markdown(
        "<div class='sv-page-title'>Watchlists</div>",
        unsafe_allow_html=True,
    )
    # Watchlist workspace tabs use native button callbacks, not st.tabs().
    # This removes BaseWeb's independent red indicator and gives the page one
    # canonical state for both selected styling and displayed content.
    def _set_watchlist_workspace_tab(tab_name: str) -> None:
        st.session_state["sv_watchlist_workspace_tab"] = tab_name

    _watch_workspace_options = ["Watchlist", "Research notes"]
    _watch_workspace_selected = st.session_state.get(
        "sv_watchlist_workspace_tab", "Watchlist"
    )
    if _watch_workspace_selected not in _watch_workspace_options:
        _watch_workspace_selected = "Watchlist"
        st.session_state["sv_watchlist_workspace_tab"] = _watch_workspace_selected
    _watch_workspace_slug = _slug(_watch_workspace_selected)

    st.markdown(
        f"""
        <style>
        div[class*="st-key-sv_watchlist_workspace_tabs"] {{
            display:block!important;width:100%!important;max-width:100%!important;overflow:hidden!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stHorizontalBlock"] {{
            display:flex!important;flex-flow:row nowrap!important;align-items:stretch!important;
            justify-content:flex-start!important;column-gap:22px!important;row-gap:0!important;
            width:max-content!important;min-width:100%!important;max-width:100%!important;
            overflow-x:auto!important;overflow-y:hidden!important;scrollbar-width:none!important;
            padding:0 4px!important;margin:0!important;border:0!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar {{
            display:none!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
            display:block!important;flex:0 0 auto!important;width:max-content!important;
            min-width:max-content!important;max-width:max-content!important;padding:0!important;margin:0!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stElementContainer"],
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stButton"] {{
            display:block!important;flex:0 0 auto!important;width:max-content!important;
            min-width:max-content!important;max-width:max-content!important;padding:0!important;margin:0!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stButton"] > button {{
            display:inline-flex!important;align-items:center!important;justify-content:center!important;
            width:max-content!important;min-width:max-content!important;max-width:none!important;
            height:40px!important;min-height:40px!important;padding:0 4px!important;
            border:0!important;border-bottom:2px solid transparent!important;border-radius:0!important;
            background:transparent!important;background-color:transparent!important;
            color:#aebdce!important;font-size:12px!important;font-weight:650!important;
            white-space:nowrap!important;box-shadow:none!important;outline:none!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] div[class*="st-key-sv_watchlist_workspace_tab_item_{_watch_workspace_slug}"] [data-testid="stButton"] > button {{
            background:transparent!important;background-color:transparent!important;
            color:#66c5f4!important;border:0!important;border-bottom:2px solid #168FE0!important;
            box-shadow:none!important;font-weight:800!important;
        }}
        div[class*="st-key-sv_watchlist_workspace_tabs"] [data-testid="stButton"] > button:hover {{
            background:transparent!important;border:0!important;
            border-bottom:2px solid rgba(22,143,224,.55)!important;color:#eaf6ff!important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    _watch_tab_widths = [len(tab_name) + 2 for tab_name in _watch_workspace_options]
    with st.container(key="sv_watchlist_workspace_tabs"):
        _watch_tab_columns = st.columns(_watch_tab_widths, gap="small")
        for _watch_tab_column, _watch_tab_name in zip(_watch_tab_columns, _watch_workspace_options):
            with _watch_tab_column:
                with st.container(key=f"sv_watchlist_workspace_tab_item_{_slug(_watch_tab_name)}"):
                    st.button(
                        _watch_tab_name,
                        key=f"sv_watchlist_workspace_tab_btn_{_slug(_watch_tab_name)}",
                        type="secondary",
                        width="content",
                        on_click=_set_watchlist_workspace_tab,
                        args=(_watch_tab_name,),
                    )


    if _watch_workspace_selected == "Watchlist":
        names = db_get_watchlist_names()
        if not names:
            names = ["Watchlist 1"]

        selected_name = st.session_state.get(
            "sv_watchlist_selected_name",
            st.session_state.get("sv_selected_watchlist", names[0]),
        )
        if selected_name not in names:
            selected_name = names[0]
        st.session_state["sv_selected_watchlist"] = selected_name
        if st.session_state.get("sv_watchlist_selected_name") not in names:
            st.session_state["sv_watchlist_selected_name"] = selected_name

        def _watch_open_stock(symbol: str) -> None:
            raw_symbol = str(symbol or "").strip().upper()
            if not raw_symbol:
                return
            try:
                canonical_symbol = normalize_symbol(raw_symbol)
            except ValueError:
                return
            exchange = "BSE" if canonical_symbol.endswith(".BO") else "NSE"
            st.session_state.sv_global_symbol = canonical_symbol
            st.session_state.sv_global_exchange = exchange
            st.session_state["sv_explore_exchange"] = exchange
            st.session_state["sv_explore_last_symbol"] = canonical_symbol
            st.session_state["sv_explore_forced_etf_symbol"] = ""
            st.session_state["sv_stock_detail_tab"] = "Overview"
            st.session_state.sv_page = "Explore Stocks"
            st.session_state.sv_primary_tab = "Stocks"
            st.rerun()

        def _watch_contract_parts(label: str, symbol: str) -> tuple[str, list[str]]:
            """Split a derivative label into a clean name plus FUT/expiry badges."""
            source = f"{label} {symbol}".upper()
            month_pattern = r"JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
            expiry_match = re.search(
                rf"(?<!\d)(\d{{1,2}})[\s-]?({month_pattern})[\s-]?(\d{{2,4}})(?!\d)",
                source,
            )
            badges: list[str] = []
            if re.search(r"\bFUT(?:URE)?\b|FUT$", source):
                badges.append("FUT")
            if re.search(r"\b(CE|PE)\b", source):
                option_match = re.search(r"\b(CE|PE)\b", source)
                if option_match:
                    badges.append(option_match.group(1))
            if expiry_match:
                day, month, year = expiry_match.groups()
                badges.append(f"{int(day):02d} {month} {year[-2:]}")
            clean = re.sub(r"\bFUT(?:URE)?\b", "", label, flags=re.I)
            clean = re.sub(r"\b(CE|PE)\b", "", clean, flags=re.I)
            clean = re.sub(
                rf"(?<!\d)\d{{1,2}}[\s-]?({month_pattern})[\s-]?\d{{2,4}}(?!\d)",
                "",
                clean,
                flags=re.I,
            )
            clean = re.sub(r"\s+", " ", clean).strip(" -|")
            if not clean:
                clean = re.sub(r"\.(NS|BO)$", "", symbol, flags=re.I)
            return clean or symbol, badges

        def _watch_quote_rows(rows: list[dict[str, Any]]) -> None:
            """Render full-width rows and route any click to stock research."""
            component_items = []
            for row in rows:
                tone = (
                    "positive" if np.isfinite(row["change"]) and row["change"] > 0
                    else "negative" if np.isfinite(row["change"]) and row["change"] < 0
                    else "neutral"
                )
                change_text = (
                    f"{inr(row['delta'])} ({pct(row['change'])})"
                    if np.isfinite(row["delta"]) and np.isfinite(row["change"])
                    else "—"
                )
                component_items.append({
                    "symbol": str(row["symbol"]),
                    "instrument": str(row["instrument"]),
                    "badges": [str(tag) for tag in row["badges"]],
                    "exchange": str(row["exchange"]),
                    "price": inr(row["last"]) if np.isfinite(row["last"]) else "—",
                    "change": change_text,
                    "tone": tone,
                })

            row_component_key = f"sv_watch_quote_rows_{_slug(selected_name)}"
            row_event = sv_watch_quote_rows_component(
                items=component_items,
                key=row_component_key,
                default=None,
            )
            if isinstance(row_event, dict):
                event_id = str(row_event.get("event_id") or "")
                event_state_key = f"{row_component_key}_last_event"
                if event_id and st.session_state.get(event_state_key) != event_id:
                    st.session_state[event_state_key] = event_id
                    action = str(row_event.get("action") or "")
                    requested_symbol = str(row_event.get("symbol") or "").strip().upper()
                    allowed_symbols = {str(item["symbol"]).upper() for item in rows}
                    if action == "open" and requested_symbol in allowed_symbols:
                        _watch_open_stock(requested_symbol)


        # Full-screen manager view.
        if st.session_state.get("sv_watch_manage_screen", False):
            close_col, title_col = st.columns([.55, 5], vertical_alignment="center")
            with close_col:
                if st.button("×", key="sv_watch_manage_close", help="Back to watchlist"):
                    st.session_state["sv_watch_manage_screen"] = False
                    st.rerun()
            with title_col:
                st.markdown("<div class='sv-watch-screen-title'>Manage watchlists</div>", unsafe_allow_html=True)

            st.markdown(
                f"<div class='sv-watchlist-meta'>{len(names)} of 20 watchlists</div>",
                unsafe_allow_html=True,
            )

            # Use a single native row per watchlist. The label and delete control
            # share the same Streamlit row, so alignment is deterministic at every
            # viewport width (the previous parallel sortable/delete columns drifted).
            for list_index, list_name in enumerate(names):
                with st.container(key=f"sv_watch_manager_item_{list_index}"):
                    name_col, delete_col = st.columns([10, .72], vertical_alignment="center", gap="small")
                    with name_col:
                        st.markdown(
                            f"<div class='sv-watch-manager-name'>{html_escape(list_name)}</div>",
                            unsafe_allow_html=True,
                        )
                    with delete_col:
                        if st.button(
                            "×", key=f"sv_watch_manager_delete_button_{list_index}_{_slug(list_name)}",
                            help=f"Delete {list_name}", width="stretch",
                        ):
                            st.session_state["sv_watch_delete_confirm"] = list_name
                            st.rerun()

            pending_delete = st.session_state.get("sv_watch_delete_confirm")
            if pending_delete:
                @st.dialog("Delete watchlist?", width="small")
                def _confirm_watchlist_delete():
                    st.write(f"Delete **{pending_delete}** and its saved stocks?")
                    confirm_col, cancel_col = st.columns(2)
                    with confirm_col:
                        if st.button("Delete", key="sv_watch_delete_confirm_button", type="primary", width="stretch"):
                            try:
                                db_delete_watchlist(pending_delete)
                                remaining = db_get_watchlist_names()
                                st.session_state["sv_selected_watchlist"] = remaining[0]
                                st.session_state["sv_watchlist_selected_name"] = remaining[0]
                                st.session_state["sv_watch_delete_confirm"] = None
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))
                    with cancel_col:
                        if st.button("Cancel", key="sv_watch_delete_cancel_button", width="stretch"):
                            st.session_state["sv_watch_delete_confirm"] = None
                            st.rerun()
                _confirm_watchlist_delete()

            with st.form("sv_watch_manage_new_form", clear_on_submit=True):
                new_name_col, new_button_col = st.columns([4.8, 1.1], vertical_alignment="center")
                with new_name_col:
                    new_watchlist_name = st.text_input(
                        "New list", placeholder="New list name", label_visibility="collapsed",
                        key="sv_watch_manage_new_name",
                    )
                with new_button_col:
                    create_new_list = st.form_submit_button("＋ New list", type="secondary", width="stretch")
            if create_new_list:
                try:
                    db_create_watchlist(new_watchlist_name)
                    clean_new_name = new_watchlist_name.strip()
                    st.session_state["sv_selected_watchlist"] = clean_new_name
                    st.session_state["sv_watchlist_selected_name"] = clean_new_name
                    st.session_state["sv_watch_manage_screen"] = False
                    st.toast("Watchlist created.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        # Full-screen editor matching the reference's grab-handle + remove rows.
        elif st.session_state.get("sv_watch_edit_screen", False):
            back_col, title_col = st.columns([.55, 5], vertical_alignment="center")
            with back_col:
                if st.button("×", key="sv_watch_edit_close", help="Cancel editing"):
                    edit_key = f"sv_watch_edit_order_{_slug(selected_name)}"
                    revision_key = f"sv_watch_edit_revision_{_slug(selected_name)}"
                    st.session_state.pop(edit_key, None)
                    st.session_state.pop(revision_key, None)
                    st.session_state["sv_watch_edit_screen"] = False
                    st.rerun()
            with title_col:
                st.markdown("<div class='sv-watch-screen-title'>Edit watchlist</div>", unsafe_allow_html=True)

            list_name_col, pencil_col = st.columns([5, .55], vertical_alignment="center")
            with list_name_col:
                st.markdown(
                    f"<div class='sv-watch-list-name'>{html_escape(selected_name)}</div>",
                    unsafe_allow_html=True,
                )
            with pencil_col:
                if st.button("✎", key="sv_watch_rename_open", help="Rename watchlist"):
                    st.session_state["sv_watch_rename_active"] = not st.session_state.get("sv_watch_rename_active", False)
                    st.rerun()

            if st.session_state.get("sv_watch_rename_active", False):
                with st.form("sv_watch_rename_form"):
                    rename_value = st.text_input("Watchlist name", value=selected_name, key="sv_watch_rename_value")
                    save_rename, cancel_rename = st.columns(2)
                    with save_rename:
                        rename_submitted = st.form_submit_button("Save name", type="primary", width="stretch")
                    with cancel_rename:
                        rename_cancelled = st.form_submit_button("Cancel", width="stretch")
                if rename_submitted:
                    try:
                        db_rename_watchlist(selected_name, rename_value)
                        clean_name = rename_value.strip()
                        st.session_state["sv_selected_watchlist"] = clean_name
                        st.session_state["sv_watchlist_selected_name"] = clean_name
                        selected_name = clean_name
                        st.session_state["sv_watch_rename_active"] = False
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                if rename_cancelled:
                    st.session_state["sv_watch_rename_active"] = False
                    st.rerun()

            edit_watch = db_get_watchlist(selected_name)
            edit_items: list[dict[str, str]] = []
            for _, item in edit_watch.iterrows():
                symbol = str(item.symbol)
                instrument, badges = _watch_contract_parts(str(item.label or symbol), symbol)
                contract = "   ".join(badges)
                exchange = "BSE" if symbol.upper().endswith(".BO") else "NSE"
                display = f"{instrument}   {contract}\n{exchange}".strip()
                if any(existing["display"] == display for existing in edit_items):
                    display = f"{display} · {symbol}"
                edit_items.append({"symbol": symbol, "display": display, "exchange": exchange})

            edit_order_key = f"sv_watch_edit_order_{_slug(selected_name)}"
            edit_revision_key = f"sv_watch_edit_revision_{_slug(selected_name)}"
            current_symbols = [item["symbol"] for item in edit_items]
            display_to_symbol = {item["display"]: item["symbol"] for item in edit_items}
            symbol_to_display = {item["symbol"]: item["display"] for item in edit_items}

            if edit_order_key not in st.session_state:
                st.session_state[edit_order_key] = [symbol_to_display[symbol] for symbol in current_symbols]
                st.session_state[edit_revision_key] = 0

            pending_display_order = [
                label for label in st.session_state[edit_order_key]
                if label in display_to_symbol
            ]
            st.markdown("<div class='sv-watch-sort-note'>Drag the handle to reorder stocks. Remove stocks with ×.</div>", unsafe_allow_html=True)

            if pending_display_order:
                row_component_key = (
                    f"sv_watch_edit_rows_{_slug(selected_name)}_"
                    f"{st.session_state.get(edit_revision_key, 0)}"
                )
                row_event = sv_watch_edit_row_component(
                    items=pending_display_order,
                    key=row_component_key,
                    default=None,
                )
                if isinstance(row_event, dict):
                    event_id = str(row_event.get("event_id") or "")
                    event_state_key = f"sv_watch_edit_row_event_{_slug(selected_name)}"
                    if event_id and st.session_state.get(event_state_key) != event_id:
                        st.session_state[event_state_key] = event_id
                        action = str(row_event.get("action") or "")
                        event_items = row_event.get("items")
                        if not isinstance(event_items, list):
                            event_items = pending_display_order
                        allowed = set(display_to_symbol)
                        cleaned_order = []
                        for item_label in event_items:
                            item_label = str(item_label)
                            if item_label in allowed and item_label not in cleaned_order:
                                cleaned_order.append(item_label)
                        if action == "reorder":
                            cleaned_order.extend(
                                item_label for item_label in pending_display_order
                                if item_label not in cleaned_order
                            )
                            st.session_state[edit_order_key] = cleaned_order
                        elif action == "remove":
                            removed_label = str(row_event.get("item") or "")
                            st.session_state[edit_order_key] = [
                                item_label for item_label in cleaned_order
                                if item_label != removed_label
                            ]
                            st.session_state[edit_revision_key] = int(
                                st.session_state.get(edit_revision_key, 0)
                            ) + 1
                            st.rerun()
            st.markdown("---")
            with st.container(key="sv_watch_edit_save"):
                save_edit = st.button("Save", key="sv_watch_edit_save_button", type="primary", width="stretch")

            if save_edit:
                final_display_order = st.session_state.get(edit_order_key, [])
                final_symbols = [display_to_symbol[label] for label in final_display_order if label in display_to_symbol]
                for symbol in current_symbols:
                    if symbol not in final_symbols:
                        db_remove_watch(symbol, selected_name)
                if final_symbols:
                    db_reorder_watchlist_items(selected_name, final_symbols)
                st.session_state.pop(edit_order_key, None)
                st.session_state.pop(edit_revision_key, None)
                st.session_state["sv_watch_edit_screen"] = False
                st.session_state["sv_watch_rename_active"] = False
                st.toast("Watchlist saved.")
                st.rerun()
        else:
            # Text-only Watchlist tabs: each tab and the Manage control share
            # one HTML component. No radio widgets or circular indicators exist.
            st.session_state.pop("sv_watchlist_tab_radio", None)
            tab_event = sv_watchlist_tabs_component(
                options=names,
                selected=selected_name,
                key="sv_watchlist_tabs_component",
                default=None,
            )
            if isinstance(tab_event, dict):
                event_id = str(tab_event.get("event_id") or "")
                if event_id and st.session_state.get("sv_watchlist_tabs_last_event") != event_id:
                    st.session_state["sv_watchlist_tabs_last_event"] = event_id
                    if tab_event.get("action") == "select":
                        requested_name = str(tab_event.get("name") or "")
                        if requested_name in names:
                            selected_name = requested_name
                            st.session_state["sv_watchlist_selected_name"] = selected_name
                            st.session_state["sv_selected_watchlist"] = selected_name
                            st.rerun()
                    elif tab_event.get("action") == "manage":
                        st.session_state["sv_watch_manage_screen"] = True
                        st.rerun()

            st.session_state["sv_watchlist_selected_name"] = selected_name
            st.session_state["sv_selected_watchlist"] = selected_name

            watch = db_get_watchlist(selected_name)
            watch_count = len(watch)
            st.markdown(
                f"<div class='sv-watchlist-meta'>{watch_count} / 50 stocks</div>",
                unsafe_allow_html=True,
            )

            search_col, filter_col, edit_col = st.columns([7, .85, .85], gap="small", vertical_alignment="top")
            with search_col:
                watch_search_query = st.session_state.get("sv_watch_live_search_query", "")
                watch_search_options = build_live_search_options(watch_search_query)
                # In this local search, bookmark state is scoped to the
                # currently selected list rather than every saved watchlist.
                saved_symbols_for_search = (
                    set(watch["symbol"].astype(str).str.upper())
                    if not watch.empty and "symbol" in watch.columns
                    else set()
                )
                for option in watch_search_options:
                    option_symbol = str(option.get("symbol") or "").upper().strip()
                    option_type = str(option.get("type") or "").lower()
                    option["watchlist_bookmarkable"] = bool(option_symbol) and option_type in {"company", "index"}
                    option["watchlist_saved"] = option_symbol in saved_symbols_for_search

                watch_search_event = sv_live_search_component(
                    options=watch_search_options,
                    query=watch_search_query,
                    dismissed_query=st.session_state.get("sv_watch_live_search_dismissed", ""),
                    key="sv_watchlist_live_search_component",
                                default=None,
                )
                if isinstance(watch_search_event, dict):
                    search_action = watch_search_event.get("action")
                    event_query = str(watch_search_event.get("query") or "").strip()

                    if search_action == "query" and event_query != watch_search_query:
                        st.session_state["sv_watch_live_search_query"] = event_query
                        st.session_state.pop("sv_watch_live_search_processed", None)
                        if event_query != st.session_state.get("sv_watch_live_search_dismissed", ""):
                            st.session_state["sv_watch_live_search_dismissed"] = ""
                        st.rerun()

                    elif search_action == "bookmark":
                        item = watch_search_event.get("item") or {}
                        bookmark_symbol = str(item.get("symbol") or "").strip().upper()
                        bookmark_type = str(item.get("type") or item.get("kind") or "").lower()
                        event_id = str(watch_search_event.get("event_id") or "")
                        event_key = (event_id, bookmark_symbol)
                        if (
                            bookmark_symbol
                            and bookmark_type in {"company", "index"}
                            and not st.session_state.get("sv_watchlist_picker_pending")
                            and st.session_state.get("sv_watch_live_search_processed") != event_key
                        ):
                            st.session_state["sv_watch_live_search_processed"] = event_key
                            clean_label = re.sub(
                                r"\s+\(NSE\)$", "",
                                str(item.get("label") or bookmark_symbol),
                                flags=re.I,
                            )
                            st.session_state["sv_watch_live_search_dismissed"] = str(
                                item.get("label") or clean_label
                            ).strip()
                            # This search lives inside the currently selected
                            # watchlist: save directly here, never open a picker.
                            was_already_saved = bookmark_symbol in saved_symbols_for_search
                            try:
                                db_add_watch(bookmark_symbol, clean_label, selected_name)
                                if was_already_saved:
                                    st.toast(f"{clean_label} is already in {selected_name}.")
                                else:
                                    st.toast(f"{clean_label} added to {selected_name}.")
                            except ValueError as exc:
                                st.error(str(exc))
                            st.rerun()

                    elif search_action in {"select", "submit"}:
                        selected_item = watch_search_event.get("item")
                        if search_action == "select" and isinstance(selected_item, dict):
                            st.session_state["sv_watch_live_search_dismissed"] = str(
                                selected_item.get("label") or event_query
                            ).strip()
                            route_live_search_selection(selected_item)
                            st.rerun()
                        elif event_query:
                            resolved = resolve_company_or_index(event_query)
                            if resolved and resolved[0] == "company":
                                route_live_search_selection({
                                    "type": "company", "symbol": resolved[1],
                                    "value": resolved[1], "label": event_query,
                                })
                                st.rerun()
                            elif resolved and resolved[0] == "index":
                                route_live_search_selection({
                                    "type": "index", "symbol": INDEXES.get(resolved[1]),
                                    "value": resolved[1], "label": event_query,
                                })
                                st.rerun()
                            else:
                                compact = event_query.upper().replace(" ", "")
                                if re.fullmatch(r"[A-Z0-9&_.^=:-]{1,48}", compact):
                                    try:
                                        normalized = normalize_symbol(compact)
                                        route_live_search_selection({
                                            "type": "company", "symbol": normalized,
                                            "value": normalized, "label": event_query,
                                        })
                                        st.rerun()
                                    except ValueError:
                                        pass
                                route_live_search_selection({
                                    "type": "topic", "value": event_query, "label": event_query,
                                })
                                st.rerun()
            with filter_col:
                open_filter = st.button(
                    "☷",
                    key="sv_watch_filter_button",
                    help="Filter and sort watchlist",
                    width="stretch",
                )
            with edit_col:
                if st.button(
                    "✎",
                    key="sv_watch_edit_open",
                    help="Edit watchlist",
                    width="stretch",
                ):
                    st.session_state["sv_watch_edit_screen"] = True
                    st.session_state["sv_watch_rename_active"] = False
                    st.rerun()

            if open_filter:
                st.session_state["sv_watch_filter_open"] = True

            if st.session_state.get("sv_watch_filter_open", False):
                @st.dialog(" ", width="large")
                def _watchlist_filters_dialog():
                    current_exchanges = st.session_state.get(
                        "sv_watch_exchange_filter", ["NSE", "BSE"]
                    )
                    current_sort = st.session_state.get("sv_watch_sort_by", "Default")
                    current_direction = st.session_state.get(
                        "sv_watch_sort_direction", "Saved order"
                    )

                    with st.container(key="sv_watch_filter_sheet_mount"):
                        filter_event = sv_watch_filter_sheet_component(
                            exchanges=current_exchanges,
                            sort_by=current_sort,
                            sort_direction=current_direction,
                            key="sv_watch_filter_sheet_component",
                            default=None,
                        )

                    if isinstance(filter_event, dict):
                        event_id = str(filter_event.get("event_id") or "")
                        event_state_key = "sv_watch_filter_last_event"
                        if event_id and st.session_state.get(event_state_key) != event_id:
                            st.session_state[event_state_key] = event_id
                            action = str(filter_event.get("action") or "")

                            if action == "close":
                                st.session_state["sv_watch_filter_open"] = False
                                st.rerun()
                            elif action == "clear":
                                st.session_state["sv_watch_exchange_filter"] = [
                                    "NSE", "BSE"
                                ]
                                st.session_state["sv_watch_sort_by"] = "Default"
                                st.session_state["sv_watch_sort_direction"] = "Saved order"
                                st.rerun()
                            elif action == "update":
                                allowed_exchanges = {"NSE", "BSE"}
                                incoming_exchanges = filter_event.get("exchanges", [])
                                st.session_state["sv_watch_exchange_filter"] = [
                                    name for name in ["NSE", "BSE"]
                                    if name in incoming_exchanges and name in allowed_exchanges
                                ]

                                allowed_sorts = {
                                    "Default", "% Change", "Alphabetically",
                                    "Last traded price",
                                }
                                incoming_sort = str(filter_event.get("sort_by") or "Default")
                                if incoming_sort not in allowed_sorts:
                                    incoming_sort = "Default"
                                allowed_directions = {
                                    "Saved order", "Low to high", "High to low",
                                    "A to Z", "Z to A",
                                }
                                incoming_direction = str(
                                    filter_event.get("sort_direction") or "Saved order"
                                )
                                if incoming_direction not in allowed_directions:
                                    incoming_direction = "Saved order"
                                st.session_state["sv_watch_sort_by"] = incoming_sort
                                st.session_state["sv_watch_sort_direction"] = incoming_direction
                                st.rerun()

                _watchlist_filters_dialog()


            # Quotes retain the actual saved order unless the user selects a sort.
            watch = db_get_watchlist(selected_name)
            stock_rows: list[dict[str, Any]] = []
            progress = st.progress(0.0) if not watch.empty else None
            selected_exchanges = st.session_state.get("sv_watch_exchange_filter", ["NSE", "BSE"])
            for idx, item in watch.iterrows():
                symbol = str(item.symbol)
                label = str(item.label or symbol)
                instrument, badges = _watch_contract_parts(label, symbol)
                try:
                    symbol = normalize_symbol(symbol)
                except ValueError:
                    # Ignore legacy unsupported watchlist entries.
                    continue
                upper_symbol = symbol.upper()
                exchange = "BSE" if upper_symbol.endswith(".BO") else "NSE"
                if exchange not in selected_exchanges:
                    continue
                history = get_history(symbol, "5d")
                last = float(history.Close.iloc[-1]) if not history.empty else np.nan
                previous = float(history.Close.iloc[-2]) if len(history) > 1 else np.nan
                delta = last - previous if np.isfinite(last) and np.isfinite(previous) else np.nan
                change = last / previous - 1 if np.isfinite(last) and np.isfinite(previous) and previous else np.nan
                stock_rows.append({
                    "symbol": symbol,
                    "label": label,
                    "instrument": instrument,
                    "badges": badges,
                    "last": last,
                    "delta": delta,
                    "change": change,
                    "exchange": exchange,
                    "added_at": str(item.added_at),
                })
                if progress is not None:
                    progress.progress((idx + 1) / max(1, len(watch)))
            if progress is not None:
                progress.empty()

            sort_by = st.session_state.get("sv_watch_sort_by", "Default")
            sort_direction = st.session_state.get("sv_watch_sort_direction", "Saved order")
            if sort_by == "% Change":
                stock_rows.sort(
                    key=lambda row: np.nan_to_num(row["change"], nan=-999),
                    reverse=sort_direction == "High to low",
                )
            elif sort_by == "Alphabetically":
                stock_rows.sort(key=lambda row: row["label"].lower(), reverse=sort_direction == "Z to A")
            elif sort_by == "Last traded price":
                stock_rows.sort(
                    key=lambda row: np.nan_to_num(row["last"], nan=-1),
                    reverse=sort_direction == "High to low",
                )

            if not stock_rows:
                st.markdown(
                    "<div class='sv-watchlist-empty'>This watchlist is empty. Search for a company or ticker above to add stocks.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(f"{len(stock_rows)} stocks")
                _watch_quote_rows(stock_rows)

                export_rows = [
                    {
                        "Symbol": row["symbol"],
                        "Company": row["label"],
                        "Exchange": row["exchange"],
                        "Last price (INR)": row["last"],
                        "Change (INR)": row["delta"],
                        "Change (%)": row["change"] * 100 if np.isfinite(row["change"]) else np.nan,
                        "Added at": row["added_at"],
                    }
                    for row in stock_rows
                ]
                with st.popover("Export"):
                    st.download_button(
                        "Download CSV",
                        data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8-sig"),
                        file_name=(re.sub(r"[^A-Za-z0-9_-]+", "_", selected_name).strip("_") or "watchlist") + ".csv",
                        mime="text/csv",
                        key="sv_watchlist_download_csv",
                        help="Download this watchlist",
                    )

    if _watch_workspace_selected == "Research notes":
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
                        db_delete_note(int(note.id))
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
        try:
            with st.spinner("Fetching publisher headlines…"):
                entries = fetch_rss_entries(feed_url, limit)
            if not entries:
                st.info("No RSS entries were returned for this query.")
            for entry in entries:
                title = str(entry.get("title", "Untitled headline"))
                sentiment, positive_count, negative_count = classify_news_sentiment(title, entry.get("summary", ""))
                source = entry.get("source", "Publisher unavailable")
                with st.container(border=True):
                    left, right = st.columns([5, 1])
                    with left:
                        st.markdown(f"**{title}**")
                        st.caption(f"{source} · {entry.get('published', 'Publication date unavailable')}")
                        if entry.get("link"):
                            st.markdown(f"[Open original article]({entry['link']})")
                    with right:
                        render_sentiment_badge(sentiment)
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
    st.markdown("### Display preferences")
    st.selectbox(
        "Amount units",
        ["Cr", "Mn", "Bn"],
        key="sv_display_unit",
        format_func=lambda x: {"Cr": "Crore (Cr)", "Mn": "Million (Mn)", "Bn": "Billion (Bn)"}[x],
        help="Changes display units for large financial values across the app. Calculations remain unchanged.",
        on_change=lambda: save_display_unit(st.session_state.get("sv_display_unit", "Cr")),
    )
    st.caption("Applied throughout the app.")
    st.markdown("---")
    st.markdown("### Market data providers")
    st.write(
        "Kotak Neo is the primary read-only NSE/BSE market-data source for current quotes and regular chart windows. Yahoo Finance is deliberately used for 3Y, 5Y, All and Custom Range history, and remains the secondary fallback for shorter windows plus supplemental company fundamentals / bulk historical heatmaps. Yahoo data may be delayed or incomplete."
    )
    st.markdown("#### Market-data provider priority")
    _kotak_key_for_status, _kotak_key_source = _kotak_neo_secret_lookup()
    if _kotak_key_for_status:
        st.success(f"Kotak Neo is configured as the primary NSE/BSE market-data provider ({_kotak_key_source}).")
        try:
            _provider_master = _cached_kotak_equity_master(_kotak_key_for_status)
            _provider_summary = kotak_neo_equity.status_summary(_provider_master, True)
            st.caption(
                f"Kotak instrument master · {_provider_summary.get('nse_instruments', 0):,} NSE instruments · "
                f"{_provider_summary.get('bse_instruments', 0):,} BSE instruments."
            )
            for _provider_warning in _provider_master.attrs.get("provider_warnings", []):
                st.warning(_provider_warning)
        except Exception as _provider_error:
            st.warning(f"Kotak Neo primary provider is configured, but its instrument master could not be loaded: {_provider_error}")
    else:
        st.warning("Kotak Neo Consumer Key is not configured. Add NEO_CONSUMER_KEY to Streamlit Secrets to enable primary market data.")
    st.caption("Provider routing: Kotak Neo for standard chart windows and live quotes; Yahoo Finance for 3Y, 5Y, All and Custom Range charts, plus fallback and supplemental fundamentals. Broker order placement is disabled.")
    if get_partner_api_key():
        st.success("Authenticated India-market data integration is connected. Provider-backed datasets are shown only where verified records are returned.")
    else:
        st.markdown(
            "<div class='sv-under-development'><div class='title'>Additional exchange-data integrations · Under Development</div>"
            "<div class='note'>Features requiring authenticated exchange or partner APIs — including expanded corporate actions, board-meeting calendars, exchange shareholding history and selected BSE datasets — will be enabled here after the data integration is completed and verified.</div></div>",
            unsafe_allow_html=True,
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
        diagnostics["Kotak Neo primary provider"] = {
            "consumer_key_configured": bool(get_kotak_neo_consumer_key()),
            "primary_segments": list(kotak_neo_equity.CASH_SEGMENTS),
            "fallback_provider": "Yahoo Finance",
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
        "Kotak Neo is the primary read-only NSE/BSE market-data provider. Yahoo Finance is a secondary fallback and supplemental fundamentals source. Order placement is not enabled. Never commit API keys, MPINs, TOTP seeds or other private brokerage credentials to GitHub or expose them in the browser."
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


# Global footer removed as requested.


# Persistent app-wide bottom navigation: custom transparent tabs with one canonical app route.
_active_bottom_name = str(st.session_state.get("sv_primary_tab", "Markets"))
_bottom_options = [
    {"value": "Markets", "label": "Markets"},
    {"value": "Stocks", "label": "Stocks"},
    {"value": "Watchlist", "label": "Watchlist"},
]
with st.container(key="sv_bottom_navigation"):
    _bottom_result = sv_bottom_nav_component(
        options=_bottom_options,
        selected=_active_bottom_name,
        key="sv_bottom_nav_component",
        default=None,
    )
if isinstance(_bottom_result, dict):
    _bottom_event_id = str(_bottom_result.get("event_id") or "")
    if _bottom_event_id and st.session_state.get("sv_bottom_nav_last_event") != _bottom_event_id:
        st.session_state["sv_bottom_nav_last_event"] = _bottom_event_id
        _bottom_requested = str(_bottom_result.get("selected") or "")
        if _bottom_requested in {"Markets", "Stocks", "Watchlist"} and _bottom_requested != _active_bottom_name:
            _set_primary_tab(_bottom_requested)
            st.rerun()

# Keep content clear of the fixed bottom navigation on desktop and mobile.
st.markdown("<div style='height:78px'></div>", unsafe_allow_html=True)

# Final sizing override for the Watchlists picker shell and local-search launcher.
st.markdown(
    r"""<style>

/* Watchlist picker: treat Streamlit's outer dialog shell and inner content
   as one compact panel. This removes the visible empty shell beside it. */
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) {
  display:flex!important;
  align-items:center!important;
  justify-content:center!important;
  padding:12px!important;
  box-sizing:border-box!important;
}
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) > div,
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [role="dialog"] {
  width:min(420px,calc(100vw - 28px))!important;
  min-width:0!important;
  max-width:min(420px,calc(100vw - 28px))!important;
  height:auto!important;
  min-height:0!important;
  max-height:min(72dvh,520px)!important;
  margin:0!important;
  padding:0!important;
  box-sizing:border-box!important;
  overflow:hidden!important;
  background:#101a23!important;
  background-color:#101a23!important;
  border:1px solid #314252!important;
  border-radius:16px!important;
  box-shadow:0 18px 55px rgba(0,0,0,.48)!important;
}
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogBody"],
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogContent"] {
  width:100%!important;
  min-width:0!important;
  max-width:100%!important;
  max-height:min(72dvh,520px)!important;
  height:auto!important;
  margin:0!important;
  padding:13px 15px 12px!important;
  box-sizing:border-box!important;
  overflow:hidden!important;
  background:#101a23!important;
  background-color:#101a23!important;
  border:0!important;
  border-radius:16px!important;
}
/* Ensure only the custom in-panel close button is visible. */
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogHeader"],
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogCloseButton"],
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) button[aria-label="Close"],
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) button[title="Close"] {
  display:none!important;
}
/* Remove any blank header/footer wrappers that Streamlit adds around the body. */
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogHeader"] + div {
  margin-top:0!important;
}
div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogFooter"] {
  display:none!important;
}
div[class*="st-key-sv_watchlist_picker_root"] {
  width:100%!important;
  min-width:0!important;
  max-width:100%!important;
  box-sizing:border-box!important;
  background:transparent!important;
  overflow:hidden!important;
}
div[class*="st-key-sv_watchlist_picker_list"] {
  max-height:min(42dvh,300px)!important;
  overflow-y:auto!important;
  overflow-x:hidden!important;
  overscroll-behavior:contain!important;
  scrollbar-width:thin!important;
}
/* On phones, keep a centered modal with a smaller width and scrollable rows. */
@media(max-width:680px) {
  div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) {
    position:fixed!important;
    inset:0!important;
    width:100vw!important;
    max-width:100vw!important;
    height:100dvh!important;
    max-height:100dvh!important;
    padding:10px!important;
  }
  div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) > div,
  div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [role="dialog"] {
    width:min(420px,calc(100vw - 20px))!important;
    max-width:calc(100vw - 20px)!important;
    max-height:min(70dvh,500px)!important;
    border-radius:15px!important;
  }
  div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogBody"],
  div[data-testid="stDialog"]:has(div[class*="st-key-sv_watchlist_picker_root"]) [data-testid="stDialogContent"] {
    max-height:min(70dvh,500px)!important;
    padding:11px 12px 10px!important;
  }
  div[class*="st-key-sv_watchlist_picker_list"] {
    max-height:min(37dvh,260px)!important;
  }
}

</style>""",
    unsafe_allow_html=True,
)

# Last-in-document wrapper transparency override for the search and tab hosts.
st.markdown(
    r"""<style>
/* FINAL WRAPPER FIX: remove the default dark secondary surface behind search and tabs. */
:root { --secondary-background-color: var(--sv-bg) !important; }
.stAppViewContainer,
.stAppViewContainer > .main,
.stAppViewContainer > .main > div,
.block-container,
[data-testid="stMainBlockContainer"] {
  background:var(--sv-bg)!important;
  background-color:var(--sv-bg)!important;
}
/* Streamlit layout wrappers must not paint their own secondary-background strip. */
[data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlock"],
[data-testid="column"],
[data-testid="stElementContainer"],
[data-testid="stMarkdown"],
[data-testid="stMarkdownContainer"],
[data-testid="stCustomComponentV1"] {
  background:transparent!important;
  background-color:transparent!important;
  background-image:none!important;
}
/* Clear all ancestors of Global Search and Watchlist Search. */
div[data-testid="column"]:has(div[class*="st-key-sv_live_search_component"]),
div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-sv_live_search_component"]),
div[data-testid="stVerticalBlock"]:has(div[class*="st-key-sv_live_search_component"]),
div[data-testid="stElementContainer"]:has(div[class*="st-key-sv_live_search_component"]),
div[class*="st-key-sv_live_search_component"],
div[class*="st-key-sv_watchlist_live_search_component"],
div[class*="st-key-sv_live_search_component"] > div,
div[class*="st-key-sv_watchlist_live_search_component"] > div,
div[class*="st-key-sv_live_search_component"] [data-testid="stCustomComponentV1"],
div[class*="st-key-sv_watchlist_live_search_component"] [data-testid="stCustomComponentV1"],
div[class*="st-key-sv_live_search_component"] iframe,
div[class*="st-key-sv_watchlist_live_search_component"] iframe {
  background:var(--sv-bg)!important;
  background-color:var(--sv-bg)!important;
  background-image:none!important;
  border-color:transparent!important;
  box-shadow:none!important;
}
/* Keep the input field itself distinct, clearing only its outside shell. */
div[class*="st-key-sv_live_search_component"] input,
div[class*="st-key-sv_watchlist_live_search_component"] input {
  background:#24262a!important;
  background-color:#24262a!important;
}
/* Native Streamlit tabs and their BaseWeb containers. */
[data-testid="stTabs"],
[data-testid="stTabs"] > div,
[data-testid="stTabs"] [data-baseweb="tab-list"],
[data-testid="stTabs"] [data-baseweb="tab-panel"],
[data-testid="stTabs"] [data-baseweb="tab-border"],
div[data-testid="stVerticalBlock"]:has(> [data-testid="stTabs"]),
div[data-testid="stElementContainer"]:has([data-testid="stTabs"]),
div[data-testid="column"]:has([data-testid="stTabs"]) {
  background:transparent!important;
  background-color:transparent!important;
  background-image:none!important;
  box-shadow:none!important;
}
/* App-built tab strips and their containing columns. */
div[data-testid="column"]:has(div[class*="st-key-sv_stock_detail_tabs_native"]),
div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-sv_stock_detail_tabs_native"]),
div[data-testid="stVerticalBlock"]:has(div[class*="st-key-sv_stock_detail_tabs_native"]),
div[data-testid="stElementContainer"]:has(div[class*="st-key-sv_stock_detail_tabs_native"]),
div[data-testid="column"]:has(div[class*="st-key-sv_watchlist_workspace_tabs"]),
div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-sv_watchlist_workspace_tabs"]),
div[data-testid="stVerticalBlock"]:has(div[class*="st-key-sv_watchlist_workspace_tabs"]),
div[data-testid="stElementContainer"]:has(div[class*="st-key-sv_watchlist_workspace_tabs"]),
div[class*="st-key-sv_stock_detail_tabs_native"],
div[class*="st-key-sv_watchlist_workspace_tabs"],
div[class*="st-key-sv_intrinsic_segment_"],
div[class*="st-key-sv_blue_segmented_"],
[data-testid="stSegmentedControl"],
[data-testid="stSegmentedControl"] > div {
  background:transparent!important;
  background-color:transparent!important;
  background-image:none!important;
  border-color:transparent!important;
  box-shadow:none!important;
}
</style>""",
    unsafe_allow_html=True,
)
