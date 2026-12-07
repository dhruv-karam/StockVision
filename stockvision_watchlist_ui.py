"""STOCKVISION watchlist-picker state helpers.

These helpers bridge picker widget events to the user-scoped database layer.
They deliberately do not render Streamlit widgets; dialog rendering stays in app.py.
"""
from __future__ import annotations

import hashlib
import uuid

import streamlit as st

from stockvision_database import (
    db_get_symbol_watchlist_names,
    db_set_symbol_watchlists,
)


def _watchlist_picker_key(
    symbol: str,
    list_name: str,
    picker_id: str = "legacy",
) -> str:
    # Widget IDs are unique per picker opening, avoiding Streamlit reusing a
    # checkbox widget that may already have been instantiated earlier in a rerun.
    raw = f"{str(symbol).upper()}::{list_name}::{picker_id}".encode("utf-8")
    return "sv_watchlist_picker_" + hashlib.md5(raw).hexdigest()[:18]


def _save_watchlist_picker_change(
    symbol: str,
    label: str,
    list_names: tuple[str, ...],
    changed_list: str,
    picker_id: str,
) -> None:
    """Persist picker membership immediately after a checkbox is changed."""
    clean_symbol = str(symbol or "").strip().upper()

    selected_names = [
        name for name in list_names
        if bool(
            st.session_state.get(
                _watchlist_picker_key(clean_symbol, name, picker_id),
                False,
            )
        )
    ]

    try:
        db_set_symbol_watchlists(
            clean_symbol,
            label,
            selected_names,
        )

        st.session_state.pop("sv_watchlist_picker_error", None)

        st.session_state["sv_watchlist_picker_feedback"] = (
            f"Saved to {len(selected_names)} watchlist"
            f"{'' if len(selected_names) == 1 else 's'}."
            if selected_names
            else "Removed from all watchlists."
        )

    except ValueError as exc:
        # Streamlit runs on_change before the body rerun, so reverting the
        # just-changed key here is safe and keeps the checkbox in sync with DB.
        changed_key = _watchlist_picker_key(
            clean_symbol,
            changed_list,
            picker_id,
        )

        st.session_state[changed_key] = not bool(
            st.session_state.get(changed_key, False)
        )

        st.session_state["sv_watchlist_picker_error"] = str(exc)


def _open_watchlist_picker(
    symbol: str,
    label: str,
    source: str = "global_search",
) -> None:
    """Queue a picker request without mutating any checkbox widget state."""
    clean_symbol = str(symbol or "").strip().upper()

    if not clean_symbol:
        raise ValueError("The selected result has no valid symbol.")

    existing = set(
        db_get_symbol_watchlist_names(clean_symbol)
    )

    # Store initial memberships as dialog data. Checkbox session-state keys
    # are initialized inside the dialog before the widgets are created.
    st.session_state["sv_watchlist_picker_pending"] = {
        "symbol": clean_symbol,
        "label": str(label or clean_symbol),
        "source": str(source or "global_search"),
        "picker_id": uuid.uuid4().hex[:12],
        "selected_lists": sorted(existing),
    }


__all__ = [
    "_watchlist_picker_key",
    "_save_watchlist_picker_change",
    "_open_watchlist_picker",
]
