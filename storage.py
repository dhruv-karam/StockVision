"""
STOCKVISION AI — Persistent Storage Engine
===========================================

Database:
    SQLite

Features:
    1. Watchlist management
    2. Price and indicator alerts
    3. Research notes
    4. User preferences
    5. Activity history
    6. Session-scoped data ownership
    7. Database initialization and schema management

Security:
    - Uses parameterized SQL queries.
    - Does not store broker API credentials.
    - Does not store broker passwords or access tokens.
    - Uses a configurable database path.
    - Supports explicit owner IDs for future authentication integration.

Important:
    Session-scoped ownership separates visitors within active Streamlit
    sessions. It is not a replacement for persistent user authentication.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger("stockvision.storage")


# ---------------------------------------------------------------------
# DATABASE CONFIGURATION
# ---------------------------------------------------------------------

def _default_database_path() -> Path:
    """
    Determine the SQLite database path.

    Priority:
        1. STOCKVISION_DB_PATH environment variable
        2. DB_PATH from config.py, if available
        3. data/stockvision.db
    """
    explicit_path = os.getenv("STOCKVISION_DB_PATH")

    if explicit_path:
        return Path(explicit_path).expanduser()

    try:
        import config

        configured_path = getattr(config, "DB_PATH", None)

        if configured_path:
            return Path(configured_path)

        configured_data_dir = getattr(config, "DATA_DIR", None)

        if configured_data_dir:
            return Path(configured_data_dir) / "stockvision.db"

    except Exception:
        logger.debug("Could not load database path from config.py.")

    return Path("data") / "stockvision.db"


DB_PATH = _default_database_path()

DATABASE_TIMEOUT_SECONDS = 15

SQLITE_BUSY_TIMEOUT_MS = 15000

DEFAULT_OWNER_ID = "local"

APPLICATION_NAME = "STOCKVISION AI"


# ---------------------------------------------------------------------
# COMMON HELPERS
# ---------------------------------------------------------------------

def _utc_now() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _clean_text(
    value: Any,
    max_length: int = 10000,
    default: str = "",
) -> str:
    """Convert input into bounded plain text."""
    if value is None:
        return default

    try:
        text = str(value).strip()
    except Exception:
        return default

    return text[:max_length]


def _clean_owner_id(owner_id: Optional[str]) -> str:
    """Validate an owner identifier."""
    value = _clean_text(owner_id, max_length=128)

    if not value:
        return get_session_owner_id()

    return value


def _clean_symbol(symbol: Any) -> str:
    """
    Normalize a stock symbol using market_data.py when available.

    The fallback keeps the input usable without requiring the market-data
    provider to be available at database initialization time.
    """
    raw = _clean_text(symbol, max_length=64)

    if not raw:
        return ""

    try:
        from market_data import normalize_symbol

        normalized = normalize_symbol(raw)

        if normalized:
            return str(normalized).upper()

    except Exception:
        logger.debug("Symbol normalization fallback used.")

    return raw.upper()


def _clean_operator(operator: Any) -> str:
    """Normalize and validate an alert comparison operator."""
    value = _clean_text(
        operator,
        max_length=32,
        default=">=",
    ).lower()

    aliases = {
        "greater than": ">",
        "greater_than": ">",
        "above": ">",
        "greater than or equal": ">=",
        "greater_than_or_equal": ">=",
        "at least": ">=",
        "less than": "<",
        "less_than": "<",
        "below": "<",
        "less than or equal": "<=",
        "less_than_or_equal": "<=",
        "at most": "<=",
        "equal": "==",
        "equals": "==",
        "equal to": "==",
        "crosses above": "crosses_above",
        "crosses below": "crosses_below",
    }

    value = aliases.get(value, value)

    allowed = {
        ">",
        ">=",
        "<",
        "<=",
        "==",
        "!=",
        "crosses_above",
        "crosses_below",
    }

    return value if value in allowed else ">="


def _to_float(value: Any) -> Optional[float]:
    """Convert a value to a finite float."""
    try:
        number = float(value)

        if number != number:
            return None

        if number in (float("inf"), float("-inf")):
            return None

        return number

    except (TypeError, ValueError, OverflowError):
        return None


def _to_int(value: Any) -> Optional[int]:
    """Convert a value to an integer."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _json_encode(value: Any) -> str:
    """Encode arbitrary JSON-compatible data safely."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        return "{}"


def _json_decode(
    value: Optional[str],
    default: Any = None,
) -> Any:
    """Decode stored JSON without raising on malformed data."""
    if not value:
        return default

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _row_to_dict(
    row: Optional[sqlite3.Row],
) -> Optional[dict[str, Any]]:
    """Convert a SQLite row into a dictionary."""
    if row is None:
        return None

    return dict(row)


# ---------------------------------------------------------------------
# SESSION OWNERSHIP
# ---------------------------------------------------------------------

def get_session_owner_id() -> str:
    """
    Retrieve or create a session-scoped owner identifier.

    In Streamlit:
        Each visitor session receives a separate identifier.

    Outside Streamlit:
        A local default identifier is used.

    Persistent user accounts should replace this mechanism with an
    authenticated user ID before personal data is exposed publicly.
    """
    try:
        import streamlit as st

        if hasattr(st, "session_state"):
            existing = st.session_state.get(
                "_stockvision_owner_id"
            )

            if existing:
                return str(existing)

            generated = uuid.uuid4().hex

            st.session_state["_stockvision_owner_id"] = generated

            return generated

    except Exception:
        logger.debug("Streamlit session ownership unavailable.")

    return DEFAULT_OWNER_ID


# ---------------------------------------------------------------------
# DATABASE CONNECTION
# ---------------------------------------------------------------------

def _prepare_database_directory() -> None:
    """Create the database's parent directory."""
    try:
        DB_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
    except OSError:
        logger.exception(
            "Unable to create database directory: %s",
            DB_PATH.parent,
        )
        raise


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """
    Provide a managed SQLite connection.

    Transactions are committed when the context exits successfully.
    They are rolled back when an exception occurs.
    """
    _prepare_database_directory()

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=DATABASE_TIMEOUT_SECONDS,
        check_same_thread=False,
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute(
            f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}"
        )

        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute("PRAGMA journal_mode = WAL")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ---------------------------------------------------------------------
# DATABASE SCHEMA
# ---------------------------------------------------------------------

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS watchlist (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        created_at TEXT NOT NULL,
        display_name TEXT,
        category TEXT DEFAULT 'General',
        notes TEXT DEFAULT '',
        UNIQUE(owner_id, symbol)
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        metric TEXT NOT NULL DEFAULT 'price',
        operator TEXT NOT NULL DEFAULT '>=',
        threshold REAL NOT NULL,
        active INTEGER NOT NULL DEFAULT 1,
        message TEXT DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_triggered_at TEXT,
        last_observed_value REAL,
        trigger_count INTEGER NOT NULL DEFAULT 0
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS research_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        symbol TEXT NOT NULL DEFAULT '',
        title TEXT NOT NULL DEFAULT '',
        body TEXT NOT NULL DEFAULT '',
        tags TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS user_preferences (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        preference_key TEXT NOT NULL,
        preference_value TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(owner_id, preference_key)
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS activity_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        metadata TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_watchlist_owner
    ON watchlist(owner_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_alerts_owner
    ON alerts(owner_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_alerts_active
    ON alerts(owner_id, active)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_notes_owner
    ON research_notes(owner_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_notes_symbol
    ON research_notes(owner_id, symbol)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_activity_owner
    ON activity_log(owner_id, created_at)
    """,
]


def initialize() -> bool:
    """
    Create the database and all required tables.

    Safe to call repeatedly when the Streamlit application starts.

    Returns:
        True if schema initialization succeeds.
        False if the database cannot be initialized.
    """
    try:
        with get_connection() as connection:
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)

        logger.info(
            "STOCKVISION AI database initialized at %s",
            DB_PATH,
        )

        return True

    except Exception:
        logger.exception("Database initialization failed.")
        return False


# ---------------------------------------------------------------------
# ACTIVITY LOGGING
# ---------------------------------------------------------------------

def log_activity(
    event_type: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
    owner_id: Optional[str] = None,
) -> bool:
    """Record an application activity event."""
    owner = _clean_owner_id(owner_id)

    event = _clean_text(
        event_type,
        max_length=100,
        default="general",
    )

    detail = _clean_text(description, max_length=2000)

    metadata_json = _json_encode(metadata or {})

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO activity_log (
                    owner_id,
                    event_type,
                    description,
                    metadata,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    owner,
                    event,
                    detail,
                    metadata_json,
                    _utc_now(),
                ),
            )

        return True

    except Exception:
        logger.exception("Unable to record activity.")
        return False


def get_activity(
    limit: int = 100,
    owner_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return recent activity for the current owner."""
    owner = _clean_owner_id(owner_id)

    row_limit = max(1, min(_to_int(limit) or 100, 1000))

    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM activity_log
                WHERE owner_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (owner, row_limit),
            ).fetchall()

        output = []

        for row in rows:
            item = dict(row)
            item["metadata"] = _json_decode(
                item.get("metadata"),
                {},
            )
            output.append(item)

        return output

    except Exception:
        logger.exception("Unable to retrieve activity.")
        return []


# ---------------------------------------------------------------------
# WATCHLIST MANAGEMENT
# ---------------------------------------------------------------------

def add_watch(
    symbol: str,
    display_name: Optional[str] = None,
    category: str = "General",
    notes: str = "",
    owner_id: Optional[str] = None,
    **kwargs: Any,
) -> bool:
    """
    Add a stock to the current owner's watchlist.

    Duplicate entries are ignored.

    Returns:
        True if the stock exists in the watchlist after the operation.
        False if the operation fails.
    """
    owner = _clean_owner_id(owner_id)
    normalized_symbol = _clean_symbol(symbol)

    if not normalized_symbol:
        return False

    name = _clean_text(display_name, 200)
    group = _clean_text(category, 100, "General")
    note = _clean_text(notes, 2000)

    now = _utc_now()

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO watchlist (
                    owner_id,
                    symbol,
                    created_at,
                    display_name,
                    category,
                    notes
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, symbol) DO NOTHING
                """,
                (
                    owner,
                    normalized_symbol,
                    now,
                    name,
                    group,
                    note,
                ),
            )

            row = connection.execute(
                """
                SELECT id
                FROM watchlist
                WHERE owner_id = ? AND symbol = ?
                """,
                (owner, normalized_symbol),
            ).fetchone()

        if row is not None:
            log_activity(
                "watchlist_add",
                f"Added {normalized_symbol} to watchlist.",
                {"symbol": normalized_symbol},
                owner,
            )
            return True

        return False

    except Exception:
        logger.exception(
            "Unable to add %s to watchlist.",
            normalized_symbol,
        )
        return False


def remove_watch(
    symbol: str,
    owner_id: Optional[str] = None,
) -> bool:
    """Remove a symbol from the current owner's watchlist."""
    owner = _clean_owner_id(owner_id)
    normalized_symbol = _clean_symbol(symbol)

    if not normalized_symbol:
        return False

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM watchlist
                WHERE owner_id = ? AND symbol = ?
                """,
                (owner, normalized_symbol),
            )

            removed = cursor.rowcount > 0

        if removed:
            log_activity(
                "watchlist_remove",
                f"Removed {normalized_symbol} from watchlist.",
                {"symbol": normalized_symbol},
                owner,
            )

        return removed

    except Exception:
        logger.exception(
            "Unable to remove %s from watchlist.",
            normalized_symbol,
        )
        return False


def get_watchlist(
    owner_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve the current owner's watchlist."""
    owner = _clean_owner_id(owner_id)

    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    owner_id,
                    symbol,
                    created_at,
                    display_name,
                    category,
                    notes
                FROM watchlist
                WHERE owner_id = ?
                ORDER BY created_at DESC
                """,
                (owner,),
            ).fetchall()

        return [dict(row) for row in rows]

    except Exception:
        logger.exception("Unable to retrieve watchlist.")
        return []


def is_watched(
    symbol: str,
    owner_id: Optional[str] = None,
) -> bool:
    """Check whether a symbol is already on the watchlist."""
    owner = _clean_owner_id(owner_id)
    normalized_symbol = _clean_symbol(symbol)

    if not normalized_symbol:
        return False

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM watchlist
                WHERE owner_id = ? AND symbol = ?
                LIMIT 1
                """,
                (owner, normalized_symbol),
            ).fetchone()

        return row is not None

    except Exception:
        logger.exception("Unable to check watchlist membership.")
        return False


def update_watch(
    symbol: str,
    display_name: Optional[str] = None,
    category: Optional[str] = None,
    notes: Optional[str] = None,
    owner_id: Optional[str] = None,
) -> bool:
    """Update metadata for an existing watchlist entry."""
    owner = _clean_owner_id(owner_id)
    normalized_symbol = _clean_symbol(symbol)

    if not normalized_symbol:
        return False

    fields: list[str] = []
    values: list[Any] = []

    if display_name is not None:
        fields.append("display_name = ?")
        values.append(_clean_text(display_name, 200))

    if category is not None:
        fields.append("category = ?")
        values.append(_clean_text(category, 100))

    if notes is not None:
        fields.append("notes = ?")
        values.append(_clean_text(notes, 2000))

    if not fields:
        return False

    values.extend([owner, normalized_symbol])

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE watchlist
                SET {", ".join(fields)}
                WHERE owner_id = ? AND symbol = ?
                """,
                values,
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to update watchlist entry.")
        return False


# ---------------------------------------------------------------------
# ALERT CREATION
# ---------------------------------------------------------------------

def create_alert(
    symbol: str,
    metric: str = "price",
    operator: str = ">=",
    threshold: Optional[float] = None,
    message: str = "",
    owner_id: Optional[str] = None,
    **kwargs: Any,
) -> Optional[int]:
    """
    Create a price or indicator alert.

    Example:
        create_alert(
            symbol="RELIANCE.NS",
            metric="price",
            operator=">=",
            threshold=1500
        )

    Supported metrics can include:
        price
        close
        change
        change_percent
        volume
        rsi

    The calling application is responsible for supplying current metric
    values when it evaluates alerts.

    Returns:
        Newly created alert ID, or None on failure.
    """
    owner = _clean_owner_id(owner_id)
    normalized_symbol = _clean_symbol(symbol)

    if not normalized_symbol:
        return None

    # Support alternate caller parameter names.
    if threshold is None:
        threshold = kwargs.get("value")

    if threshold is None:
        threshold = kwargs.get("target_value")

    numeric_threshold = _to_float(threshold)

    if numeric_threshold is None:
        logger.warning("Cannot create alert without a numeric threshold.")
        return None

    alert_metric = _clean_text(
        metric,
        max_length=80,
        default="price",
    ).lower()

    alert_operator = _clean_operator(operator)

    alert_message = _clean_text(message, 1000)

    now = _utc_now()

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO alerts (
                    owner_id,
                    symbol,
                    metric,
                    operator,
                    threshold,
                    active,
                    message,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    owner,
                    normalized_symbol,
                    alert_metric,
                    alert_operator,
                    numeric_threshold,
                    alert_message,
                    now,
                    now,
                ),
            )

            alert_id = cursor.lastrowid

        log_activity(
            "alert_create",
            f"Created alert for {normalized_symbol}.",
            {
                "symbol": normalized_symbol,
                "metric": alert_metric,
                "operator": alert_operator,
                "threshold": numeric_threshold,
            },
            owner,
        )

        return int(alert_id) if alert_id is not None else None

    except Exception:
        logger.exception(
            "Unable to create alert for %s.",
            normalized_symbol,
        )
        return None


# ---------------------------------------------------------------------
# ALERT RETRIEVAL
# ---------------------------------------------------------------------

def get_alerts(
    active_only: bool = False,
    symbol: Optional[str] = None,
    owner_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve alerts belonging to the current owner."""
    owner = _clean_owner_id(owner_id)

    conditions = ["owner_id = ?"]
    values: list[Any] = [owner]

    if active_only:
        conditions.append("active = 1")

    if symbol:
        normalized_symbol = _clean_symbol(symbol)

        if normalized_symbol:
            conditions.append("symbol = ?")
            values.append(normalized_symbol)

    where_clause = " AND ".join(conditions)

    try:
        with get_connection() as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM alerts
                WHERE {where_clause}
                ORDER BY created_at DESC
                """,
                values,
            ).fetchall()

        output: list[dict[str, Any]] = []

        for row in rows:
            item = dict(row)

            # Compatibility aliases for UI code.
            item["value"] = item.get("threshold")
            item["condition"] = item.get("operator")
            item["is_active"] = bool(item.get("active"))

            output.append(item)

        return output

    except Exception:
        logger.exception("Unable to retrieve alerts.")
        return []


def get_alert(
    alert_id: int,
    owner_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve one alert owned by the current user."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(alert_id)

    if numeric_id is None:
        return None

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM alerts
                WHERE id = ? AND owner_id = ?
                """,
                (numeric_id, owner),
            ).fetchone()

        result = _row_to_dict(row)

        if result is not None:
            result["value"] = result.get("threshold")
            result["condition"] = result.get("operator")
            result["is_active"] = bool(result.get("active"))

        return result

    except Exception:
        logger.exception("Unable to retrieve alert.")
        return None


# ---------------------------------------------------------------------
# ALERT STATUS MANAGEMENT
# ---------------------------------------------------------------------

def set_alert_active(
    alert_id: int,
    active: bool,
    owner_id: Optional[str] = None,
) -> bool:
    """Enable or disable an alert."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(alert_id)

    if numeric_id is None:
        return False

    active_value = 1 if bool(active) else 0

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                UPDATE alerts
                SET active = ?,
                    updated_at = ?
                WHERE id = ? AND owner_id = ?
                """,
                (
                    active_value,
                    _utc_now(),
                    numeric_id,
                    owner,
                ),
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to change alert status.")
        return False


def delete_alert(
    alert_id: int,
    owner_id: Optional[str] = None,
) -> bool:
    """Delete an alert owned by the current user."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(alert_id)

    if numeric_id is None:
        return False

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM alerts
                WHERE id = ? AND owner_id = ?
                """,
                (numeric_id, owner),
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to delete alert.")
        return False


def update_alert_threshold(
    alert_id: int,
    threshold: float,
    owner_id: Optional[str] = None,
) -> bool:
    """Change the numeric threshold of an existing alert."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(alert_id)
    numeric_threshold = _to_float(threshold)

    if numeric_id is None or numeric_threshold is None:
        return False

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                UPDATE alerts
                SET threshold = ?,
                    updated_at = ?
                WHERE id = ? AND owner_id = ?
                """,
                (
                    numeric_threshold,
                    _utc_now(),
                    numeric_id,
                    owner,
                ),
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to update alert threshold.")
        return False


# ---------------------------------------------------------------------
# ALERT EVALUATION
# ---------------------------------------------------------------------

def _extract_metric_value(
    alert: dict[str, Any],
    quote: Any,
) -> Optional[float]:
    """Extract the requested metric from a quote or metric dictionary."""
    if quote is None:
        return None

    metric = _clean_text(
        alert.get("metric"),
        max_length=80,
        default="price",
    ).lower()

    if isinstance(quote, (int, float)):
        return _to_float(quote)

    if not isinstance(quote, dict):
        try:
            quote = dict(quote)
        except Exception:
            return None

    metric_fields = {
        "price": ["close", "price", "last_price"],
        "close": ["close", "price", "last_price"],
        "last_price": ["last_price", "close", "price"],
        "change": ["change", "change_percent"],
        "change_percent": ["change_percent", "change"],
        "volume": ["volume"],
        "rsi": ["rsi"],
        "score": ["score"],
    }

    candidates = metric_fields.get(metric, [metric])

    for field in candidates:
        if field in quote:
            value = _to_float(quote.get(field))

            if value is not None:
                return value

    return None


def _compare_values(
    observed: float,
    operator: str,
    threshold: float,
) -> bool:
    """Perform a numeric comparison."""
    if operator == ">":
        return observed > threshold

    if operator == ">=":
        return observed >= threshold

    if operator == "<":
        return observed < threshold

    if operator == "<=":
        return observed <= threshold

    if operator == "==":
        return math_is_close(observed, threshold)

    if operator == "!=":
        return not math_is_close(observed, threshold)

    if operator == "crosses_above":
        return observed >= threshold

    if operator == "crosses_below":
        return observed <= threshold

    return False


def math_is_close(
    first: float,
    second: float,
    tolerance: float = 1e-8,
) -> bool:
    """Compare floating-point values with a tolerance."""
    return abs(first - second) <= tolerance


def evaluate_alert(
    alert: dict[str, Any],
    quote: Any = None,
    return_details: bool = False,
) -> Any:
    """
    Evaluate an alert against a supplied quote or metric value.

    Parameters
    ----------
    alert:
        An alert dictionary, usually returned by get_alerts().

    quote:
        A quote dictionary, such as:
            {
                "close": 1500,
                "change": 1.5,
                "volume": 100000
            }

        A numeric input is also accepted and is treated as the observed
        metric value.

    return_details:
        False:
            Return a boolean condition result.

        True:
            Return a detailed dictionary.

    Note:
        This function evaluates a threshold condition. It does not itself
        monitor the market continuously or send notifications.
    """
    if not isinstance(alert, dict):
        return False if not return_details else {
            "available": False,
            "triggered": False,
            "message": "Invalid alert object.",
        }

    active = bool(
        alert.get("active", alert.get("is_active", True))
    )

    if not active:
        details = {
            "available": False,
            "triggered": False,
            "message": "Alert is disabled.",
            "observed_value": None,
        }

        return details if return_details else False

    observed = _extract_metric_value(alert, quote)

    threshold = _to_float(
        alert.get("threshold", alert.get("value"))
    )

    operator = _clean_operator(
        alert.get("operator", alert.get("condition", ">="))
    )

    if observed is None or threshold is None:
        details = {
            "available": False,
            "triggered": False,
            "message": "Observed value or alert threshold is unavailable.",
            "observed_value": observed,
            "threshold": threshold,
        }

        return details if return_details else False

    triggered = _compare_values(
        observed,
        operator,
        threshold,
    )

    details = {
        "available": True,
        "triggered": triggered,
        "observed_value": observed,
        "threshold": threshold,
        "operator": operator,
        "message": (
            "Alert condition met."
            if triggered
            else "Alert condition not met."
        ),
    }

    return details if return_details else triggered


def record_alert_observation(
    alert_id: int,
    observed_value: float,
    triggered: bool = False,
    owner_id: Optional[str] = None,
) -> bool:
    """Save the latest observed metric for an alert."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(alert_id)
    observed = _to_float(observed_value)

    if numeric_id is None or observed is None:
        return False

    now = _utc_now()

    try:
        with get_connection() as connection:
            if triggered:
                connection.execute(
                    """
                    UPDATE alerts
                    SET last_observed_value = ?,
                        last_triggered_at = ?,
                        trigger_count = trigger_count + 1,
                        updated_at = ?
                    WHERE id = ? AND owner_id = ?
                    """,
                    (
                        observed,
                        now,
                        now,
                        numeric_id,
                        owner,
                    ),
                )
            else:
                connection.execute(
                    """
                    UPDATE alerts
                    SET last_observed_value = ?,
                        updated_at = ?
                    WHERE id = ? AND owner_id = ?
                    """,
                    (
                        observed,
                        now,
                        numeric_id,
                        owner,
                    ),
                )

        return True

    except Exception:
        logger.exception("Unable to save alert observation.")
        return False


# ---------------------------------------------------------------------
# RESEARCH NOTES
# ---------------------------------------------------------------------

def save_note(
    symbol: str = "",
    title: str = "",
    body: Optional[str] = None,
    tags: Optional[list[str]] = None,
    note_id: Optional[int] = None,
    owner_id: Optional[str] = None,
    **kwargs: Any,
) -> Optional[int]:
    """
    Create or update a research note.

    Supported forms:

        save_note("RELIANCE.NS", "My research note")

        save_note(
            symbol="RELIANCE.NS",
            title="Valuation analysis",
            body="My observations..."
        )

    Returns:
        Note ID when successful, otherwise None.
    """
    owner = _clean_owner_id(owner_id)

    normalized_symbol = _clean_symbol(symbol) if symbol else ""

    if body is None:
        body = kwargs.get("content")

    # If only a title-like second argument is supplied, preserve it
    # as the note content rather than discarding it.
    if body is None:
        body = title
        title = (
            f"{normalized_symbol} research"
            if normalized_symbol
            else "Research note"
        )

    clean_title = _clean_text(
        title,
        max_length=200,
        default="Research note",
    )

    clean_body = _clean_text(
        body,
        max_length=50000,
    )

    clean_tags = [
        _clean_text(tag, max_length=50)
        for tag in (tags or [])
        if _clean_text(tag, max_length=50)
    ][:30]

    tags_json = _json_encode(clean_tags)

    now = _utc_now()
    numeric_note_id = _to_int(note_id)

    try:
        with get_connection() as connection:
            if numeric_note_id is not None:
                cursor = connection.execute(
                    """
                    UPDATE research_notes
                    SET symbol = ?,
                        title = ?,
                        body = ?,
                        tags = ?,
                        updated_at = ?
                    WHERE id = ? AND owner_id = ?
                    """,
                    (
                        normalized_symbol,
                        clean_title,
                        clean_body,
                        tags_json,
                        now,
                        numeric_note_id,
                        owner,
                    ),
                )

                if cursor.rowcount == 0:
                    return None

                saved_id = numeric_note_id

            else:
                cursor = connection.execute(
                    """
                    INSERT INTO research_notes (
                        owner_id,
                        symbol,
                        title,
                        body,
                        tags,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        owner,
                        normalized_symbol,
                        clean_title,
                        clean_body,
                        tags_json,
                        now,
                        now,
                    ),
                )

                saved_id = cursor.lastrowid

        log_activity(
            "research_note_save",
            f"Saved research note: {clean_title}",
            {
                "note_id": saved_id,
                "symbol": normalized_symbol,
            },
            owner,
        )

        return int(saved_id) if saved_id is not None else None

    except Exception:
        logger.exception("Unable to save research note.")
        return None


def get_notes(
    symbol: Optional[str] = None,
    limit: int = 500,
    owner_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve notes for the current owner."""
    owner = _clean_owner_id(owner_id)

    conditions = ["owner_id = ?"]
    values: list[Any] = [owner]

    if symbol:
        normalized_symbol = _clean_symbol(symbol)

        if normalized_symbol:
            conditions.append("symbol = ?")
            values.append(normalized_symbol)

    row_limit = max(1, min(_to_int(limit) or 500, 2000))

    values.append(row_limit)

    where_clause = " AND ".join(conditions)

    try:
        with get_connection() as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM research_notes
                WHERE {where_clause}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                values,
            ).fetchall()

        output: list[dict[str, Any]] = []

        for row in rows:
            item = dict(row)
            item["tags"] = _json_decode(item.get("tags"), [])
            item["content"] = item.get("body", "")
            output.append(item)

        return output

    except Exception:
        logger.exception("Unable to retrieve research notes.")
        return []


def get_note(
    note_id: int,
    owner_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve one research note."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(note_id)

    if numeric_id is None:
        return None

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM research_notes
                WHERE id = ? AND owner_id = ?
                """,
                (numeric_id, owner),
            ).fetchone()

        item = _row_to_dict(row)

        if item is not None:
            item["tags"] = _json_decode(item.get("tags"), [])
            item["content"] = item.get("body", "")

        return item

    except Exception:
        logger.exception("Unable to retrieve research note.")
        return None


def delete_note(
    note_id: int,
    owner_id: Optional[str] = None,
) -> bool:
    """Delete a research note."""
    owner = _clean_owner_id(owner_id)
    numeric_id = _to_int(note_id)

    if numeric_id is None:
        return False

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM research_notes
                WHERE id = ? AND owner_id = ?
                """,
                (numeric_id, owner),
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to delete research note.")
        return False


# ---------------------------------------------------------------------
# USER PREFERENCES
# ---------------------------------------------------------------------

def set_preference(
    key: str,
    value: Any,
    owner_id: Optional[str] = None,
) -> bool:
    """Create or update a preference for the current owner."""
    owner = _clean_owner_id(owner_id)

    preference_key = _clean_text(key, 100)

    if not preference_key:
        return False

    serialized_value = _json_encode(value)

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO user_preferences (
                    owner_id,
                    preference_key,
                    preference_value,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(owner_id, preference_key)
                DO UPDATE SET
                    preference_value = excluded.preference_value,
                    updated_at = excluded.updated_at
                """,
                (
                    owner,
                    preference_key,
                    serialized_value,
                    _utc_now(),
                ),
            )

        return True

    except Exception:
        logger.exception("Unable to save user preference.")
        return False


def get_preference(
    key: str,
    default: Any = None,
    owner_id: Optional[str] = None,
) -> Any:
    """Retrieve a stored preference."""
    owner = _clean_owner_id(owner_id)

    preference_key = _clean_text(key, 100)

    if not preference_key:
        return default

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT preference_value
                FROM user_preferences
                WHERE owner_id = ? AND preference_key = ?
                """,
                (owner, preference_key),
            ).fetchone()

        if row is None:
            return default

        return _json_decode(
            row["preference_value"],
            default,
        )

    except Exception:
        logger.exception("Unable to retrieve preference.")
        return default


def delete_preference(
    key: str,
    owner_id: Optional[str] = None,
) -> bool:
    """Delete a stored preference."""
    owner = _clean_owner_id(owner_id)
    preference_key = _clean_text(key, 100)

    if not preference_key:
        return False

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM user_preferences
                WHERE owner_id = ? AND preference_key = ?
                """,
                (owner, preference_key),
            )

        return cursor.rowcount > 0

    except Exception:
        logger.exception("Unable to delete preference.")
        return False


# ---------------------------------------------------------------------
# DATABASE INFORMATION
# ---------------------------------------------------------------------

def database_status() -> dict[str, Any]:
    """Return basic database status and record counts."""
    result: dict[str, Any] = {
        "available": False,
        "path": str(DB_PATH),
        "database_name": DB_PATH.name,
        "watchlist_count": 0,
        "alert_count": 0,
        "note_count": 0,
        "message": "",
    }

    try:
        with get_connection() as connection:
            for table, key in [
                ("watchlist", "watchlist_count"),
                ("alerts", "alert_count"),
                ("research_notes", "note_count"),
            ]:
                row = connection.execute(
                    f"SELECT COUNT(*) AS count FROM {table}"
                ).fetchone()

                result[key] = int(row["count"])

        result["available"] = True
        result["message"] = "Database connection successful."

    except Exception as exc:
        logger.exception("Unable to retrieve database status.")
        result["message"] = str(exc)

    return result


def database_backup(
    backup_path: str,
) -> bool:
    """
    Create a consistent SQLite backup.

    The destination directory is created automatically.
    """
    destination = Path(backup_path).expanduser()

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        _prepare_database_directory()

        source_connection = sqlite3.connect(
            str(DB_PATH),
            timeout=DATABASE_TIMEOUT_SECONDS,
        )

        destination_connection = sqlite3.connect(
            str(destination),
            timeout=DATABASE_TIMEOUT_SECONDS,
        )

        try:
            source_connection.backup(destination_connection)
            destination_connection.commit()

        finally:
            destination_connection.close()
            source_connection.close()

        return True

    except Exception:
        logger.exception("Database backup failed.")
        return False


# ---------------------------------------------------------------------
# MODULE INITIALIZATION
# ---------------------------------------------------------------------

def ensure_ready() -> bool:
    """Convenience alias for database initialization."""
    return initialize()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("STOCKVISION AI — Storage Engine")
    print("--------------------------------")

    initialized = initialize()

    print("Database initialized:", initialized)

    if initialized:
        print("\nDatabase status:")
        print(database_status())

        print("\nCurrent watchlist:")
        print(get_watchlist())

        print("\nCurrent alerts:")
        print(get_alerts())

        print("\nCurrent research notes:")
        print(get_notes())

        print("\nStorage engine execution completed.")
