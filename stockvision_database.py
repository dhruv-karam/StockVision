"""STOCKVISION user-scoped persistence layer.

Responsibilities:
- Own SQLite connection/transaction lifecycle.
- Create and migrate application tables.
- Read and write user-owned watchlists, alerts, notes and preferences.
- Resolve the Google OIDC subject in the active Streamlit session per call.

Keep UI rendering and market-data provider calls out of this module.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

DB_PATH = Path(os.getenv("STOCKVISION_DB", "stockvision.db"))


def _auth_claim(user_object: Any, claim: str, default: str = "") -> str:
    """Read one OIDC claim from Streamlit's dict-like user object."""
    try:
        value = user_object.get(claim, default)
    except Exception:
        value = getattr(user_object, claim, default)
    return str(value or default).strip()


def _active_user_id() -> str:
    """Resolve the current session's immutable Google subject."""
    active_user = st.user
    if not bool(getattr(active_user, "is_logged_in", False)):
        raise PermissionError("Sign in with Google before accessing personal data.")
    subject = _auth_claim(active_user, "sub")
    if not subject:
        raise PermissionError("The authenticated Google account has no stable subject identifier.")
    return "google:" + subject


class SQLiteDatabase:
    """Own SQLite connection setup and transaction lifecycle in one place."""

    def __init__(self, path: Path, timeout_seconds: int = 20) -> None:
        self.path = Path(path)
        self.timeout_seconds = int(timeout_seconds)

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(
            str(self.path), timeout=self.timeout_seconds, check_same_thread=False
        )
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


DATABASE = SQLiteDatabase(DB_PATH)


@contextmanager
def db_connection():
    """Compatibility facade for the owner-scoped repository functions."""
    with DATABASE.connection() as con:
        yield con


def _archive_legacy_unscoped_tables(con: sqlite3.Connection) -> list[str]:
    """Rename prior shared personal-data tables instead of silently deleting them.

    Archived rows are deliberately not imported into any authenticated account:
    the old schema did not provide trustworthy per-Google-user ownership.
    """
    legacy_tables = (
        "saved_watchlist_items",
        "saved_watchlists",
        "watchlist",
        "alerts",
        "research_notes",
        "app_settings",
    )
    archived: list[str] = []
    for table_name in legacy_tables:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        if exists is None:
            continue

        archive_name = f"legacy_unscoped_v1_{table_name}"
        archive_exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (archive_name,),
        ).fetchone()
        if archive_exists is not None:
            raise RuntimeError(
                f"Cannot safely archive {table_name}: {archive_name} already exists."
            )

        # The identifiers are selected exclusively from the fixed allowlist above.
        con.execute(
            f'ALTER TABLE "{table_name}" RENAME TO "{archive_name}"'
        )
        archived.append(archive_name)

    return archived


def db_init() -> None:
    """Create shared market-data tables and clean, owner-scoped user tables."""
    owner_user_id = _active_user_id()
    provider_subject = _auth_claim(st.user, 'sub')
    user_email = _auth_claim(st.user, 'email')
    user_name = _auth_claim(st.user, 'name') or user_email.split('@')[0]
    picture_url = _auth_claim(st.user, 'picture')

    with db_connection() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS app_schema_migrations "
            "(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        personal_migration = "per_user_workspaces_v1"
        applied = con.execute(
            "SELECT 1 FROM app_schema_migrations WHERE version=?",
            (personal_migration,),
        ).fetchone()

        if applied is None:
            # Keep older shared records available for an explicit, owner-reviewed
            # migration. Never assign unscoped legacy records to the first login.
            _archive_legacy_unscoped_tables(con)

        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                provider TEXT NOT NULL DEFAULT 'google',
                provider_subject TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL DEFAULT '',
                full_name TEXT NOT NULL DEFAULT '',
                picture_url TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_login_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                owner_user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL,
                PRIMARY KEY (owner_user_id, symbol),
                FOREIGN KEY (owner_user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                operator TEXT NOT NULL,
                threshold REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (owner_user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS research_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (owner_user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS saved_watchlists (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                sort_order INTEGER NOT NULL DEFAULT 0,
                UNIQUE(owner_user_id, name),
                FOREIGN KEY (owner_user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS saved_watchlist_items (
                watchlist_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL,
                sort_order INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (watchlist_id, symbol),
                FOREIGN KEY (watchlist_id) REFERENCES saved_watchlists(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                owner_user_id TEXT NOT NULL,
                setting_key TEXT NOT NULL,
                setting_value TEXT NOT NULL,
                PRIMARY KEY (owner_user_id, setting_key),
                FOREIGN KEY (owner_user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_alerts_owner_created
                ON alerts(owner_user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_research_notes_owner_created
                ON research_notes(owner_user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_saved_watchlists_owner_order
                ON saved_watchlists(owner_user_id, sort_order, created_at);
            CREATE INDEX IF NOT EXISTS idx_saved_watchlist_items_list_order
                ON saved_watchlist_items(watchlist_id, sort_order, added_at);
            CREATE INDEX IF NOT EXISTS idx_app_settings_owner_key
                ON app_settings(owner_user_id, setting_key);

            CREATE TABLE IF NOT EXISTS forecast_news_archive (
                article_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                link TEXT NOT NULL DEFAULT '',
                published_at TEXT NOT NULL,
                sentiment_score REAL NOT NULL DEFAULT 0,
                event_tags TEXT NOT NULL DEFAULT '',
                retrieved_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_forecast_news_symbol_time
                ON forecast_news_archive(symbol, published_at);

            CREATE TABLE IF NOT EXISTS forecast_news_polls (
                symbol TEXT NOT NULL,
                polled_at TEXT NOT NULL,
                item_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(symbol, polled_at)
            );
            CREATE INDEX IF NOT EXISTS idx_forecast_news_polls_symbol_time
                ON forecast_news_polls(symbol, polled_at);
            """
        )

        now = datetime.now(timezone.utc).isoformat()
        con.execute(
            """
            INSERT INTO user_profiles(
                user_id, provider, provider_subject, email, full_name,
                picture_url, created_at, last_login_at
            ) VALUES(?, 'google', ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                email=excluded.email,
                full_name=excluded.full_name,
                picture_url=excluded.picture_url,
                last_login_at=excluded.last_login_at
            """,
            (
                owner_user_id, provider_subject, user_email,
                user_name, picture_url, now, now,
            ),
        )

        # Every new account receives one empty default watchlist, never another
        # account's historical lists, stocks, alerts, notes or preferences.
        own_list_count = int(con.execute(
            "SELECT COUNT(*) FROM saved_watchlists WHERE owner_user_id=?",
            (owner_user_id,),
        ).fetchone()[0])

        if own_list_count == 0:
            con.execute(
                "INSERT INTO saved_watchlists(owner_user_id,name,created_at,sort_order) "
                "VALUES(?,?,?,0)",
                (owner_user_id, "Watchlist 1", now),
            )

        if applied is None:
            con.execute(
                "INSERT INTO app_schema_migrations(version,applied_at) VALUES(?,?)",
                (personal_migration, now),
            )


def db_get_settings(setting_keys: list[str]) -> dict[str, str]:
    """Fetch multiple private settings for the active user in one round trip."""
    owner_user_id = _active_user_id()
    keys = list(dict.fromkeys(str(key) for key in setting_keys if str(key)))

    if not keys:
        return {}

    placeholders = ",".join("?" for _ in keys)

    with db_connection() as con:
        rows = con.execute(
            f"SELECT setting_key, setting_value FROM app_settings "
            f"WHERE owner_user_id=? AND setting_key IN ({placeholders})",
            (owner_user_id, *keys),
        ).fetchall()

    return {
        str(row["setting_key"]): str(row["setting_value"])
        for row in rows
    }


def db_set_settings(values: dict[str, str]) -> None:
    """Upsert several private settings atomically for the active user."""
    owner_user_id = _active_user_id()

    rows = [
        (owner_user_id, str(key), str(value))
        for key, value in values.items() if str(key)
    ]

    if not rows:
        return

    with db_connection() as con:
        con.executemany(
            "INSERT INTO app_settings(owner_user_id,setting_key,setting_value) "
            "VALUES(?,?,?) ON CONFLICT(owner_user_id,setting_key) "
            "DO UPDATE SET setting_value=excluded.setting_value",
            rows,
        )


def db_get_watchlist_names() -> list[str]:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        rows = con.execute(
            "SELECT name FROM saved_watchlists WHERE owner_user_id=? "
            "ORDER BY sort_order, created_at, id",
            (owner_user_id,),
        ).fetchall()

    return [str(row[0]) for row in rows]


def db_get_watchlist_counts() -> dict[str, int]:
    """Return item counts for all of the signed-in user's lists in one query."""
    owner_user_id = _active_user_id()

    with db_connection() as con:
        rows = con.execute(
            "SELECT w.name, COUNT(i.symbol) AS item_count "
            "FROM saved_watchlists w "
            "LEFT JOIN saved_watchlist_items i ON i.watchlist_id=w.id "
            "WHERE w.owner_user_id=? "
            "GROUP BY w.id, w.name "
            "ORDER BY w.sort_order, w.created_at, w.id",
            (owner_user_id,),
        ).fetchall()

    return {
        str(row["name"]): int(row["item_count"])
        for row in rows
    }


def db_get_symbol_watchlist_names(symbol: str) -> list[str]:
    """Return this user's lists containing one symbol with a single SQL query."""
    owner_user_id = _active_user_id()
    clean_symbol = str(symbol or "").strip().upper()

    if not clean_symbol:
        return []

    with db_connection() as con:
        rows = con.execute(
            "SELECT w.name FROM saved_watchlists w "
            "JOIN saved_watchlist_items i ON i.watchlist_id=w.id "
            "WHERE w.owner_user_id=? AND UPPER(i.symbol)=? "
            "ORDER BY w.sort_order, w.created_at, w.id",
            (owner_user_id, clean_symbol),
        ).fetchall()

    return [str(row["name"]) for row in rows]


def db_reorder_watchlists(ordered_names: list[str]) -> None:
    """Persist the current user's visible watchlist order."""
    owner_user_id = _active_user_id()

    with db_connection() as con:
        existing = {
            str(row["name"])
            for row in con.execute(
                "SELECT name FROM saved_watchlists WHERE owner_user_id=?",
                (owner_user_id,),
            ).fetchall()
        }

        ordered = [name for name in ordered_names if name in existing]

        for position, name in enumerate(ordered):
            con.execute(
                "UPDATE saved_watchlists SET sort_order=? "
                "WHERE owner_user_id=? AND name=?",
                (position, owner_user_id, name),
            )


def db_reorder_watchlist_items(
    watchlist_name: str,
    ordered_symbols: list[str],
) -> None:
    """Persist item order only for a watchlist owned by the current user."""
    owner_user_id = _active_user_id()

    with db_connection() as con:
        row = con.execute(
            "SELECT id FROM saved_watchlists "
            "WHERE owner_user_id=? AND name=?",
            (owner_user_id, watchlist_name),
        ).fetchone()

        if row is None:
            raise ValueError("Selected watchlist does not exist.")

        list_id = int(row["id"])

        existing = {
            str(item["symbol"])
            for item in con.execute(
                "SELECT symbol FROM saved_watchlist_items WHERE watchlist_id=?",
                (list_id,),
            ).fetchall()
        }

        ordered = [symbol for symbol in ordered_symbols if symbol in existing]

        for position, symbol in enumerate(ordered):
            con.execute(
                "UPDATE saved_watchlist_items SET sort_order=? "
                "WHERE watchlist_id=? AND symbol=?",
                (position, list_id, symbol),
            )


def db_create_watchlist(name: str) -> None:
    owner_user_id = _active_user_id()
    clean = str(name or "").strip()

    if not clean:
        raise ValueError("Enter a name for the watchlist.")

    with db_connection() as con:
        count = int(con.execute(
            "SELECT COUNT(*) FROM saved_watchlists WHERE owner_user_id=?",
            (owner_user_id,),
        ).fetchone()[0])

        existing = con.execute(
            "SELECT 1 FROM saved_watchlists "
            "WHERE owner_user_id=? AND lower(name)=lower(?)",
            (owner_user_id, clean),
        ).fetchone()

        if existing:
            raise ValueError("A watchlist with that name already exists.")

        if count >= 20:
            raise ValueError("You can create up to 20 watchlists.")

        next_order = int(con.execute(
            "SELECT COALESCE(MAX(sort_order), -1) + 1 "
            "FROM saved_watchlists WHERE owner_user_id=?",
            (owner_user_id,),
        ).fetchone()[0])

        con.execute(
            "INSERT INTO saved_watchlists(owner_user_id,name,created_at,sort_order) "
            "VALUES(?,?,?,?)",
            (
                owner_user_id,
                clean,
                datetime.now(timezone.utc).isoformat(),
                next_order,
            ),
        )


def db_rename_watchlist(old_name: str, new_name: str) -> None:
    owner_user_id = _active_user_id()
    clean = str(new_name or "").strip()

    if not clean:
        raise ValueError("Enter a valid watchlist name.")

    with db_connection() as con:
        exists = con.execute(
            "SELECT 1 FROM saved_watchlists "
            "WHERE owner_user_id=? AND lower(name)=lower(?) AND name<>?",
            (owner_user_id, clean, old_name),
        ).fetchone()

        if exists:
            raise ValueError("A watchlist with that name already exists.")

        result = con.execute(
            "UPDATE saved_watchlists SET name=? "
            "WHERE owner_user_id=? AND name=?",
            (clean, owner_user_id, old_name),
        )

        if result.rowcount == 0:
            raise ValueError("This watchlist no longer exists.")


def db_delete_watchlist(name: str) -> None:
    owner_user_id = _active_user_id()
    clean_name = str(name or "").strip()

    with db_connection() as con:
        row = con.execute(
            "SELECT id FROM saved_watchlists "
            "WHERE owner_user_id=? AND name=?",
            (owner_user_id, clean_name),
        ).fetchone()

        if row is None:
            raise ValueError("This watchlist no longer exists.")

        count = int(con.execute(
            "SELECT COUNT(*) FROM saved_watchlists WHERE owner_user_id=?",
            (owner_user_id,),
        ).fetchone()[0])

        if count <= 1:
            raise ValueError("Keep at least one watchlist.")

        list_id = int(row["id"])

        symbols = [
            str(item["symbol"])
            for item in con.execute(
                "SELECT symbol FROM saved_watchlist_items WHERE watchlist_id=?",
                (list_id,),
            ).fetchall()
        ]

        con.execute(
            "DELETE FROM saved_watchlists WHERE id=? AND owner_user_id=?",
            (list_id, owner_user_id),
        )

        for symbol in symbols:
            still_saved = con.execute(
                "SELECT 1 FROM saved_watchlist_items i "
                "JOIN saved_watchlists w ON w.id=i.watchlist_id "
                "WHERE w.owner_user_id=? AND i.symbol=? LIMIT 1",
                (owner_user_id, symbol),
            ).fetchone()

            if still_saved is None:
                con.execute(
                    "DELETE FROM watchlist WHERE owner_user_id=? AND symbol=?",
                    (owner_user_id, symbol),
                )


def db_add_watch(
    symbol: str,
    label: str = "",
    watchlist_name: str = "Watchlist 1",
) -> None:
    owner_user_id = _active_user_id()
    clean_symbol = str(symbol or "").strip().upper()
    clean_label = str(label or clean_symbol).strip()

    if not clean_symbol:
        raise ValueError("Enter a valid stock symbol.")

    with db_connection() as con:
        row = con.execute(
            "SELECT id FROM saved_watchlists "
            "WHERE owner_user_id=? AND name=?",
            (owner_user_id, watchlist_name),
        ).fetchone()

        if row is None:
            raise ValueError("Selected watchlist does not exist.")

        watch_id = int(row[0])

        exists = con.execute(
            "SELECT 1 FROM saved_watchlist_items "
            "WHERE watchlist_id=? AND symbol=?",
            (watch_id, clean_symbol),
        ).fetchone()

        count = int(con.execute(
            "SELECT COUNT(*) FROM saved_watchlist_items WHERE watchlist_id=?",
            (watch_id,),
        ).fetchone()[0])

        if exists:
            con.execute(
                "UPDATE saved_watchlist_items SET label=? "
                "WHERE watchlist_id=? AND symbol=?",
                (clean_label, watch_id, clean_symbol),
            )
        else:
            if count >= 50:
                raise ValueError("Each watchlist can contain up to 50 stocks.")

            next_order = int(con.execute(
                "SELECT COALESCE(MAX(sort_order), -1) + 1 "
                "FROM saved_watchlist_items WHERE watchlist_id=?",
                (watch_id,),
            ).fetchone()[0])

            con.execute(
                "INSERT INTO saved_watchlist_items"
                "(watchlist_id,symbol,label,added_at,sort_order) "
                "VALUES(?,?,?,?,?)",
                (
                    watch_id,
                    clean_symbol,
                    clean_label,
                    datetime.now(timezone.utc).isoformat(),
                    next_order,
                ),
            )

        con.execute(
            "INSERT INTO watchlist(owner_user_id,symbol,label,added_at) "
            "VALUES(?,?,?,?) "
            "ON CONFLICT(owner_user_id,symbol) "
            "DO UPDATE SET label=excluded.label",
            (
                owner_user_id,
                clean_symbol,
                clean_label,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def db_remove_watch(
    symbol: str,
    watchlist_name: str = "Watchlist 1",
) -> None:
    owner_user_id = _active_user_id()
    clean_symbol = str(symbol or "").strip().upper()

    with db_connection() as con:
        row = con.execute(
            "SELECT id FROM saved_watchlists "
            "WHERE owner_user_id=? AND name=?",
            (owner_user_id, watchlist_name),
        ).fetchone()

        if row:
            con.execute(
                "DELETE FROM saved_watchlist_items "
                "WHERE watchlist_id=? AND symbol=?",
                (int(row[0]), clean_symbol),
            )

        still_saved = con.execute(
            "SELECT 1 FROM saved_watchlist_items i "
            "JOIN saved_watchlists w ON w.id=i.watchlist_id "
            "WHERE w.owner_user_id=? AND i.symbol=? LIMIT 1",
            (owner_user_id, clean_symbol),
        ).fetchone()

        if not still_saved:
            con.execute(
                "DELETE FROM watchlist WHERE owner_user_id=? AND symbol=?",
                (owner_user_id, clean_symbol),
            )


def db_get_watchlist(
    watchlist_name: str = "Watchlist 1",
) -> pd.DataFrame:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        return pd.read_sql_query(
            "SELECT i.symbol,i.label,i.added_at "
            "FROM saved_watchlist_items i "
            "JOIN saved_watchlists w ON w.id=i.watchlist_id "
            "WHERE w.owner_user_id=? AND w.name=? "
            "ORDER BY i.sort_order, i.added_at DESC, i.symbol",
            con,
            params=(owner_user_id, watchlist_name),
        )


def db_get_all_saved_watch_symbols() -> set[str]:
    """Return symbols saved by the current user across their own lists."""
    owner_user_id = _active_user_id()

    with db_connection() as con:
        rows = con.execute(
            "SELECT DISTINCT UPPER(i.symbol) AS symbol "
            "FROM saved_watchlist_items i "
            "JOIN saved_watchlists w ON w.id=i.watchlist_id "
            "WHERE w.owner_user_id=?",
            (owner_user_id,),
        ).fetchall()

    return {str(row["symbol"]) for row in rows}


def db_set_symbol_watchlists(
    symbol: str,
    label: str,
    selected_names: list[str],
) -> None:
    """Set this user's memberships for one instrument atomically."""
    owner_user_id = _active_user_id()
    clean_symbol = str(symbol or "").strip().upper()
    clean_label = str(label or clean_symbol).strip()

    if not clean_symbol:
        raise ValueError("The selected instrument has no valid symbol.")

    selected = set(selected_names)

    with db_connection() as con:
        list_rows = con.execute(
            "SELECT id, name FROM saved_watchlists "
            "WHERE owner_user_id=? ORDER BY sort_order, created_at, id",
            (owner_user_id,),
        ).fetchall()

        id_by_name = {
            str(row["name"]): int(row["id"])
            for row in list_rows
        }

        if any(name not in id_by_name for name in selected):
            raise ValueError("One or more selected watchlists no longer exist.")

        for name in selected:
            list_id = id_by_name[name]

            exists = con.execute(
                "SELECT 1 FROM saved_watchlist_items "
                "WHERE watchlist_id=? AND symbol=?",
                (list_id, clean_symbol),
            ).fetchone()

            count = int(con.execute(
                "SELECT COUNT(*) FROM saved_watchlist_items WHERE watchlist_id=?",
                (list_id,),
            ).fetchone()[0])

            if exists is None and count >= 50:
                raise ValueError(
                    f"{name} is full (50/50). Remove a stock before adding this instrument."
                )

        for name, list_id in id_by_name.items():
            if name in selected:
                next_order = int(con.execute(
                    "SELECT COALESCE(MAX(sort_order), -1) + 1 "
                    "FROM saved_watchlist_items WHERE watchlist_id=?",
                    (list_id,),
                ).fetchone()[0])

                con.execute(
                    "INSERT INTO saved_watchlist_items"
                    "(watchlist_id,symbol,label,added_at,sort_order) "
                    "VALUES(?,?,?,?,?) "
                    "ON CONFLICT(watchlist_id,symbol) "
                    "DO UPDATE SET label=excluded.label",
                    (
                        list_id,
                        clean_symbol,
                        clean_label,
                        datetime.now(timezone.utc).isoformat(),
                        next_order,
                    ),
                )
            else:
                con.execute(
                    "DELETE FROM saved_watchlist_items "
                    "WHERE watchlist_id=? AND symbol=?",
                    (list_id, clean_symbol),
                )

        if selected:
            con.execute(
                "INSERT INTO watchlist(owner_user_id,symbol,label,added_at) "
                "VALUES(?,?,?,?) "
                "ON CONFLICT(owner_user_id,symbol) "
                "DO UPDATE SET label=excluded.label",
                (
                    owner_user_id,
                    clean_symbol,
                    clean_label,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        else:
            con.execute(
                "DELETE FROM watchlist WHERE owner_user_id=? AND symbol=?",
                (owner_user_id, clean_symbol),
            )


def db_create_alert(
    symbol: str,
    alert_type: str,
    operator: str,
    threshold: float,
    note: str = "",
) -> None:
    owner_user_id = _active_user_id()
    clean_note = str(note or "").strip()[:42]

    with db_connection() as con:
        con.execute(
            "INSERT INTO alerts"
            "(owner_user_id,symbol,alert_type,operator,threshold,created_at,note) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                owner_user_id,
                symbol,
                alert_type,
                operator,
                float(threshold),
                datetime.now(timezone.utc).isoformat(),
                clean_note,
            ),
        )


def db_get_alerts() -> pd.DataFrame:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        return pd.read_sql_query(
            "SELECT id,symbol,alert_type,operator,threshold,active,created_at,note "
            "FROM alerts WHERE owner_user_id=? ORDER BY created_at DESC",
            con,
            params=(owner_user_id,),
        )


def db_set_alert_active(alert_id: int, active: bool) -> None:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        con.execute(
            "UPDATE alerts SET active=? WHERE id=? AND owner_user_id=?",
            (int(active), int(alert_id), owner_user_id),
        )


def db_delete_alert(alert_id: int) -> None:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        con.execute(
            "DELETE FROM alerts WHERE id=? AND owner_user_id=?",
            (int(alert_id), owner_user_id),
        )


def db_delete_note(note_id: int) -> None:
    """Delete a research note only when it belongs to the active user."""
    owner_user_id = _active_user_id()

    with db_connection() as con:
        con.execute(
            "DELETE FROM research_notes WHERE id=? AND owner_user_id=?",
            (int(note_id), owner_user_id),
        )


def db_save_note(symbol: str, title: str, body: str) -> None:
    owner_user_id = _active_user_id()

    with db_connection() as con:
        con.execute(
            "INSERT INTO research_notes"
            "(owner_user_id,symbol,title,body,created_at) VALUES(?,?,?,?,?)",
            (
                owner_user_id,
                symbol,
                title,
                body,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def db_get_notes(symbol: str | None = None) -> pd.DataFrame:
    owner_user_id = _active_user_id()

    query = (
        "SELECT id,symbol,title,body,created_at "
        "FROM research_notes WHERE owner_user_id=?"
    )
    params: tuple[Any, ...] = (owner_user_id,)

    if symbol:
        query += " AND symbol=?"
        params = (owner_user_id, symbol)

    query += " ORDER BY created_at DESC"

    with db_connection() as con:
        return pd.read_sql_query(query, con, params=params)


__all__ = [
    "DB_PATH",
    "DATABASE",
    "SQLiteDatabase",
    "db_connection",
    "db_init",
    "db_get_watchlist_names",
    "db_get_watchlist_counts",
    "db_get_symbol_watchlist_names",
    "db_get_settings",
    "db_set_settings",
    "db_delete_note",
    "db_reorder_watchlists",
    "db_reorder_watchlist_items",
    "db_create_watchlist",
    "db_rename_watchlist",
    "db_delete_watchlist",
    "db_add_watch",
    "db_remove_watch",
    "db_get_watchlist",
    "db_get_all_saved_watch_symbols",
    "db_set_symbol_watchlists",
    "db_create_alert",
    "db_get_alerts",
    "db_set_alert_active",
    "db_delete_alert",
    "db_save_note",
    "db_get_notes",
]
