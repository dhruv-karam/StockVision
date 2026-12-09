"""STOCKVISION provider-neutral MCX persistence and history layer.

Kotak Neo is the active MCX market-data provider. Its adapter downloads the
MCX instrument master, requests read-only quote snapshots, and writes the
normalized contracts and quotes into this module's SQLite store. The app reads
contracts, quotes, ticks and locally accumulated candles from this store.

This module is storage/normalization infrastructure, not a separate broker or
market-data subscription. Legacy MFAPIS import helpers remain for migration
compatibility but are not called by the active MCX page.
"""
from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

MODULE_VERSION = "0.4.0"
DEFAULT_DATA_DIR = Path(os.getenv("STOCKVISION_MCX_DATA_DIR", str(Path(__file__).resolve().parent / "data" / "mcx")))
DB_PATH = Path(os.getenv("STOCKVISION_MCX_DB_PATH", str(DEFAULT_DATA_DIR / "market_data.sqlite3")))
GATEWAY_URL = os.getenv("STOCKVISION_MCX_GATEWAY_URL", "").strip().rstrip("/")
GATEWAY_TOKEN = os.getenv("STOCKVISION_MCX_GATEWAY_TOKEN", "").strip()


def is_mcx_symbol(symbol: Any) -> bool:
    value = str(symbol or "").strip().upper()
    return value.startswith("MCX:") or value.endswith(".MCX") or ".MCX." in value


def canonical_symbol(instrument_id: Any) -> str:
    value = str(instrument_id or "").strip()
    if not value or any(ch in value for ch in "\r\n\x00"):
        raise ValueError("A valid MCX instrument identifier is required.")
    return value if value.upper().startswith("MCX:") else f"MCX:{value}"


def instrument_id_from_symbol(symbol: Any) -> str:
    value = str(symbol or "").strip()
    if value.upper().startswith("MCX:"):
        return value.split(":", 1)[1].strip()
    if value.upper().endswith(".MCX"):
        return value[:-4].strip()
    return value


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS mcx_contracts (
            instrument_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            commodity TEXT NOT NULL DEFAULT '',
            product TEXT NOT NULL DEFAULT '',
            expiry TEXT,
            option_type TEXT,
            strike REAL,
            lot_size REAL,
            tick_size REAL,
            quotation_unit TEXT,
            contract_month TEXT,
            raw_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_mcx_contracts_symbol ON mcx_contracts(symbol);
        CREATE INDEX IF NOT EXISTS idx_mcx_contracts_expiry ON mcx_contracts(expiry);

        CREATE TABLE IF NOT EXISTS mcx_quotes (
            instrument_id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            ltp REAL,
            ltq REAL,
            bid REAL,
            bid_qty REAL,
            ask REAL,
            ask_qty REAL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            total_traded_qty REAL,
            open_interest REAL,
            atp REAL,
            value REAL,
            source TEXT NOT NULL DEFAULT 'MCX Direct Feed',
            raw_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS mcx_ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            ltp REAL NOT NULL,
            total_traded_qty REAL,
            open_interest REAL,
            source TEXT NOT NULL DEFAULT 'MCX Direct Feed',
            UNIQUE(instrument_id, ts, ltp, total_traded_qty)
        );
        CREATE INDEX IF NOT EXISTS idx_mcx_ticks_contract_ts ON mcx_ticks(instrument_id, ts);

        CREATE TABLE IF NOT EXISTS mcx_candles (
            instrument_id TEXT NOT NULL,
            interval TEXT NOT NULL,
            ts TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL DEFAULT 0,
            open_interest REAL,
            source TEXT NOT NULL DEFAULT 'MCX Direct Feed',
            PRIMARY KEY(instrument_id, interval, ts)
        );
        CREATE INDEX IF NOT EXISTS idx_mcx_candles_contract_interval_ts
            ON mcx_candles(instrument_id, interval, ts);

        CREATE TABLE IF NOT EXISTS mcx_feed_state (
            id INTEGER PRIMARY KEY CHECK(id=1),
            connected INTEGER NOT NULL DEFAULT 0,
            last_heartbeat TEXT,
            last_message TEXT,
            last_error TEXT,
            feed_type TEXT,
            updated_at TEXT NOT NULL
        );
        """
    )
    # Safe in-place migration for databases created by earlier STOCKVISION builds.
    contract_columns = {row[1] for row in conn.execute("PRAGMA table_info(mcx_contracts)").fetchall()}
    if "contract_month" not in contract_columns:
        conn.execute("ALTER TABLE mcx_contracts ADD COLUMN contract_month TEXT")
    conn.commit()


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(str(value).replace(",", "").strip())
        return result if pd.notna(result) else None
    except (TypeError, ValueError):
        return None


def _timestamp(value: Any = None) -> str:
    if value is None or value == "":
        stamp = datetime.now(timezone.utc)
    else:
        stamp = pd.Timestamp(value).to_pydatetime()
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        else:
            stamp = stamp.astimezone(timezone.utc)
    return stamp.isoformat(timespec="milliseconds")


def ingest_quote(message: dict[str, Any], *, update_feed_state: bool = True) -> None:
    """Persist one decoded MCX L1 quote/trade update.

    The feed decoder should map the exchange message to this normalized shape:
    instrument_id, timestamp, ltp, ltq, bid, bid_qty, ask, ask_qty, open,
    high, low, close, total_traded_qty, open_interest, atp, value.
    """
    if not isinstance(message, dict):
        raise TypeError("MCX quote message must be a mapping.")
    instrument_id = str(message.get("instrument_id") or message.get("security_id") or "").strip()
    ltp = _number(message.get("ltp", message.get("last_traded_price")))
    if not instrument_id or ltp is None or ltp <= 0:
        raise ValueError("MCX quote requires an instrument_id and a positive LTP.")
    ts = _timestamp(
        message.get("captured_at")
        or message.get("capture_timestamp")
        or message.get("timestamp")
        or message.get("ts")
        or message.get("last_trade_time")
    )
    source = str(message.get("source") or "MCX Market Data")[:100]
    fields = {
        "ltp": ltp,
        "ltq": _number(message.get("ltq")),
        "bid": _number(message.get("bid", message.get("buy_price"))),
        "bid_qty": _number(message.get("bid_qty", message.get("buy_qty"))),
        "ask": _number(message.get("ask", message.get("sell_price"))),
        "ask_qty": _number(message.get("ask_qty", message.get("sell_qty"))),
        "open": _number(message.get("open")),
        "high": _number(message.get("high")),
        "low": _number(message.get("low")),
        "close": _number(message.get("close", message.get("previous_close"))),
        "total_traded_qty": _number(message.get("total_traded_qty", message.get("volume"))),
        "open_interest": _number(message.get("open_interest", message.get("oi"))),
        "atp": _number(message.get("atp", message.get("average_traded_price"))),
        "value": _number(message.get("value")),
    }
    raw = json.dumps(message, default=str, separators=(",", ":"))
    with _connect() as conn:
        conn.execute(
            """INSERT INTO mcx_quotes(instrument_id,ts,ltp,ltq,bid,bid_qty,ask,ask_qty,
               open,high,low,close,total_traded_qty,open_interest,atp,value,source,raw_json)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(instrument_id) DO UPDATE SET
                 ts=excluded.ts,ltp=excluded.ltp,ltq=excluded.ltq,bid=excluded.bid,
                 bid_qty=excluded.bid_qty,ask=excluded.ask,ask_qty=excluded.ask_qty,
                 open=COALESCE(excluded.open,mcx_quotes.open),
                 high=COALESCE(excluded.high,mcx_quotes.high),
                 low=COALESCE(excluded.low,mcx_quotes.low),
                 close=COALESCE(excluded.close,mcx_quotes.close),
                 total_traded_qty=COALESCE(excluded.total_traded_qty,mcx_quotes.total_traded_qty),
                 open_interest=COALESCE(excluded.open_interest,mcx_quotes.open_interest),
                 atp=COALESCE(excluded.atp,mcx_quotes.atp),value=COALESCE(excluded.value,mcx_quotes.value),
                 source=excluded.source,raw_json=excluded.raw_json""",
            (instrument_id, ts, fields["ltp"], fields["ltq"], fields["bid"], fields["bid_qty"],
             fields["ask"], fields["ask_qty"], fields["open"], fields["high"], fields["low"],
             fields["close"], fields["total_traded_qty"], fields["open_interest"], fields["atp"],
             fields["value"], source, raw),
        )
        conn.execute(
            """INSERT OR IGNORE INTO mcx_ticks(instrument_id,ts,ltp,total_traded_qty,open_interest,source)
               VALUES(?,?,?,?,?,?)""",
            (instrument_id, ts, ltp, fields["total_traded_qty"], fields["open_interest"], source),
        )
        if update_feed_state:
            conn.execute(
                """INSERT INTO mcx_feed_state(id,connected,last_heartbeat,last_message,last_error,feed_type,updated_at)
                   VALUES(1,1,?,?,NULL,?,?)
                   ON CONFLICT(id) DO UPDATE SET connected=1,last_heartbeat=excluded.last_heartbeat,
                     last_message=excluded.last_message,last_error=NULL,feed_type=excluded.feed_type,
                     updated_at=excluded.updated_at""",
                (ts, "quote", str(message.get("feed_type") or "L1"), _timestamp()),
            )


def ingest_candle(message: dict[str, Any]) -> None:
    """Persist an official MCX EOD/historical OHLCV candle after decoding."""
    instrument_id = str(message.get("instrument_id") or message.get("security_id") or "").strip()
    interval = str(message.get("interval") or "1d").strip().lower()
    if interval not in {"1m", "5m", "15m", "30m", "1h", "1d"}:
        raise ValueError("Unsupported MCX candle interval.")
    ts = _timestamp(message.get("timestamp") or message.get("ts"))
    o, h, l, c = (_number(message.get(k)) for k in ("open", "high", "low", "close"))
    if not instrument_id or None in (o, h, l, c) or min(o, h, l, c) <= 0:
        raise ValueError("MCX candle needs instrument_id and valid OHLC values.")
    if h < max(o, c) or l > min(o, c) or h < l:
        raise ValueError("MCX candle geometry is invalid.")
    with _connect() as conn:
        conn.execute(
            """INSERT INTO mcx_candles(instrument_id,interval,ts,open,high,low,close,volume,open_interest,source)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(instrument_id,interval,ts) DO UPDATE SET
                 open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,
                 volume=excluded.volume,open_interest=excluded.open_interest,source=excluded.source""",
            (instrument_id, interval, ts, o, h, l, c, _number(message.get("volume")) or 0,
             _number(message.get("open_interest")), str(message.get("source") or "MCX Direct Feed")[:100]),
        )


def ingest_candles(messages: Iterable[dict[str, Any]]) -> int:
    """Ingest a batch of already-decoded licensed MCX OHLCV candles."""
    count = 0
    for message in messages:
        ingest_candle(message)
        count += 1
    return count


def set_feed_state(connected: bool, *, feed_type: str = "L1", error: str | None = None,
                   heartbeat: Any = None, message: str | None = None) -> None:
    ts = _timestamp(heartbeat)
    with _connect() as conn:
        conn.execute(
            """INSERT INTO mcx_feed_state(id,connected,last_heartbeat,last_message,last_error,feed_type,updated_at)
               VALUES(1,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET connected=excluded.connected,
               last_heartbeat=excluded.last_heartbeat,last_message=excluded.last_message,
               last_error=excluded.last_error,feed_type=excluded.feed_type,updated_at=excluded.updated_at""",
            (int(bool(connected)), ts if connected else None, message, error, feed_type, _timestamp()),
        )


def _normalise_column(name: Any) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


_COLUMN_ALIASES = {
    "instrument_id": {"instrumentid", "instrumentidentifier", "securityid", "securityidentifier", "token", "scripcode"},
    "symbol": {"symbol", "productsymbol", "contractsymbol", "tradingsymbol", "instrumentname", "contractname"},
    "commodity": {"commodity", "underlying", "underlyingasset", "commodityname"},
    "product": {"product", "producttype", "instrumenttype", "contracttype"},
    "expiry": {"expiry", "expirydate", "contractexpiry", "maturitydate", "lasttradingdate"},
    "strike": {"strike", "strikeprice"},
    "option_type": {"optiontype", "callput", "cpflag"},
    "lot_size": {"lotsize", "marketlotsize", "contractsize", "minimumlotsize"},
    "tick_size": {"ticksize", "pricetick", "minimumpricevariation"},
    "quotation_unit": {"quotationunit", "unit", "priceunit"},
    "contract_month": {"contractmonth", "contractperiod", "month"},
}


def normalise_contract_master(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    lookup = {_normalise_column(c): c for c in frame.columns}
    mapped: dict[str, pd.Series] = {}
    for target, aliases in _COLUMN_ALIASES.items():
        match = next((lookup[a] for a in aliases if a in lookup), None)
        if match is not None:
            mapped[target] = frame[match]
    if "instrument_id" not in mapped or "symbol" not in mapped:
        raise ValueError(
            "Contract master needs an instrument identifier/security ID and a contract symbol/name. "
            "Provide the official MCX contract master or its agreed field mapping."
        )
    out = pd.DataFrame(mapped)

    def _clean_identifier(value: Any) -> str:
        if value is None or pd.isna(value):
            return ""
        if isinstance(value, (int,)):
            return str(value)
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
        return text

    out["instrument_id"] = out["instrument_id"].map(_clean_identifier)
    out["symbol"] = out["symbol"].map(lambda value: _text(value))
    out = out[(out.instrument_id != "") & (out.symbol != "")]
    if "commodity" not in out:
        out["commodity"] = out["symbol"].str.replace(r"[-_ ]?\d{2,4}.*$", "", regex=True).str.strip()
    if "product" not in out:
        out["product"] = "FUT"
    if "expiry" in out:
        def _parse_expiry(value: Any) -> str | None:
            if value is None or pd.isna(value):
                return None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Spreadsheet date serials are not guessed; require an explicit date string.
                return None
            text = str(value).strip()
            if not text:
                return None
            day_first = bool(__import__("re").match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", text))
            stamp = pd.to_datetime(text, errors="coerce", dayfirst=day_first)
            return stamp.strftime("%Y-%m-%d") if pd.notna(stamp) else None
        out["expiry"] = out["expiry"].map(_parse_expiry)
    else:
        out["expiry"] = None
    for column in ("strike", "lot_size", "tick_size"):
        if column not in out:
            out[column] = None
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in ("option_type", "quotation_unit", "contract_month"):
        if column not in out:
            out[column] = None
    return out.drop_duplicates("instrument_id", keep="last").reset_index(drop=True)



def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    result = str(value).strip()
    return result if result and result.lower() not in {"nan", "none", "nat"} else default

def upsert_contract_records(records: list[dict[str, Any]]) -> int:
    """Upsert already-normalized contract records received from the private gateway."""
    normal = normalise_contract_master(pd.DataFrame(records))
    now = _timestamp()
    with _connect() as conn:
        rows = []
        for _, row in normal.iterrows():
            rows.append((
                str(row.instrument_id), str(row.symbol), _text(row.get("commodity")),
                _text(row.get("product")), row.get("expiry"), row.get("option_type"),
                _number(row.get("strike")), _number(row.get("lot_size")), _number(row.get("tick_size")),
                row.get("quotation_unit"), _text(row.get("contract_month")) or None,
                json.dumps(row.to_dict(), default=str), now,
            ))
        conn.executemany(
            """INSERT INTO mcx_contracts(instrument_id,symbol,commodity,product,expiry,option_type,strike,
                 lot_size,tick_size,quotation_unit,contract_month,raw_json,updated_at)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                 ON CONFLICT(instrument_id) DO UPDATE SET symbol=excluded.symbol,commodity=excluded.commodity,
                 product=excluded.product,expiry=excluded.expiry,option_type=excluded.option_type,
                 strike=excluded.strike,lot_size=excluded.lot_size,tick_size=excluded.tick_size,
                 quotation_unit=excluded.quotation_unit,contract_month=excluded.contract_month,
                 raw_json=excluded.raw_json,updated_at=excluded.updated_at""",
            rows,
        )
    return len(normal)




def extract_mfapis_items(payload: Any) -> list[dict[str, Any]]:
    """Read an MFAPIS list response without assuming one envelope variant."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("items", "list", "rows", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    data = payload.get("data")
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("items", "list", "rows", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def mfapis_latest_contract_rows(
    history_rows: list[dict[str, Any]] | None,
    latest_rows: list[dict[str, Any]] | None = None,
    tick_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return contract rows for the latest available EOD trading day per commodity.

    MFAPIS documents that ``eod/latest`` has one row per commodity, whereas
    ``eod/history`` contains one row per contract month per trading day.  To
    discover the full current contract strip, retain every contract month on
    each commodity's latest returned tradeDate, then union current tick/latest
    records. Older historical contract months remain stored for chart history
    but are not presented as current contracts merely because they exist in DB.
    """
    history_rows = [row for row in (history_rows or []) if isinstance(row, dict)]
    latest_rows = [row for row in (latest_rows or []) if isinstance(row, dict)]
    tick_rows = [row for row in (tick_rows or []) if isinstance(row, dict)]

    latest_dates: dict[str, pd.Timestamp] = {}
    for row in history_rows:
        commodity = _text(row.get("commodity") or row.get("underlying")).upper()
        trade_date = pd.to_datetime(row.get("tradeDate") or row.get("trade_date"), errors="coerce")
        if not commodity or pd.isna(trade_date):
            continue
        trade_date = pd.Timestamp(trade_date).normalize()
        if commodity not in latest_dates or trade_date > latest_dates[commodity]:
            latest_dates[commodity] = trade_date

    selected: dict[str, dict[str, Any]] = {}
    for row in history_rows:
        commodity = _text(row.get("commodity") or row.get("underlying")).upper()
        trade_date = pd.to_datetime(row.get("tradeDate") or row.get("trade_date"), errors="coerce")
        if not commodity or pd.isna(trade_date) or commodity not in latest_dates:
            continue
        if pd.Timestamp(trade_date).normalize() != latest_dates[commodity]:
            continue
        try:
            selected[mfapis_instrument_id(row)] = dict(row)
        except (TypeError, ValueError):
            continue

    # Include rows from the dedicated latest endpoints even if their tradeDate
    # is omitted, since MFAPIS defines them as the current snapshot endpoints.
    for row in latest_rows + tick_rows:
        try:
            key = mfapis_instrument_id(row)
        except (TypeError, ValueError):
            continue
        merged = selected.get(key, {}).copy()
        merged.update({name: value for name, value in row.items() if value is not None and value != ""})
        selected[key] = merged

    return list(selected.values())


def mfapis_instrument_id(row: dict[str, Any]) -> str:
    """Build a stable local contract key from documented MFAPIS contract fields.

    This is a STOCKVISION key, not an MCX exchange security ID. The public
    MFAPIS MCX endpoints identify futures by commodity + contractMonth and may
    additionally provide yahooSymbol.
    """
    commodity = _text(row.get("commodity") or row.get("underlying")).upper()
    month = _text(row.get("contractMonth") or row.get("contract_month")).upper()
    external = _text(row.get("yahooSymbol") or row.get("symbol")).upper()
    token_source = f"{commodity}-{month}" if commodity and month else f"{commodity}-{external}"
    token = "".join(ch for ch in token_source if ch.isalnum() or ch in "-_.")
    if not commodity or not token:
        raise ValueError("MFAPIS MCX row must include commodity and contractMonth (or a contract symbol).")
    return f"MFAPIS-{token}"[:120]


def mfapis_contract_record(row: dict[str, Any]) -> dict[str, Any]:
    """Map one MFAPIS MCX EOD/tick row into STOCKVISION's contract store."""
    commodity = _text(row.get("commodity") or row.get("underlying")).upper()
    contract_month = _text(row.get("contractMonth") or row.get("contract_month"))
    external_symbol = _text(row.get("yahooSymbol") or row.get("symbol"))
    if not contract_month and not external_symbol:
        raise ValueError("MFAPIS MCX row has no contract month or contract symbol.")
    instrument_id = mfapis_instrument_id(row)
    month_label = contract_month or external_symbol
    expiry = row.get("expiryDate") or row.get("expiry") or row.get("lastTradingDate")
    if expiry:
        parsed = pd.to_datetime(expiry, errors="coerce")
        expiry = parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else None
    else:
        expiry = None
    return {
        "instrument_id": instrument_id,
        "symbol": f"{commodity} {month_label}".strip(),
        "commodity": commodity,
        "product": "FUTURES",
        "expiry": expiry,
        "contract_month": contract_month or None,
        "quotation_unit": _text(row.get("currency"), "INR"),
    }


def sync_mfapis_snapshot(
    eod_items: list[dict[str, Any]] | None = None,
    tick_items: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Persist MFAPIS MCX EOD latest + intraday tick snapshots automatically.

    MFAPIS records are tagged separately and never mark the private licensed
    MCX direct-feed gateway heartbeat as connected.
    """
    eod_items = [row for row in (eod_items or []) if isinstance(row, dict)]
    tick_items = [row for row in (tick_items or []) if isinstance(row, dict)]
    contract_rows: dict[str, dict[str, Any]] = {}
    for row in eod_items + tick_items:
        try:
            instrument_id = mfapis_instrument_id(row)
            record = mfapis_contract_record(row)
        except ValueError:
            continue
        # Merge sparse tick metadata over the EOD contract row without replacing
        # useful expiry/product fields with empty values from the tick response.
        merged = contract_rows.get(instrument_id, {}).copy()
        for key, value in row.items():
            if value is not None and value != "":
                merged[key] = value
        contract_rows[instrument_id] = mfapis_contract_record(merged)
    contracts_upserted = upsert_contract_records(list(contract_rows.values())) if contract_rows else 0

    # EOD prices are explicitly tagged as end-of-day, never as intraday quotes.
    eod_quotes = 0
    for row in eod_items:
        try:
            instrument_id = mfapis_instrument_id(row)
        except ValueError:
            continue
        close = row.get("closePrice") or row.get("settlePrice")
        close_value = _number(close)
        if close_value is None or close_value <= 0:
            continue
        try:
            ingest_quote({
                "instrument_id": instrument_id,
                "timestamp": row.get("tradeDate"),
                "ltp": close_value,
                "open": row.get("openPrice"),
                "high": row.get("highPrice"),
                "low": row.get("lowPrice"),
                "close": close_value,
                "volume": row.get("volume"),
                "open_interest": row.get("openInterest"),
                "source": "MFAPIS MCX EOD",
            }, update_feed_state=False)
            eod_quotes += 1
        except (TypeError, ValueError):
            continue

    ticks_upserted = 0
    for row in tick_items:
        try:
            instrument_id = mfapis_instrument_id(row)
        except ValueError:
            continue
        ltp = _number(row.get("ltp"))
        if ltp is None or ltp <= 0:
            continue
        try:
            ingest_quote({
                "instrument_id": instrument_id,
                "timestamp": row.get("tickTime") or row.get("timestamp"),
                "ltp": ltp,
                "volume": row.get("volume"),
                "source": "MFAPIS MCX intraday ticks",
                "feed_type": "MFAPIS_TICK",
            }, update_feed_state=False)
            ticks_upserted += 1
        except (TypeError, ValueError):
            continue
    return {"contracts": contracts_upserted, "eod_quotes": eod_quotes, "ticks": ticks_upserted}


def sync_mfapis_eod_history(rows: list[dict[str, Any]] | None) -> int:
    """Persist MFAPIS MCX daily OHLCV for each commodity-contract month."""
    rows = [row for row in (rows or []) if isinstance(row, dict)]
    contract_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        try:
            record = mfapis_contract_record(row)
        except ValueError:
            continue
        contract_map[record["instrument_id"]] = record
    if contract_map:
        upsert_contract_records(list(contract_map.values()))

    count = 0
    latest_quote_by_contract: dict[str, dict[str, Any]] = {}
    latest_date_by_contract: dict[str, pd.Timestamp] = {}
    for row in rows:
        try:
            instrument_id = mfapis_instrument_id(row)
            trade_date = pd.to_datetime(row.get("tradeDate") or row.get("trade_date"), errors="coerce")
            ingest_candle({
                "instrument_id": instrument_id,
                "timestamp": row.get("tradeDate") or row.get("trade_date"),
                "interval": "1d",
                "open": row.get("openPrice"),
                "high": row.get("highPrice"),
                "low": row.get("lowPrice"),
                "close": row.get("closePrice") or row.get("settlePrice"),
                "volume": row.get("volume"),
                "open_interest": row.get("openInterest"),
                "source": "MFAPIS MCX EOD history",
            })
            count += 1
            if not pd.isna(trade_date):
                trade_date = pd.Timestamp(trade_date)
                if instrument_id not in latest_date_by_contract or trade_date > latest_date_by_contract[instrument_id]:
                    latest_date_by_contract[instrument_id] = trade_date
                    latest_quote_by_contract[instrument_id] = row
        except (TypeError, ValueError):
            continue

    # Make the most recent EOD close available for each discovered contract,
    # even where the dedicated eod/latest snapshot only lists one row per
    # commodity. The page syncs ticks/latest afterwards so a newer tick wins.
    for instrument_id, row in latest_quote_by_contract.items():
        close_value = _number(row.get("closePrice") or row.get("settlePrice"))
        if close_value is None or close_value <= 0:
            continue
        try:
            ingest_quote({
                "instrument_id": instrument_id,
                "timestamp": row.get("tradeDate") or row.get("trade_date"),
                "ltp": close_value,
                "open": row.get("openPrice"),
                "high": row.get("highPrice"),
                "low": row.get("lowPrice"),
                "close": close_value,
                "volume": row.get("volume"),
                "open_interest": row.get("openInterest"),
                "source": "MFAPIS MCX EOD history",
            }, update_feed_state=False)
        except (TypeError, ValueError):
            continue
    return count


def sync_mfapis_tick_history(rows: list[dict[str, Any]] | None) -> int:
    """Persist MFAPIS intraday ticks; only actual returned records are stored."""
    count = 0
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            instrument_id = mfapis_instrument_id(row)
            ltp = _number(row.get("ltp"))
            if ltp is None or ltp <= 0:
                continue
            ingest_quote({
                "instrument_id": instrument_id,
                "timestamp": row.get("tickTime") or row.get("timestamp"),
                "ltp": ltp,
                "volume": row.get("volume"),
                "source": "MFAPIS MCX tick history",
            }, update_feed_state=False)
            count += 1
        except (TypeError, ValueError):
            continue
    return count


def _remote_post(path: str, payload: dict[str, Any]) -> Any:
    if not GATEWAY_URL:
        return None
    body = json.dumps(payload, default=str).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if GATEWAY_TOKEN:
        headers["Authorization"] = f"Bearer {GATEWAY_TOKEN}"
    request = urllib.request.Request(f"{GATEWAY_URL}/{path.lstrip('/')}", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            return json.loads(response.read(1_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def import_contract_master(file_or_path: Any) -> int:
    """Load an MCX-provided CSV, XLS/XLSX or JSON contract master."""
    if isinstance(file_or_path, pd.DataFrame):
        frame = file_or_path.copy()
    elif hasattr(file_or_path, "read"):
        name = str(getattr(file_or_path, "name", "")).lower()
        if name.endswith((".xlsx", ".xls")):
            frame = pd.read_excel(file_or_path)
        elif name.endswith(".json"):
            payload = json.load(file_or_path)
            frame = pd.DataFrame(payload if isinstance(payload, list) else payload.get("items", []))
        else:
            frame = pd.read_csv(file_or_path)
    else:
        path = Path(file_or_path)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            frame = pd.read_excel(path)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            frame = pd.DataFrame(payload if isinstance(payload, list) else payload.get("items", []))
        else:
            frame = pd.read_csv(path)
    normal = normalise_contract_master(frame)
    records = normal.where(pd.notna(normal), None).to_dict(orient="records")
    if GATEWAY_URL:
        response = _remote_post("v1/contracts/import", {"items": records})
        if not isinstance(response, dict) or not response.get("ok"):
            raise RuntimeError("Contract master could not be sent to the configured MCX gateway.")
        return int(response.get("imported") or 0)
    return upsert_contract_records(records)


def _remote_get(path: str, params: dict[str, Any] | None = None) -> Any:
    if not GATEWAY_URL:
        return None
    query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
    url = f"{GATEWAY_URL}/{path.lstrip('/')}" + (f"?{query}" if query else "")
    headers = {"Accept": "application/json"}
    if GATEWAY_TOKEN:
        headers["Authorization"] = f"Bearer {GATEWAY_TOKEN}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            return json.loads(response.read(4_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def feed_status() -> dict[str, Any]:
    remote = _remote_get("v1/health")
    if isinstance(remote, dict):
        return remote
    if GATEWAY_URL:
        return {"configured": True, "connected": False, "status": "gateway_unreachable",
                "message": "MCX gateway URL is configured but the gateway did not respond."}
    with _connect() as conn:
        row = conn.execute("SELECT * FROM mcx_feed_state WHERE id=1").fetchone()
        contract_count = conn.execute("SELECT COUNT(*) FROM mcx_contracts").fetchone()[0]
        quote_count = conn.execute("SELECT COUNT(*) FROM mcx_quotes").fetchone()[0]
    if row is None:
        return {"configured": False, "connected": False, "status": "not_configured",
                "message": "Official MCX feed access and a decoder/gateway are not configured.",
                "contracts": contract_count, "quotes": quote_count}
    result = dict(row)
    heartbeat = pd.to_datetime(result.get("last_heartbeat"), utc=True, errors="coerce")
    heartbeat_fresh = bool(pd.notna(heartbeat) and (pd.Timestamp.now(tz="UTC") - heartbeat).total_seconds() <= 120)
    is_connected = bool(result.get("connected")) and heartbeat_fresh
    result.update({"configured": True, "connected": is_connected,
                   "status": "connected" if is_connected else "disconnected",
                   "contracts": contract_count, "quotes": quote_count})
    if bool(result.get("connected")) and not heartbeat_fresh:
        result["message"] = "The last MCX heartbeat is stale; the feed is treated as disconnected."
    return result


def search_contracts(query: str = "", limit: int = 100, active_only: bool = True) -> list[dict[str, Any]]:
    remote = _remote_get("v1/contracts", {"q": query, "limit": limit, "active": str(bool(active_only)).lower()})
    if isinstance(remote, dict) and isinstance(remote.get("items"), list):
        return [x for x in remote["items"] if isinstance(x, dict)]
    sql = "SELECT * FROM mcx_contracts"
    params: list[Any] = []
    where: list[str] = []
    if query.strip():
        like = f"%{query.strip()}%"
        where.append("(symbol LIKE ? OR commodity LIKE ? OR product LIKE ? OR instrument_id LIKE ?)")
        params.extend([like, like, like, like])
    if active_only:
        where.append("(expiry IS NULL OR expiry >= date('now'))")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY commodity,symbol,expiry LIMIT ?"
    params.append(max(1, min(int(limit), 1000)))
    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def latest_quote(instrument_id: Any) -> dict[str, Any] | None:
    key = instrument_id_from_symbol(instrument_id)
    remote = _remote_get(f"v1/quotes/{urllib.parse.quote(key, safe='')}")
    if isinstance(remote, dict) and isinstance(remote.get("quote"), dict):
        return remote["quote"]
    if isinstance(remote, dict) and remote.get("instrument_id"):
        return remote
    with _connect() as conn:
        row = conn.execute("SELECT * FROM mcx_quotes WHERE instrument_id=?", (key,)).fetchone()
    return dict(row) if row else None


def _period_start(period: str) -> datetime:
    now = datetime.now(timezone.utc)
    text = str(period or "1y").lower().strip()
    if text.endswith("d"):
        days = int(text[:-1] or 1)
    elif text.endswith("mo"):
        days = int(text[:-2] or 1) * 31
    elif text.endswith("y"):
        days = int(text[:-1] or 1) * 365
    elif text == "max":
        days = 3650
    else:
        days = 365
    return now - timedelta(days=max(1, min(days, 3650)))


def history(instrument_id: Any, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    key = instrument_id_from_symbol(instrument_id)
    interval = str(interval or "1d").lower()
    remote = _remote_get(f"v1/history/{urllib.parse.quote(key, safe='')}", {"period": period, "interval": interval})
    if isinstance(remote, dict) and isinstance(remote.get("items"), list):
        records = remote["items"]
        if records:
            frame = pd.DataFrame(records)
            if "timestamp" in frame.columns:
                frame = frame.rename(columns={"timestamp": "Date"}).set_index("Date")
            elif "ts" in frame.columns:
                frame = frame.rename(columns={"ts": "Date"}).set_index("Date")
            frame.index = pd.to_datetime(frame.index, errors="coerce")
            frame = frame.rename(columns={c: str(c).title() for c in frame.columns})
            required = ["Open", "High", "Low", "Close", "Volume"]
            if set(required).issubset(frame.columns):
                return frame[required].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    start = _period_start(period).isoformat()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT ts AS Date,open AS Open,high AS High,low AS Low,close AS Close,
               volume AS Volume,open_interest AS OpenInterest,source AS Source FROM mcx_candles
               WHERE instrument_id=? AND interval=? AND ts>=? ORDER BY ts""",
            (key, interval, start),
        ).fetchall()
    if rows:
        frame = pd.DataFrame([dict(x) for x in rows]).set_index("Date")
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        for col in ("Open", "High", "Low", "Close", "Volume", "OpenInterest"):
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        source_values = sorted({str(value) for value in frame["Source"].dropna().tolist() if str(value).strip()}) if "Source" in frame else []
        frame.attrs["data_source"] = ", ".join(source_values) if source_values else "MCX historical data"
        frame = frame.drop(columns=["Source"], errors="ignore")
        return frame.dropna(subset=["Open", "High", "Low", "Close"])
    # L1 tick data can produce intraday research candles, but only from ticks
    # actually ingested from the licensed feed. No synthetic bars are created.
    if interval in {"1m", "5m", "15m", "30m", "1h", "1d", "1wk"}:
        with _connect() as conn:
            ticks = conn.execute(
                "SELECT ts,ltp,total_traded_qty,open_interest FROM mcx_ticks WHERE instrument_id=? AND ts>=? ORDER BY ts",
                (key, start),
            ).fetchall()
        if ticks:
            data = pd.DataFrame([dict(x) for x in ticks]).set_index("ts")
            data.index = pd.to_datetime(data.index, errors="coerce", utc=True)
            # MCX session dates follow India local time, not UTC midnight.
            data.index = data.index.tz_convert("Asia/Kolkata")
            data["ltp"] = pd.to_numeric(data["ltp"], errors="coerce")
            data["total_traded_qty"] = pd.to_numeric(data["total_traded_qty"], errors="coerce")
            delta = data["total_traded_qty"].diff().clip(lower=0).fillna(0)
            data["volume_delta"] = delta
            rule = {
                "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
                "1h": "1h", "1d": "1D", "1wk": "W-FRI",
            }[interval]
            grouped = data.resample(rule).agg(
                Open=("ltp", "first"), High=("ltp", "max"), Low=("ltp", "min"),
                Close=("ltp", "last"), Volume=("volume_delta", "sum"),
            ).dropna(subset=["Open", "High", "Low", "Close"])
            grouped.attrs["data_source"] = "Kotak Neo quote snapshots captured by STOCKVISION / aggregated L1 ticks"
            return grouped
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])



def snapshot_history(instrument_id: Any, period: str = "1d") -> pd.DataFrame:
    """Return genuine captured L1 quote observations as a timestamped price series."""
    key = instrument_id_from_symbol(instrument_id)
    start = _period_start(period).isoformat()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT ts AS Timestamp,ltp AS Close,total_traded_qty AS Volume,
               open_interest AS OpenInterest,source AS Source
               FROM mcx_ticks WHERE instrument_id=? AND ts>=?
                 AND source='Kotak Neo sampled L1 quote' ORDER BY ts""",
            (key, start),
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["Close", "Volume", "OpenInterest"])
    frame = pd.DataFrame([dict(row) for row in rows]).set_index("Timestamp")
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_convert("Asia/Kolkata")
    frame = frame.loc[~frame.index.isna()]
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    for column in ("Close", "Volume", "OpenInterest"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    sources = sorted({str(value) for value in frame["Source"].dropna() if str(value).strip()})
    frame.attrs["data_source"] = ", ".join(sources) if sources else "Kotak Neo captured quote observations"
    return frame.drop(columns=["Source"], errors="ignore").dropna(subset=["Close"])


def data_counts() -> dict[str, int]:
    """Return persisted MCX contract, quote and candle counts (all providers)."""
    with _connect() as conn:
        return {
            "contracts": int(conn.execute("SELECT COUNT(*) FROM mcx_contracts").fetchone()[0]),
            "quotes": int(conn.execute("SELECT COUNT(*) FROM mcx_quotes").fetchone()[0]),
            "candles": int(conn.execute("SELECT COUNT(*) FROM mcx_candles").fetchone()[0]),
        }


def provider_summary() -> dict[str, Any]:
    status = feed_status()
    return {
        "provider": "MCX Direct Exchange Data Feed",
        "module_version": MODULE_VERSION,
        "gateway_url_configured": bool(GATEWAY_URL),
        "status": status,
        "activation_requirements": [
            "MCX data-feed order and executed agreement",
            "MCX connection details and allow-listed source IP",
            "MCX API/MDI specification and instrument master",
            "Approved decoder/gateway deployment",
        ],
    }
