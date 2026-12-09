"""Read-only Kotak Neo market-data adapter for STOCKVISION equities.

Kotak Neo is the primary provider for NSE/BSE cash instruments. Yahoo Finance is
not used here; the app may call it as an explicit secondary fallback if Kotak
returns no usable data. This module never places, modifies or cancels orders and
never performs TOTP/MPIN login.

The official Kotak Neo SDK documents scrip_master(), quotes() and
historical_data() as Consumer-Key-only market-data calls. Historical data is
supported for nse_cm, nse_fo, bse_cm and bse_fo.
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.request
from datetime import date, datetime, timedelta
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

MODULE_VERSION = "1.0.0"
QUOTE_BATCH_SIZE = 50
CASH_SEGMENTS = ("nse_cm", "bse_cm")
HISTORICAL_SEGMENTS = {"nse_cm", "nse_fo", "bse_cm", "bse_fo"}


class KotakNeoEquityError(RuntimeError):
    """Safe, user-presentable Kotak Neo read-only market-data error."""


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


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(str(value).replace(",", "").strip())
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def make_client(consumer_key: str, client_factory: Callable[..., Any] | None = None) -> Any:
    key = str(consumer_key or "").strip()
    if not key:
        raise KotakNeoEquityError("Kotak Neo Consumer Key is not configured.")
    factory = client_factory
    if factory is None:
        try:
            from neo_api_client import NeoAPI  # type: ignore
        except ImportError as exc:
            raise KotakNeoEquityError(
                "Kotak Neo SDK is not installed. Add kotakneoapi==3.0.13 to requirements.txt."
            ) from exc
        factory = NeoAPI
    try:
        return factory(consumer_key=key, environment="prod")
    except TypeError:
        return factory(key)


def _extract_master_url(response: Any, segment: str) -> str:
    candidates: list[str] = []
    if isinstance(response, str):
        candidates.append(response)
    elif isinstance(response, dict):
        data = response.get("data", response)
        if isinstance(data, dict):
            paths = data.get("filesPaths") or data.get("files_paths") or data.get("url")
            if isinstance(paths, str):
                candidates.append(paths)
            elif isinstance(paths, list):
                candidates.extend(str(item) for item in paths if item)
    elif isinstance(response, (list, tuple)):
        candidates.extend(str(item) for item in response if item)
    wanted = [url for url in candidates if segment.lower() in url.lower() and url.lower().split("?")[0].endswith(".csv")]
    if wanted:
        return wanted[0]
    raise KotakNeoEquityError(f"Kotak Neo did not return a {segment} instrument-master CSV URL.")


def download_master_csv(
    consumer_key: str,
    segment: str,
    *,
    client_factory: Callable[..., Any] | None = None,
    opener: Callable[..., Any] | None = None,
) -> pd.DataFrame:
    segment = str(segment or "").strip().lower()
    if segment not in CASH_SEGMENTS:
        raise ValueError(f"Unsupported cash segment: {segment}")
    client = make_client(consumer_key, client_factory=client_factory)
    try:
        response = client.scrip_master(exchange_segment=segment)
        url = _extract_master_url(response, segment)
        request = urllib.request.Request(
            url,
            headers={"Accept": "text/csv,*/*", "User-Agent": "STOCKVISION-KotakNeo/1.0"},
        )
        open_fn = opener or urllib.request.urlopen
        with open_fn(request, timeout=25) as result:
            raw = result.read(40_000_000)
        csv_text = raw.decode("utf-8-sig", errors="replace")
        if not csv_text.strip() or "<html" in csv_text[:500].lower():
            raise KotakNeoEquityError(f"Kotak Neo returned an invalid {segment} master download.")
        frame = pd.read_csv(io.StringIO(csv_text), dtype=str, low_memory=False)
        if frame.empty:
            raise KotakNeoEquityError(f"Kotak Neo {segment} instrument master is empty.")
        return normalise_equity_master(frame, segment)
    except KotakNeoEquityError:
        raise
    except Exception as exc:
        raise KotakNeoEquityError(
            f"Kotak Neo {segment} instrument-master request failed: {exc.__class__.__name__}: {exc}"
        ) from exc


def _column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    return {re.sub(r"[^a-z0-9]", "", str(col).lower()): str(col) for col in frame.columns}


def _col(row: pd.Series, lookup: dict[str, str], *names: str) -> Any:
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in lookup:
            return row.get(lookup[key])
    return None


def _base_trading_symbol(value: str) -> str:
    value = _text(value).upper().strip()
    # Cash equity masters commonly suffix the traded instrument with -EQ/-BE/etc.
    value = re.sub(r"-(EQ|BE|BZ|BL|SM|ST|XT|MT)$", "", value)
    return value


def normalise_equity_master(frame: pd.DataFrame, segment: str) -> pd.DataFrame:
    """Normalize Kotak NSE/BSE cash scrip master into STOCKVISION instruments."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    segment = str(segment or "nse_cm").lower()
    exchange = "BSE" if segment.startswith("bse") else "NSE"
    suffix = ".BO" if exchange == "BSE" else ".NS"
    lookup = _column_lookup(frame)
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        token = _text(_col(row, lookup, "pSymbol", "instrument_token", "token", "security_id", "scrip_code"))
        row_segment = _text(_col(row, lookup, "pExchSeg", "exchange_segment"), segment).lower()
        trading = _text(_col(row, lookup, "pTrdSymbol", "trading_symbol", "tradingsymbol", "symbol")).upper()
        symbol_name = _text(_col(row, lookup, "pSymbolName", "symbol_name", "underlying")).upper()
        description = _text(_col(row, lookup, "pDesc", "pInstrumentInfo", "description", "company_name", "scrip_name"))
        instrument_type = _text(_col(row, lookup, "pInstType", "instrument_type", "instrumentType")).upper()
        isin = _text(_col(row, lookup, "pISIN", "isin", "ISIN"))
        if not token or not trading:
            continue
        if row_segment and row_segment not in {segment, segment.replace("_", " ")}:
            continue
        base = _base_trading_symbol(trading)
        if not base:
            continue
        canonical = f"{base}{suffix}"
        name_candidates = [description, symbol_name, trading]
        company_name = next((v for v in name_candidates if v and not re.fullmatch(r"[A-Z0-9_-]+", v)), "")
        company_name = company_name or (description if description else symbol_name or base)
        is_index = any(term in f"{instrument_type} {trading} {symbol_name}" for term in ("INDEX", "INDICES"))
        is_etf = any(term in f"{instrument_type} {trading} {description}" for term in ("ETF", "BEES"))
        records.append({
            "exchange": exchange,
            "exchange_segment": segment,
            "instrument_token": token,
            "trading_symbol": trading,
            "base_symbol": base,
            "canonical_symbol": canonical,
            "symbol_name": symbol_name,
            "company_name": company_name,
            "description": description,
            "instrument_type": instrument_type,
            "isin": isin,
            "is_etf": bool(is_etf),
            "is_index": bool(is_index),
        })
    if not records:
        raise KotakNeoEquityError(
            f"Kotak Neo {segment} master downloaded, but no rows with pSymbol/pTrdSymbol were recognized."
        )
    result = pd.DataFrame(records)
    result = result.drop_duplicates(["exchange_segment", "instrument_token"], keep="last")
    result = result.drop_duplicates("canonical_symbol", keep="first")
    return result.reset_index(drop=True)


def combine_cash_masters(nse: pd.DataFrame, bse: pd.DataFrame) -> pd.DataFrame:
    frames = [frame for frame in (nse, bse) if isinstance(frame, pd.DataFrame) and not frame.empty]
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["exchange_segment", "instrument_token"], keep="last"
    ) if frames else pd.DataFrame()


def search_master(master: pd.DataFrame, query: str, limit: int = 30) -> pd.DataFrame:
    if master is None or master.empty:
        return pd.DataFrame()
    q = re.sub(r"[^A-Z0-9]", "", str(query or "").upper())
    if len(q) < 2:
        return pd.DataFrame()
    search_fields = ["canonical_symbol", "base_symbol", "trading_symbol", "instrument_token", "symbol_name", "company_name", "description"]
    searchable = master[search_fields].fillna("").astype(str).agg(" ".join, axis=1).str.upper()
    compact = searchable.str.replace(r"[^A-Z0-9]", "", regex=True)
    score = (
        compact.str.startswith(q).astype(int) * 100
        + compact.str.contains(q, regex=False).astype(int) * 20
        + master["trading_symbol"].astype(str).str.upper().str.startswith(q).astype(int) * 30
    )
    result = master.loc[score > 0].copy()
    result["_score"] = score.loc[score > 0]
    return result.sort_values(["_score", "company_name"], ascending=[False, True]).drop(columns="_score").head(max(1, int(limit))).reset_index(drop=True)


def find_instrument(master: pd.DataFrame, symbol: str) -> dict[str, Any] | None:
    if master is None or master.empty:
        return None
    raw = _text(symbol).upper()
    if not raw:
        return None
    candidates = {raw}
    if raw.endswith(".NS") or raw.endswith(".BO"):
        candidates.add(raw.rsplit(".", 1)[0])
    else:
        candidates.update({raw + ".NS", raw + ".BO"})
    for col in ("canonical_symbol", "base_symbol", "trading_symbol", "instrument_token"):
        series = master[col].fillna("").astype(str).str.upper()
        mask = series.isin(candidates)
        if mask.any():
            # Prefer NSE when the caller supplied an unsuffixed code.
            rows = master.loc[mask].copy()
            if not raw.endswith(".BO") and "exchange" in rows:
                rows["_priority"] = rows["exchange"].eq("NSE").astype(int)
                rows = rows.sort_values("_priority", ascending=False)
            return rows.iloc[0].drop(labels=["_priority"], errors="ignore").to_dict()
    return None


def _json_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("data", "result", "results", "quotes", "items", "response"):
            value = payload.get(key)
            rows = _json_rows(value)
            if rows:
                return rows
        if any(key in payload for key in ("exchange_token", "instrument_token", "ltp", "last_price", "display_symbol")):
            return [payload]
    return []


def normalise_quote(row: dict[str, Any], instrument: dict[str, Any]) -> dict[str, Any]:
    raw_ohlc = row.get("ohlc") if isinstance(row.get("ohlc"), dict) else {}
    token = _text(row.get("exchange_token") or row.get("instrument_token") or row.get("token") or instrument.get("instrument_token"))
    return {
        "canonical_symbol": instrument.get("canonical_symbol"),
        "trading_symbol": instrument.get("trading_symbol"),
        "exchange": instrument.get("exchange"),
        "exchange_segment": instrument.get("exchange_segment"),
        "instrument_token": token,
        "ltp": _number(row.get("ltp") or row.get("last_price") or row.get("lastPrice")),
        "change": _number(row.get("change") or row.get("net_change")),
        "change_pct": _number(row.get("per_change") or row.get("change_percent") or row.get("pChange")),
        "open": _number(raw_ohlc.get("open") or row.get("open")),
        "high": _number(raw_ohlc.get("high") or row.get("high")),
        "low": _number(raw_ohlc.get("low") or row.get("low")),
        "close": _number(raw_ohlc.get("close") or row.get("close") or row.get("prev_close")),
        "volume": _number(row.get("last_volume") or row.get("volume") or row.get("total_traded_volume")),
        "average_price": _number(row.get("avg_cost") or row.get("average_price") or row.get("atp")),
        "last_traded_quantity": _number(row.get("last_traded_quantity") or row.get("last_traded_quantity")),
        "timestamp": _text(row.get("lstup_time") or row.get("timestamp") or row.get("last_trade_time")),
        "depth": row.get("depth") if isinstance(row.get("depth"), dict) else {},
        "raw": row,
        "data_source": "Kotak Neo",
    }


def fetch_quotes(
    consumer_key: str,
    instruments: Iterable[dict[str, Any]],
    *,
    client_factory: Callable[..., Any] | None = None,
    batch_size: int = QUOTE_BATCH_SIZE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [dict(item) for item in instruments if isinstance(item, dict)]
    if not rows:
        return [], {"requested": 0, "raw_rows": 0, "matched": 0, "errors": []}
    client = make_client(consumer_key, client_factory=client_factory)
    by_key = {
        (str(row.get("exchange_segment", "")).lower(), str(row.get("instrument_token", ""))): row
        for row in rows
    }
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    raw_count = 0
    batch_size = min(QUOTE_BATCH_SIZE, max(1, int(batch_size)))
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        request_items = [
            {"instrument_token": str(item["instrument_token"]), "exchange_segment": str(item["exchange_segment"])}
            for item in batch
        ]
        try:
            response = client.quotes(instrument_tokens=request_items, quote_type="all")
            quote_rows = _json_rows(response)
            raw_count += len(quote_rows)
            for quote in quote_rows:
                token = _text(quote.get("exchange_token") or quote.get("instrument_token") or quote.get("token"))
                segment = _text(quote.get("exchange") or quote.get("exchange_segment")).lower()
                instrument = by_key.get((segment, token))
                if instrument is None:
                    instrument = next((item for item in batch if str(item.get("instrument_token")) == token), None)
                if instrument is not None:
                    results.append(normalise_quote(quote, instrument))
        except Exception as exc:
            errors.append(f"batch {start // batch_size + 1}: {exc.__class__.__name__}: {exc}")
    diagnostics = {
        "requested": len(rows),
        "raw_rows": raw_count,
        "matched": len(results),
        "unmatched": max(0, raw_count - len(results)),
        "errors": errors,
        "provider": "Kotak Neo",
    }
    return results, diagnostics


def quote_for_symbol(
    consumer_key: str,
    master: pd.DataFrame,
    symbol: str,
    *,
    client_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    instrument = find_instrument(master, symbol)
    if not instrument:
        raise KotakNeoEquityError(f"{symbol} is not present in the latest Kotak NSE/BSE cash instrument master.")
    rows, diagnostics = fetch_quotes(consumer_key, [instrument], client_factory=client_factory)
    if not rows:
        message = "; ".join(diagnostics.get("errors", [])) or "Kotak returned no usable quote row."
        raise KotakNeoEquityError(message)
    return rows[0]


def _period_days(period: str) -> int:
    value = str(period or "1y").strip().lower()
    if value == "max":
        return 1825
    match = re.fullmatch(r"(\d+)(d|mo|y|wk)", value)
    if not match:
        return 365
    amount, unit = int(match.group(1)), match.group(2)
    return amount * {"d": 1, "wk": 7, "mo": 30, "y": 365}[unit]


def _normalise_interval(interval: str) -> tuple[str, int]:
    value = str(interval or "1d").strip().lower()
    mapping = {
        "1m": ("1min", 30), "1min": ("1min", 30),
        "3m": ("3min", 30), "3min": ("3min", 30),
        "5m": ("5min", 30), "5min": ("5min", 30),
        "10m": ("10min", 60), "10min": ("10min", 60),
        "15m": ("15min", 60), "15min": ("15min", 60),
        "30m": ("30min", 90), "30min": ("30min", 90),
        "60m": ("60min", 90), "1h": ("60min", 90), "60min": ("60min", 90),
        "1d": ("D", 180), "d": ("D", 180), "1wk": ("W", 180), "1w": ("W", 180), "w": ("W", 180),
    }
    if value not in mapping:
        raise ValueError(f"Kotak historical interval '{interval}' is not supported.")
    return mapping[value]


def _extract_candles(payload: Any) -> list[Any]:
    if isinstance(payload, dict):
        data = payload.get("data", payload)
        if isinstance(data, dict):
            candles = data.get("candles") or data.get("Candles")
            if isinstance(candles, list):
                return candles
    return []


def _candles_to_frame(candles: list[Any]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in candles:
        if isinstance(row, dict):
            stamp = row.get("timestamp") or row.get("time") or row.get("date")
            values = [stamp, row.get("open"), row.get("high"), row.get("low"), row.get("close"), row.get("volume"), row.get("oi")]
        elif isinstance(row, (list, tuple)) and len(row) >= 6:
            values = list(row[:7])
        else:
            continue
        try:
            records.append({
                "Date": pd.to_datetime(values[0], errors="coerce"),
                "Open": float(values[1]), "High": float(values[2]),
                "Low": float(values[3]), "Close": float(values[4]),
                "Volume": float(values[5] or 0),
                "OpenInterest": _number(values[6]) if len(values) > 6 else None,
            })
        except (TypeError, ValueError):
            continue
    if not records:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = pd.DataFrame(records).dropna(subset=["Date"])
    frame = frame.set_index("Date").sort_index()
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    for column in ("Open", "High", "Low", "Close", "Volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
    frame = frame.loc[(frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    frame["Volume"] = frame["Volume"].fillna(0)
    frame.attrs["data_source"] = "Kotak Neo"
    return frame


def fetch_historical(
    consumer_key: str,
    instrument: dict[str, Any],
    period: str = "1y",
    interval: str = "1d",
    *,
    client_factory: Callable[..., Any] | None = None,
    today: date | None = None,
) -> pd.DataFrame:
    segment = str(instrument.get("exchange_segment") or "").lower()
    token = _text(instrument.get("instrument_token"))
    if segment not in HISTORICAL_SEGMENTS or not token:
        raise KotakNeoEquityError("The selected Kotak instrument has no supported exchange segment/token for historical data.")
    kotak_interval, max_days = _normalise_interval(interval)
    end_date = today or datetime.now().date()
    days = _period_days(period)
    # Kotak needs a bounded date window. Use the provider's per-interval maximum
    # and split longer ranges so no individual request exceeds its documented cap.
    start_date = end_date - timedelta(days=max(1, days))
    chunks: list[tuple[date, date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(end_date, cursor + timedelta(days=max_days - 1))
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    client = make_client(consumer_key, client_factory=client_factory)
    all_candles: list[Any] = []
    neosymbol = f"{segment}|{token}"
    for chunk_start, chunk_end in chunks:
        try:
            response = client.historical_data(
                neosymbol=neosymbol,
                interval=kotak_interval,
                from_date=chunk_start.strftime("%Y-%m-%d"),
                to_date=chunk_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            raise KotakNeoEquityError(
                f"Kotak historical-data request failed for {neosymbol}: {exc.__class__.__name__}: {exc}"
            ) from exc
        candles = _extract_candles(response)
        all_candles.extend(candles)
    frame = _candles_to_frame(all_candles)
    if not frame.empty:
        frame = frame.loc[frame.index.date >= start_date]
        frame.attrs.update({"data_source": "Kotak Neo", "neosymbol": neosymbol, "interval": kotak_interval})
    return frame


def status_summary(master: pd.DataFrame, consumer_key_present: bool) -> dict[str, Any]:
    return {
        "provider": "Kotak Neo",
        "consumer_key_configured": bool(consumer_key_present),
        "cash_instruments": int(len(master)) if isinstance(master, pd.DataFrame) else 0,
        "nse_instruments": int((master.get("exchange", pd.Series(dtype=str)) == "NSE").sum()) if isinstance(master, pd.DataFrame) and not master.empty else 0,
        "bse_instruments": int((master.get("exchange", pd.Series(dtype=str)) == "BSE").sum()) if isinstance(master, pd.DataFrame) and not master.empty else 0,
    }
