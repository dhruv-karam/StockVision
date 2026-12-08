"""Kotak Neo MCX market-data adapter for STOCKVISION.

Read-only integration: downloads the current MCX instrument master and fetches
quotes for MCX futures contracts.  It does not place, modify, or cancel orders.

Kotak Neo's current SDK documents scrip_master() and quotes() as Consumer-Key
market-data calls that do not require a completed TOTP/MPIN session.  Its
historical_data endpoint explicitly excludes the mcx_fo segment, so this module
does not pretend to provide historical MCX candles.
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

import pandas as pd

MODULE_VERSION = "1.0.0"
EXCHANGE_SEGMENT = "mcx_fo"
QUOTE_BATCH_SIZE = 50


class KotakNeoMCXError(RuntimeError):
    """Safe, user-presentable Kotak Neo MCX integration error."""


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
        value = float(str(value).replace(",", "").strip())
        return value if pd.notna(value) else None
    except (TypeError, ValueError):
        return None


def _make_client(consumer_key: str, client_factory: Callable[..., Any] | None = None) -> Any:
    key = str(consumer_key or "").strip()
    if not key:
        raise KotakNeoMCXError("Kotak Neo Consumer Key is not configured.")
    factory = client_factory
    if factory is None:
        try:
            from neo_api_client import NeoAPI  # type: ignore
        except ImportError as exc:
            raise KotakNeoMCXError(
                "Kotak Neo SDK is not installed. Add kotakneoapi>=3.0.14 to requirements.txt."
            ) from exc
        factory = NeoAPI
    try:
        return factory(consumer_key=key, environment="prod")
    except TypeError:
        # Accommodate simple test doubles without weakening the production API.
        return factory(key)


def _extract_file_urls(response: Any) -> list[str]:
    """Handle SDK responses documented as either a URL or a filesPaths object."""
    urls: list[str] = []
    if isinstance(response, str):
        urls = [response]
    elif isinstance(response, dict):
        if response.get("Error") or response.get("Error Message") or response.get("error"):
            raise KotakNeoMCXError(_text(response.get("message") or response.get("Error") or response.get("Error Message") or response.get("error")))
        candidates = response.get("filesPaths") or response.get("files_paths") or response.get("data")
        if isinstance(candidates, str):
            urls = [candidates]
        elif isinstance(candidates, list):
            urls = [str(value) for value in candidates if value]
    elif isinstance(response, list):
        urls = [str(value) for value in response if value]

    selected = [url for url in urls if "mcx_fo" in url.lower() and url.lower().split("?")[0].endswith(".csv")]
    if not selected:
        raise KotakNeoMCXError(
            "Kotak Neo returned no MCX futures CSV URL in scrip_master(). Check Consumer Key validity and MCX segment access."
        )
    return selected[:1]


def _download_text(url: str, timeout: int = 20) -> str:
    request = urllib.request.Request(
        url,
        headers={"Accept": "text/csv,*/*", "User-Agent": "STOCKVISION-KotakNeo-MCX/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(25_000_000)
        text = raw.decode("utf-8-sig", errors="replace")
        if not text.strip() or "<html" in text[:500].lower():
            raise KotakNeoMCXError("Kotak Neo MCX instrument master download returned an empty or HTML response.")
        return text
    except KotakNeoMCXError:
        raise
    except Exception as exc:
        raise KotakNeoMCXError(f"Could not download the Kotak Neo MCX instrument master: {exc.__class__.__name__}: {exc}") from exc


def _read_master_csv(csv_text: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.StringIO(csv_text), dtype=str, low_memory=False)
        # Some older transformed files use semicolon delimiters.
        if len(frame.columns) == 1 and ";" in str(frame.columns[0]):
            frame = pd.read_csv(io.StringIO(csv_text), sep=";", dtype=str, low_memory=False)
        if len(frame.columns) == 1 and "," in str(frame.iloc[0, 0] if not frame.empty else ""):
            frame = pd.read_csv(io.StringIO(csv_text), sep=None, engine="python", dtype=str)
        if frame.empty:
            raise KotakNeoMCXError("Kotak Neo MCX instrument master contains no rows.")
        return frame
    except KotakNeoMCXError:
        raise
    except Exception as exc:
        raise KotakNeoMCXError(f"Could not parse Kotak Neo MCX instrument master CSV: {exc}") from exc


def _column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    return {re.sub(r"[^a-z0-9]", "", str(col).lower()): str(col) for col in frame.columns}


def _col(row: pd.Series, lookup: dict[str, str], *names: str) -> Any:
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in lookup:
            return row.get(lookup[key])
    return None


def _expiry_date(value: Any) -> str | None:
    text = _text(value)
    if not text:
        return None
    numeric = _number(text)
    if numeric is not None and numeric > 100_000_000:
        # Kotak documents MCX/BSE-F&O lExpiryDate as Unix epoch seconds.
        unit = "ms" if numeric > 100_000_000_000 else "s"
        stamp = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
        if pd.notna(stamp):
            return stamp.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
    stamp = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.notna(stamp):
        return stamp.strftime("%Y-%m-%d")
    # Numeric YYYYMMDD contract dates sometimes appear in vendor exports.
    if re.fullmatch(r"20\d{6}", text):
        stamp = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
        if pd.notna(stamp):
            return stamp.strftime("%Y-%m-%d")
    return None


def _commodity_code(symbol_name: str, trading_symbol: str, description: str) -> str:
    value = _text(symbol_name).upper()
    if value and not value.isdigit():
        return value.replace(" ", "")
    combined = f"{trading_symbol} {description}".upper()
    match = re.search(r"\b(GOLDMIC|GOLDM|GOLD|SILVERMIC|SILVERM|SILVER|CRUDEOILM|CRUDEOIL|NATURALGAS|COPPER|ZINC|LEAD|ALUMINIUM|NICKEL|MENTHAOIL|COTTONCNDY|COTTON|CARDAMOM)\b", combined)
    if match:
        return match.group(1)
    match = re.match(r"([A-Z]+)", trading_symbol.upper())
    return match.group(1) if match else "MCX"


def normalise_mcx_master(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert Kotak's mcx_fo.csv into STOCKVISION's contract schema.

    Key Kotak fields: pSymbol (market-data instrument token), pExchSeg,
    pInstType, pSymbolName, pTrdSymbol, pOptionType, dTickSize, lLotSize,
    lExpiryDate and dStrikePrice.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    lookup = _column_lookup(frame)
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        token = _text(_col(row, lookup, "pSymbol", "instrument_token", "token", "security_id"))
        segment = _text(_col(row, lookup, "pExchSeg", "exchange_segment"), EXCHANGE_SEGMENT).lower()
        inst_type = _text(_col(row, lookup, "pInstType", "instrument_type", "instrumentType")).upper()
        trading_symbol = _text(_col(row, lookup, "pTrdSymbol", "trading_symbol", "symbol")).upper()
        symbol_name = _text(_col(row, lookup, "pSymbolName", "symbol_name", "underlying")).upper()
        description = _text(_col(row, lookup, "pDesc", "pInstrumentInfo", "description"))
        option_type = _text(_col(row, lookup, "pOptionType", "option_type")).upper()
        if not token or not trading_symbol or segment not in {"mcx_fo", "mcx fo", "mcx"}:
            continue
        # STOCKVISION's MCX research page is for futures, not commodity options.
        if option_type in {"CE", "PE", "CALL", "PUT"} or "OPT" in inst_type:
            continue
        if inst_type and "FUT" not in inst_type and not re.search(r"FUT$", trading_symbol):
            continue
        if not inst_type and not re.search(r"FUT$", trading_symbol):
            # Do not accidentally import non-future rows from a mixed file.
            continue
        expiry = _expiry_date(_col(row, lookup, "lExpiryDate", "pExpiryDate", "expiry", "expiry_date"))
        commodity = _commodity_code(symbol_name, trading_symbol, description)
        expiry_stamp = pd.to_datetime(expiry, errors="coerce") if expiry else pd.NaT
        contract_month = expiry_stamp.strftime("%b%Y") if pd.notna(expiry_stamp) else ""
        lot_size = _number(_col(row, lookup, "lLotSize", "iLotSize", "lot_size"))
        tick_size = _number(_col(row, lookup, "dTickSize", "tick_size", "minimum_price_variation"))
        strike = _number(_col(row, lookup, "dStrikePrice", "strike_price"))
        quote_unit = _text(_col(row, lookup, "pPriceQuatation", "pPriceUnits", "pTrdUnits", "quotation_unit"))
        instrument_id = f"KOTAK-MCX-{token}"
        records.append({
            "instrument_id": instrument_id,
            "broker_token": token,
            "exchange_segment": EXCHANGE_SEGMENT,
            "symbol": trading_symbol,
            "trading_symbol": trading_symbol,
            "commodity": commodity,
            "product": inst_type or "FUTCOM",
            "expiry": expiry,
            "contract_month": contract_month,
            "lot_size": lot_size,
            "tick_size": tick_size,
            "strike": strike,
            "option_type": option_type or None,
            "quotation_unit": quote_unit or None,
            "description": description,
            "raw_json": json.dumps({str(k): (None if pd.isna(v) else str(v)) for k, v in row.to_dict().items()}, default=str),
        })
    if not records:
        raise KotakNeoMCXError(
            "Kotak returned an MCX instrument master, but no futures rows matched the documented pSymbol/pTrdSymbol/pExchSeg fields. "
            "Check the latest MCX master schema and contract entitlements."
        )
    out = pd.DataFrame(records).drop_duplicates("instrument_id", keep="last")
    if "expiry" in out:
        out = out.sort_values(["commodity", "expiry", "symbol"], na_position="last")
    return out.reset_index(drop=True)


def fetch_contract_master(
    consumer_key: str,
    *,
    client_factory: Callable[..., Any] | None = None,
    downloader: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    """Fetch Kotak's latest daily MCX futures master and normalize it."""
    client = _make_client(consumer_key, client_factory=client_factory)
    try:
        response = client.scrip_master(exchange_segment=EXCHANGE_SEGMENT)
    except Exception as exc:
        raise KotakNeoMCXError(f"Kotak Neo scrip master request failed: {exc.__class__.__name__}: {exc}") from exc
    urls = _extract_file_urls(response)
    csv_text = (downloader or _download_text)(urls[0])
    frame = _read_master_csv(csv_text)
    result = normalise_mcx_master(frame)
    result.attrs["master_url"] = urls[0]
    result.attrs["source"] = "Kotak Neo MCX instrument master"
    result.attrs["downloaded_at"] = datetime.now(timezone.utc).isoformat()
    return result


def _extract_quote_rows(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, list):
        return [dict(row) for row in response if isinstance(row, dict)]
    if isinstance(response, dict):
        for key in ("data", "items", "quotes", "result"):
            value = response.get(key)
            if isinstance(value, list):
                return [dict(row) for row in value if isinstance(row, dict)]
            if isinstance(value, dict):
                nested = _extract_quote_rows(value)
                if nested:
                    return nested
        if response.get("Error") or response.get("Error Message") or response.get("error"):
            raise KotakNeoMCXError(_text(response.get("message") or response.get("Error") or response.get("error")))
    return []


def normalise_quote(row: dict[str, Any], contract: dict[str, Any] | pd.Series) -> dict[str, Any] | None:
    """Map one Kotak quote payload to STOCKVISION's normalized MCX quote."""
    contract = dict(contract)
    token = _text(contract.get("broker_token") or contract.get("instrument_token"))
    ltp = _number(row.get("ltp") or row.get("last_traded_price"))
    if not token or ltp is None or ltp <= 0:
        return None
    ohlc = row.get("ohlc") if isinstance(row.get("ohlc"), dict) else {}
    depth = row.get("depth") if isinstance(row.get("depth"), dict) else {}
    buys = depth.get("buy") if isinstance(depth.get("buy"), list) else []
    sells = depth.get("sell") if isinstance(depth.get("sell"), list) else []
    best_bid = buys[0] if buys and isinstance(buys[0], dict) else {}
    best_ask = sells[0] if sells and isinstance(sells[0], dict) else {}
    stamp = row.get("lstup_time") or row.get("timestamp") or row.get("ts")
    stamp_text = _text(stamp)
    if stamp_text.isdigit():
        timestamp = pd.to_datetime(int(stamp_text), unit="s", utc=True).isoformat()
    else:
        parsed = pd.to_datetime(stamp_text, utc=True, errors="coerce") if stamp_text else pd.Timestamp.now(tz="UTC")
        timestamp = parsed.isoformat() if pd.notna(parsed) else pd.Timestamp.now(tz="UTC").isoformat()
    return {
        "instrument_id": _text(contract.get("instrument_id")) or f"KOTAK-MCX-{token}",
        "broker_token": token,
        "exchange_segment": EXCHANGE_SEGMENT,
        "symbol": _text(contract.get("symbol") or row.get("display_symbol")),
        "timestamp": timestamp,
        "ltp": ltp,
        "ltq": _number(row.get("last_traded_quantity")),
        "bid": _number(best_bid.get("price")),
        "bid_qty": _number(best_bid.get("quantity")),
        "ask": _number(best_ask.get("price")),
        "ask_qty": _number(best_ask.get("quantity")),
        "open": _number(ohlc.get("open")),
        "high": _number(ohlc.get("high")),
        "low": _number(ohlc.get("low")),
        "close": _number(ohlc.get("close")),
        "total_traded_qty": _number(row.get("last_volume") or row.get("volume_traded_today")),
        "open_interest": _number(row.get("open_int") or row.get("open_interest")),
        "atp": _number(row.get("avg_cost") or row.get("average_traded_price")),
        "change": _number(row.get("change")),
        "change_pct": _number(row.get("per_change")),
        "total_buy": _number(row.get("total_buy")),
        "total_sell": _number(row.get("total_sell")),
        "source": "Kotak Neo quote snapshot",
        "feed_type": "REST_SNAPSHOT",
        "raw": row,
    }


def fetch_quotes(
    consumer_key: str,
    contracts: pd.DataFrame | Iterable[dict[str, Any]],
    *,
    client_factory: Callable[..., Any] | None = None,
    batch_size: int = QUOTE_BATCH_SIZE,
    pause_seconds: float = 0.05,
) -> list[dict[str, Any]]:
    """Fetch quote snapshots for supplied MCX contracts in batches of <=50."""
    if isinstance(contracts, pd.DataFrame):
        contract_rows = contracts.to_dict("records")
    else:
        contract_rows = [dict(row) for row in contracts]
    contract_rows = [row for row in contract_rows if _text(row.get("broker_token") or row.get("instrument_token"))]
    if not contract_rows:
        return []
    if batch_size < 1 or batch_size > QUOTE_BATCH_SIZE:
        raise ValueError(f"Kotak quotes supports at most {QUOTE_BATCH_SIZE} instruments per request.")
    client = _make_client(consumer_key, client_factory=client_factory)
    by_token: dict[str, dict[str, Any]] = {}
    for row in contract_rows:
        token = _text(row.get("broker_token") or row.get("instrument_token"))
        by_token[token] = row

    results: list[dict[str, Any]] = []
    token_list = list(by_token)
    for offset in range(0, len(token_list), batch_size):
        batch_tokens = token_list[offset:offset + batch_size]
        instruments = [
            {"instrument_token": token, "exchange_segment": EXCHANGE_SEGMENT}
            for token in batch_tokens
        ]
        try:
            response = client.quotes(instrument_tokens=instruments, quote_type="all")
            rows = _extract_quote_rows(response)
        except Exception as exc:
            raise KotakNeoMCXError(f"Kotak Neo quote request failed: {exc.__class__.__name__}: {exc}") from exc
        for quote_row in rows:
            token = _text(quote_row.get("exchange_token") or quote_row.get("instrument_token") or quote_row.get("token"))
            contract = by_token.get(token)
            if contract is None and len(batch_tokens) == 1:
                contract = by_token.get(batch_tokens[0])
            if contract is None:
                # Match by provider display symbol when the quote omits its token.
                display = _text(quote_row.get("display_symbol") or quote_row.get("trading_symbol")).upper()
                contract = next((c for c in by_token.values() if _text(c.get("symbol")).upper() == display), None)
            if contract is None:
                continue
            normalized = normalise_quote(quote_row, contract)
            if normalized:
                results.append(normalized)
        if offset + batch_size < len(token_list) and pause_seconds > 0:
            time.sleep(pause_seconds)
    return results


def persist_to_stockvision(contracts: pd.DataFrame, quotes: Iterable[dict[str, Any]] = ()) -> dict[str, int]:
    """Persist normalized Kotak contracts and quote snapshots into mcx_datafeed."""
    import mcx_datafeed

    if contracts is None or contracts.empty:
        contract_count = 0
    else:
        contract_count = mcx_datafeed.upsert_contract_records(contracts.to_dict("records"))
    quote_count = 0
    for quote in quotes:
        try:
            mcx_datafeed.ingest_quote(quote, update_feed_state=False)
            quote_count += 1
        except (TypeError, ValueError):
            continue
    return {"contracts": contract_count, "quotes": quote_count}


def contracts_for_display(frame: pd.DataFrame, active_only: bool = True) -> pd.DataFrame:
    """Return a stable, sorted contract table for the MCX UI."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    if active_only and "expiry" in out:
        today = pd.Timestamp.now(tz="Asia/Kolkata").date()
        expiries = pd.to_datetime(out["expiry"], errors="coerce").dt.date
        out = out[expiries.isna() | (expiries >= today)]
    if "commodity" in out and "expiry" in out:
        out = out.sort_values(["commodity", "expiry", "symbol"], na_position="last")
    return out.reset_index(drop=True)


def status_summary(contracts: pd.DataFrame, quotes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    quote_rows = list(quotes)
    return {
        "provider": "Kotak Neo",
        "exchange_segment": EXCHANGE_SEGMENT,
        "contracts_loaded": int(len(contracts)) if contracts is not None else 0,
        "quotes_received": len(quote_rows),
        "quote_timestamp": max((_text(q.get("timestamp")) for q in quote_rows), default="") or None,
        "mode": "REST quote snapshots (user-triggered refresh)",
        "historical_candles_supported": False,
    }
