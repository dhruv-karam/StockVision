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

MODULE_VERSION = "1.2.0"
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
                "Kotak Neo SDK is not installed. Add kotakneoapi==3.0.13 to requirements.txt (the currently published SDK release)."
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



def _canonical_token(value: Any) -> str:
    """Normalize numeric tokens that may arrive as ints/floats/decimal strings."""
    raw = _text(value)
    if not raw:
        return ""
    # Instrument tokens are identifiers, not quantities. Remove only a numeric
    # .0 suffix sometimes introduced by CSV/JSON conversion.
    if re.fullmatch(r"\d+\.0+", raw):
        raw = raw.split(".", 1)[0]
    return raw.strip()


def _json_object(value: Any) -> Any:
    """Decode JSON strings returned by wrappers while leaving ordinary strings alone."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _extract_quote_rows(response: Any) -> list[dict[str, Any]]:
    """Extract quote dictionaries from Kotak SDK response variants."""
    response = _json_object(response)
    if isinstance(response, list):
        rows: list[dict[str, Any]] = []
        for item in response:
            item = _json_object(item)
            if isinstance(item, dict):
                nested = _extract_quote_rows(item) if not any(
                    key in item for key in ("ltp", "last_traded_price", "exchange_token", "instrument_token", "token", "tok")
                ) else [item]
                rows.extend(nested)
        return rows

    if not isinstance(response, dict):
        return []

    # Explicit provider error shapes used across Kotak endpoints.
    error_value = (
        response.get("Error")
        or response.get("Error Message")
        or response.get("error")
        or response.get("emsg")
        or response.get("errMsg")
    )
    stat = _text(response.get("stat")).lower()
    if error_value or stat in {"not_ok", "error", "failed"}:
        if isinstance(error_value, list) and error_value and isinstance(error_value[0], dict):
            message = error_value[0].get("message") or error_value[0].get("emsg") or error_value[0]
        else:
            message = error_value or response.get("message") or response.get("desc") or "Kotak returned an unsuccessful quote response."
        raise KotakNeoMCXError(_text(message))

    # New and older SDK response wrappers.
    for key in ("data", "items", "quotes", "result", "records", "response"):
        value = _json_object(response.get(key))
        if isinstance(value, list):
            return _extract_quote_rows(value)
        if isinstance(value, dict):
            nested = _extract_quote_rows(value)
            if nested:
                return nested

    # Some gateways return a token-keyed dictionary instead of a list.
    token_rows: list[dict[str, Any]] = []
    for key, value in response.items():
        value = _json_object(value)
        if isinstance(value, dict) and any(
            field in value for field in ("ltp", "last_traded_price", "lastTradedPrice", "exchange_token", "instrument_token")
        ):
            row = dict(value)
            row.setdefault("exchange_token", key)
            token_rows.append(row)
    if token_rows:
        return token_rows

    # Direct single-quote dictionary.
    if any(key in response for key in ("ltp", "last_traded_price", "lastTradedPrice", "exchange_token", "instrument_token", "token", "tok")):
        return [response]
    return []


def _first_present(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None



def normalise_quote(row: dict[str, Any], contract: dict[str, Any] | pd.Series) -> dict[str, Any] | None:
    """Map one Kotak quote payload to STOCKVISION's normalized MCX quote."""
    contract = dict(contract)
    # Some response gateways wrap the actual quote under data/quote/marketData.
    merged = dict(row)
    for nested_key in ("data", "quote", "marketData", "market_data", "ltpData"):
        nested = _json_object(merged.get(nested_key))
        if isinstance(nested, dict):
            merged.update(nested)

    token = _canonical_token(
        _first_present(contract, "broker_token", "instrument_token", "token", "pSymbol")
    )
    ltp = _number(_first_present(
        merged, "ltp", "last_traded_price", "lastTradedPrice", "last_price", "lastPrice"
    ))
    if not token or ltp is None or ltp <= 0:
        return None

    ohlc = _first_present(merged, "ohlc", "OHLC") 
    if not isinstance(ohlc, dict):
        ohlc = {}
    depth = _first_present(merged, "depth", "market_depth", "marketDepth")
    if not isinstance(depth, dict):
        depth = {}
    buys = _first_present(depth, "buy", "bids") or []
    sells = _first_present(depth, "sell", "asks") or []
    best_bid = buys[0] if isinstance(buys, list) and buys and isinstance(buys[0], dict) else {}
    best_ask = sells[0] if isinstance(sells, list) and sells and isinstance(sells[0], dict) else {}

    stamp = _first_present(merged, "lstup_time", "timestamp", "ts", "lastUpdateTime", "last_update_time")
    stamp_text = _text(stamp)
    if stamp_text in {"", "0", "0.0", "None"}:
        timestamp = None
    elif stamp_text.isdigit():
        timestamp = pd.to_datetime(int(stamp_text), unit="s", utc=True, errors="coerce")
        timestamp = timestamp.isoformat() if pd.notna(timestamp) else None
    else:
        parsed = pd.to_datetime(stamp_text, utc=True, errors="coerce")
        timestamp = parsed.isoformat() if pd.notna(parsed) else None

    return {
        "instrument_id": _text(contract.get("instrument_id")) or f"KOTAK-MCX-{token}",
        "broker_token": token,
        "exchange_segment": EXCHANGE_SEGMENT,
        "symbol": _text(contract.get("symbol") or _first_present(merged, "display_symbol", "trading_symbol", "tradingSymbol")),
        "timestamp": timestamp,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "ltp": ltp,
        "ltq": _number(_first_present(merged, "last_traded_quantity", "lastTradedQuantity", "ltq")),
        "bid": _number(_first_present(best_bid, "price", "bid_price", "bidPrice")),
        "bid_qty": _number(_first_present(best_bid, "quantity", "qty", "bid_qty")),
        "ask": _number(_first_present(best_ask, "price", "ask_price", "askPrice")),
        "ask_qty": _number(_first_present(best_ask, "quantity", "qty", "ask_qty")),
        "open": _number(_first_present(ohlc, "open", "o")),
        "high": _number(_first_present(ohlc, "high", "h")),
        "low": _number(_first_present(ohlc, "low", "l")),
        "close": _number(_first_present(ohlc, "close", "c", "prevClose", "prev_close")),
        "total_traded_qty": _number(_first_present(
            merged, "last_volume", "volume_traded_today", "volumeTradedToday", "volume", "total_traded_qty", "totalTradedQty"
        )),
        "open_interest": _number(_first_present(
            merged, "open_int", "open_interest", "openInterest", "oi", "openInt"
        )),
        "atp": _number(_first_present(merged, "avg_cost", "average_traded_price", "averageTradedPrice", "atp")),
        "change": _number(_first_present(merged, "change", "net_change", "netChange", "price_change")),
        "change_pct": _number(_first_present(merged, "per_change", "perChange", "change_pct", "percentChange", "changePercent")),
        "total_buy": _number(_first_present(merged, "total_buy", "totalBuy")),
        "total_sell": _number(_first_present(merged, "total_sell", "totalSell")),
        "source": "Kotak Neo quote snapshot",
        "feed_type": "REST_SNAPSHOT",
        "raw": row,
        "raw_fields": sorted(str(k) for k in merged.keys()),
    }



def fetch_quotes_with_diagnostics(
    consumer_key: str,
    contracts: pd.DataFrame | Iterable[dict[str, Any]],
    *,
    client_factory: Callable[..., Any] | None = None,
    batch_size: int = QUOTE_BATCH_SIZE,
    pause_seconds: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch quotes and return safe diagnostics without exposing credentials or prices."""
    if isinstance(contracts, pd.DataFrame):
        contract_rows = contracts.to_dict("records")
    else:
        contract_rows = [dict(row) for row in contracts]
    contract_rows = [
        row for row in contract_rows
        if _canonical_token(_first_present(row, "broker_token", "instrument_token", "token", "pSymbol"))
    ]
    if not contract_rows:
        return [], {
            "requested_contracts": 0, "raw_quote_rows": 0, "matched_rows": 0,
            "normalized_quotes": 0, "quotes_with_ltp": 0, "unmatched_rows": 0,
            "response_shapes": [], "sample_fields": [],
        }
    if batch_size < 1 or batch_size > QUOTE_BATCH_SIZE:
        raise ValueError(f"Kotak quotes supports at most {QUOTE_BATCH_SIZE} instruments per request.")

    client = _make_client(consumer_key, client_factory=client_factory)
    by_token = {
        _canonical_token(_first_present(row, "broker_token", "instrument_token", "token", "pSymbol")): row
        for row in contract_rows
    }
    by_symbol = {
        _text(_first_present(row, "symbol", "trading_symbol")).upper(): row
        for row in contract_rows if _text(_first_present(row, "symbol", "trading_symbol"))
    }

    results: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "requested_contracts": len(by_token),
        "raw_quote_rows": 0,
        "matched_rows": 0,
        "normalized_quotes": 0,
        "quotes_with_ltp": 0,
        "unmatched_rows": 0,
        "response_shapes": [],
        "sample_fields": [],
    }
    token_list = list(by_token)
    for offset in range(0, len(token_list), batch_size):
        batch_tokens = token_list[offset:offset + batch_size]
        instruments = [
            {"instrument_token": token, "exchange_segment": EXCHANGE_SEGMENT}
            for token in batch_tokens
        ]
        try:
            response = client.quotes(instrument_tokens=instruments, quote_type="all")
            parsed_response = _json_object(response)
            rows = _extract_quote_rows(parsed_response)
        except Exception as exc:
            raise KotakNeoMCXError(f"Kotak Neo quote request failed: {exc.__class__.__name__}: {exc}") from exc

        diagnostics["response_shapes"].append(
            type(parsed_response).__name__
            + (f" keys={','.join(sorted(str(k) for k in parsed_response.keys())[:12])}" if isinstance(parsed_response, dict) else "")
        )
        diagnostics["raw_quote_rows"] += len(rows)
        if rows and not diagnostics["sample_fields"]:
            diagnostics["sample_fields"] = sorted(str(k) for k in rows[0].keys())

        for quote_row in rows:
            token_value = _first_present(
                quote_row, "exchange_token", "instrument_token", "token", "tok", "pSymbol", "exchangeToken"
            )
            quote_token = _canonical_token(token_value)
            contract = by_token.get(quote_token) if quote_token else None
            if contract is None:
                display = _text(_first_present(
                    quote_row, "display_symbol", "trading_symbol", "tradingSymbol", "symbol", "ts"
                )).upper()
                contract = by_symbol.get(display) if display else None
            if contract is None and len(batch_tokens) == 1:
                # Safe single-instrument fallback only; never guess among a batch.
                contract = by_token.get(batch_tokens[0])
            if contract is None:
                diagnostics["unmatched_rows"] += 1
                continue

            diagnostics["matched_rows"] += 1
            normalized = normalise_quote(quote_row, contract)
            if normalized:
                diagnostics["normalized_quotes"] += 1
                if normalized.get("ltp") is not None:
                    diagnostics["quotes_with_ltp"] += 1
                results.append(normalized)

        if offset + batch_size < len(token_list) and pause_seconds > 0:
            time.sleep(pause_seconds)

    return results, diagnostics


def fetch_quotes(
    consumer_key: str,
    contracts: pd.DataFrame | Iterable[dict[str, Any]],
    *,
    client_factory: Callable[..., Any] | None = None,
    batch_size: int = QUOTE_BATCH_SIZE,
    pause_seconds: float = 0.05,
) -> list[dict[str, Any]]:
    """Backward-compatible quote fetcher returning normalized snapshots only."""
    rows, _diagnostics = fetch_quotes_with_diagnostics(
        consumer_key,
        contracts,
        client_factory=client_factory,
        batch_size=batch_size,
        pause_seconds=pause_seconds,
    )
    return rows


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
            item = dict(quote)
            # Kotak's timestamp is the last-trade/provider timestamp and may not
            # change between REST polls. Store each sampled observation using
            # STOCKVISION's actual capture time; retain provider time in raw_json.
            if str(item.get("feed_type") or "").upper() == "REST_SNAPSHOT":
                item.setdefault(
                    "captured_at",
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                )
                item["source"] = "Kotak Neo sampled L1 quote"
            mcx_datafeed.ingest_quote(item, update_feed_state=False)
            quote_count += 1
        except (TypeError, ValueError):
            continue
    return {"contracts": contract_count, "quotes": quote_count}



def search_contract_master(
    frame: pd.DataFrame,
    query: str,
    *,
    limit: int = 40,
    active_only: bool = True,
) -> pd.DataFrame:
    """Search Kotak's normalized MCX contract master for global app search.

    Searches readable commodity names, broker trading symbols, expiry dates,
    contract months, and product types. The caller supplies the authoritative
    contract master; no Yahoo symbol aliases or synthetic contracts are used.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    if active_only and "expiry" in out.columns:
        today = pd.Timestamp.now(tz="Asia/Kolkata").date()
        expiry = pd.to_datetime(out["expiry"], errors="coerce").dt.date
        out = out[expiry.isna() | (expiry >= today)].copy()
    q = re.sub(r"\s+", "", str(query or "")).upper()
    if q:
        fields = [
            c for c in ("commodity", "symbol", "trading_symbol", "contract_month",
                        "expiry", "product", "quotation_unit")
            if c in out.columns
        ]
        if not fields:
            return pd.DataFrame()
        searchable = out[fields].fillna("").astype(str).agg(" ".join, axis=1)
        compact = searchable.str.replace(r"\s+", "", regex=True).str.upper()
        # Add human-friendly commodity synonyms so searches such as "Gold
        # Mini" find the GOLDM trading symbols and "Crude Oil Mini" finds
        # CRUDEOILM. This is a display/search alias only; broker tokens remain
        # the identifiers used for market-data requests.
        commodity_values = out["commodity"].fillna("").astype(str).str.upper() if "commodity" in out else pd.Series("", index=out.index)
        alias_map = {
            "GOLDM": "GOLD MINI", "GOLDMIC": "GOLD MICRO",
            "SILVERM": "SILVER MINI", "SILVERMIC": "SILVER MICRO",
            "CRUDEOILM": "CRUDE OIL MINI", "CRUDEOIL": "CRUDE OIL",
            "NATURALGAS": "NATURAL GAS", "ALUMINIUM": "ALUMINUM",
        }
        alias_text = commodity_values.map(lambda value: alias_map.get(value, ""))
        searchable_with_alias = searchable + " " + alias_text
        compact_with_alias = searchable_with_alias.str.replace(r"\s+", "", regex=True).str.upper()
        mask = (
            searchable_with_alias.str.contains(re.escape(str(query).strip()), case=False, na=False)
            | compact_with_alias.str.contains(re.escape(q), na=False)
        )
        out = out.loc[mask].copy()
    sort_cols = [c for c in ("commodity", "expiry", "symbol") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, na_position="last")
    return out.head(max(1, min(int(limit), 100))).reset_index(drop=True)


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
