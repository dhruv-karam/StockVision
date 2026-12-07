"""Official NSE shareholding-pattern retrieval and XBRL parsing.

This module uses exchange-filed XBRL rather than estimating ownership
from third-party market-data fields.

The public NSE endpoint used to locate filings is undocumented. It may
change, rate-limit automated clients, or require updates to this adapter.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from http.cookiejar import CookieJar
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import HTTPCookieProcessor, Request, build_opener
import xml.etree.ElementTree as ET


NSE_HOME = "https://www.nseindia.com/"
NSE_SHAREHOLDING_API = (
    "https://www.nseindia.com/api/corporate-share-holdings-master"
)
NSE_ARCHIVE_ROOT = "https://nsearchives.nseindia.com/"
NSE_SHAREHOLDING_PAGE = (
    "https://www.nseindia.com/companies-listing/"
    "corporate-filings-shareholding-pattern"
)

REQUEST_TIMEOUT_SECONDS = 20
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/132.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

_CATEGORY_MEMBER_NAMES = {
    "promoter_pct": {
        "shareholdingofpromoterandpromotergroupmember",
        "promoterandpromotergroupmember",
    },
    "fii_pct": {
        "institutionsforeignmember",
        "foreignportfolioinvestorsmember",
        "foreigninstitutionalinvestorsmember",
    },
    "mutual_fund_pct": {
        "mutualfundsmember",
        "mutualfundmember",
    },
    "dii_pct": {
        "institutionsdomesticmember",
        "domesticinstitutionmember",
    },
    "public_pct": {
        "publicshareholdingmember",
    },
    "non_institutional_pct": {
        "noninstitutionsmember",
        "noninstitutionalshareholdersmember",
    },
}


class ShareholdingDataError(RuntimeError):
    """Raised when exchange shareholding filings cannot be retrieved or parsed."""


def _local_name(tag: str) -> str:
    """Return an XML local name independent of its namespace prefix."""
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def _normalise_member(value: str) -> str:
    return "".join(
        character.lower()
        for character in _local_name(value)
        if character.isalnum()
    )


def _parse_date(value: Any) -> date | None:
    """Parse exchange dates without assuming one date format."""
    if value is None:
        return None

    raw = str(value).strip()
    if not raw:
        return None

    raw = raw.replace("Z", "+00:00")

    try:
        return datetime.fromisoformat(raw[:19]).date()
    except ValueError:
        pass

    for fmt in (
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d-%m-%Y",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%b-%y",
        "%d/%b/%Y",
    ):
        try:
            return datetime.strptime(raw[:11].strip(), fmt).date()
        except ValueError:
            continue

    return None


def _date_sort_value(value: Any) -> tuple[int, int, int]:
    parsed = _parse_date(value)
    if parsed is None:
        return (0, 0, 0)

    return (parsed.year, parsed.month, parsed.day)


def _open_nse_session():
    """Create a cookie-aware opener and warm it on the NSE homepage."""
    cookie_jar = CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookie_jar))

    warm_request = Request(
        NSE_HOME,
        headers={
            **_HEADERS,
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;"
                "q=0.9,*/*;q=0.8"
            ),
        },
    )

    try:
        with opener.open(
            warm_request,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            response.read(256 * 1024)

    except (HTTPError, URLError, TimeoutError) as exc:
        raise ShareholdingDataError(
            "Could not establish a session with NSE. "
            "The exchange may be rate-limiting this request."
        ) from exc

    return opener


def _get_bytes(opener, url: str, referer: str) -> bytes:
    request = Request(
        url,
        headers={
            **_HEADERS,
            "Referer": referer,
            "Accept-Encoding": "identity",
        },
    )

    try:
        with opener.open(
            request,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            body = response.read(MAX_DOWNLOAD_BYTES + 1)

    except (HTTPError, URLError, TimeoutError) as exc:
        code = getattr(exc, "code", None)
        detail = f" (HTTP {code})" if code else ""
        raise ShareholdingDataError(
            f"NSE request failed{detail}."
        ) from exc

    if len(body) > MAX_DOWNLOAD_BYTES:
        raise ShareholdingDataError(
            "The exchange filing is larger than the supported download limit."
        )

    return body


def _payload_rows(payload: Any) -> list[dict[str, Any]]:
    """Extract filing rows from common JSON response shapes."""
    if isinstance(payload, list):
        return [
            item for item in payload
            if isinstance(item, dict)
        ]

    if isinstance(payload, dict):
        for key in (
            "data",
            "records",
            "results",
            "shareholdingPatterns",
            "shareholdingPattern",
        ):
            candidate = payload.get(key)

            if isinstance(candidate, list):
                return [
                    item for item in candidate
                    if isinstance(item, dict)
                ]

    return []


def _first_value(
    row: dict[str, Any],
    names: tuple[str, ...],
) -> Any:
    for name in names:
        value = row.get(name)
        if value not in (None, "", "-"):
            return value

    return None


def _normalise_filing(
    row: dict[str, Any],
    index: int,
) -> dict[str, Any] | None:
    as_on = _first_value(
        row,
        ("date", "asOnDate", "as_on_date", "period", "asOn"),
    )

    xbrl = _first_value(
        row,
        (
            "xbrl",
            "xbrlUrl",
            "xbrlURL",
            "xbrlFileLink",
            "fileUrl",
            "downloadUrl",
        ),
    )

    if not xbrl:
        return None

    xbrl_url = urljoin(
        NSE_ARCHIVE_ROOT,
        str(xbrl).strip(),
    )

    # Only allow exchange-controlled filing hosts.
    if not xbrl_url.startswith(
        (
            "https://nsearchives.nseindia.com/",
            "https://www.nseindia.com/",
        )
    ):
        return None

    submission_date = _first_value(
        row,
        (
            "submission_date",
            "submissionDate",
            "broadcastDateTime",
            "disseminationDate",
        ),
    )

    revision_date = _first_value(
        row,
        ("revision_date", "revisionDate"),
    )

    return {
        "as_on_date": str(as_on or "").strip(),
        "as_on_sort": _date_sort_value(as_on),
        "submission_date": str(submission_date or "").strip(),
        "submission_sort": _date_sort_value(submission_date),
        "revision_date": str(revision_date or "").strip(),
        "xbrl_url": xbrl_url,
        "record_id": str(
            _first_value(row, ("recordId", "record_id", "id")) or ""
        ),
        "source_order": index,
        "revised": bool(
            row.get("revised")
            or row.get("isRevised")
            or revision_date
        ),
    }


def _latest_filing_per_period(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the latest submitted/revised filing for each as-on date."""
    by_period: dict[str, dict[str, Any]] = {}

    for filing in rows:
        key = filing["as_on_date"] or filing["xbrl_url"]
        prior = by_period.get(key)

        if prior is None:
            by_period[key] = filing
            continue

        current_rank = (
            filing["submission_sort"],
            filing["source_order"],
        )

        prior_rank = (
            prior["submission_sort"],
            prior["source_order"],
        )

        if current_rank > prior_rank:
            by_period[key] = filing

    return sorted(
        by_period.values(),
        key=lambda item: (
            item["as_on_sort"],
            item["submission_sort"],
        ),
        reverse=True,
    )


def _classify_context_members(
    members: list[str],
) -> str | None:
    normalized = [
        _normalise_member(member)
        for member in members
    ]

    # Mutual funds are a subset of domestic institutional ownership.
    # Keep the MF subcategory separate without adding it to DII again.
    priority = (
        "mutual_fund_pct",
        "fii_pct",
        "dii_pct",
        "promoter_pct",
        "public_pct",
        "non_institutional_pct",
    )

    for category in priority:
        if any(
            member in _CATEGORY_MEMBER_NAMES[category]
            for member in normalized
        ):
            return category

    return None


def _is_percentage_fact(element: ET.Element) -> bool:
    name = _normalise_member(_local_name(element.tag))

    return (
        "shareholding" in name
        and "percentage" in name
        and "totalnumberofshares" in name
    )


def _scale_percentages(
    values: dict[str, float],
) -> dict[str, float]:
    """Normalize historical XBRL encodings to percentage points."""
    promoter = values.get("promoter_pct")
    public = values.get("public_pct")

    anchor_values = [
        value
        for value in (promoter, public)
        if value is not None and math.isfinite(value)
    ]

    anchor = sum(anchor_values)
    scale = 1.0

    # Older filings can encode percentages as percent × 100.
    if anchor > 1000:
        scale = 0.01

    # Newer filings can encode percentages as fractions.
    elif len(anchor_values) == 2 and 0 < anchor < 2:
        scale = 100.0

    result: dict[str, float] = {}

    for key, raw in values.items():
        value = raw * scale

        if math.isfinite(value) and -0.01 <= value <= 100.5:
            result[key] = round(
                max(0.0, min(100.0, value)),
                4,
            )
        else:
            result[key] = float("nan")

    return result


def parse_shareholding_xbrl(
    xml_bytes: bytes,
) -> dict[str, Any]:
    """Extract top-level ownership percentages and MF subcategory."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ShareholdingDataError(
            "The exchange returned an unreadable XBRL filing."
        ) from exc

    contexts: dict[str, list[str]] = {}

    for context in root.iter():
        if _local_name(context.tag).lower() != "context":
            continue

        context_id = context.attrib.get("id")
        if not context_id:
            continue

        members: list[str] = []

        for member in context.iter():
            if (
                _local_name(member.tag).lower() == "explicitmember"
                and member.text
            ):
                members.append(member.text.strip())

        contexts[context_id] = members

    candidates: dict[str, list[tuple[int, float]]] = {}

    for fact in root.iter():
        if not _is_percentage_fact(fact):
            continue

        context_id = fact.attrib.get("contextRef")
        if not context_id:
            continue

        context_members = contexts.get(context_id, [])
        category = _classify_context_members(context_members)

        if category is None:
            continue

        try:
            value = float(
                (fact.text or "").strip().replace(",", "")
            )
        except ValueError:
            continue

        if not math.isfinite(value):
            continue

        # Prefer the least dimensional context for a roll-up.
        candidates.setdefault(category, []).append(
            (len(context_members), value)
        )

    if not candidates:
        raise ShareholdingDataError(
            "No recognised shareholding percentage facts "
            "were found in this filing."
        )

    raw_values: dict[str, float] = {}

    for category, matches in candidates.items():
        best_dimension_count = min(
            item[0] for item in matches
        )

        best_values = [
            value
            for dimensions, value in matches
            if dimensions == best_dimension_count
        ]

        # Multiple same-level share-class facts are additive.
        raw_values[category] = sum(best_values)

    values = _scale_percentages(raw_values)

    promoter = values.get("promoter_pct", float("nan"))
    public = values.get("public_pct", float("nan"))

    total = (
        promoter + public
        if math.isfinite(promoter) and math.isfinite(public)
        else float("nan")
    )

    return {
        **values,
        "promoter_public_total_pct": (
            round(total, 4)
            if math.isfinite(total)
            else float("nan")
        ),
        "quality_warning": (
            "Promoter and public roll-ups do not reconcile "
            "to approximately 100%. Check the source filing."
            if math.isfinite(total)
            and not 98.5 <= total <= 101.5
            else ""
        ),
    }


def fetch_shareholding_history(
    symbol: str,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fetch recent NSE shareholding XBRL filings for an NSE equity.

    Returns one latest filing per reporting period, oldest first,
    with reported ownership percentages and the original XBRL URL.
    """
    ticker = str(symbol or "").strip().upper()

    if ticker.endswith(".NS"):
        ticker = ticker[:-3]

    elif ticker.endswith(".BO"):
        raise ShareholdingDataError(
            "This first release uses NSE-filed equity XBRL. "
            "BSE-only retrieval is planned with the multi-exchange feature."
        )

    if (
        not ticker
        or not ticker.replace("&", "").replace("-", "").isalnum()
    ):
        raise ShareholdingDataError(
            "A valid NSE equity symbol is required."
        )

    if not 1 <= int(limit) <= 20:
        raise ShareholdingDataError(
            "The filing history limit must be between 1 and 20 quarters."
        )

    opener = _open_nse_session()

    query = urlencode({
        "index": "equities",
        "symbol": ticker,
    })

    api_url = f"{NSE_SHAREHOLDING_API}?{query}"

    try:
        raw_payload = _get_bytes(
            opener,
            api_url,
            NSE_SHAREHOLDING_PAGE,
        )

        payload = json.loads(
            raw_payload.decode("utf-8-sig")
        )

    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ShareholdingDataError(
            "NSE returned an invalid shareholding-filings response."
        ) from exc

    filing_rows = _payload_rows(payload)

    normalised = [
        filing
        for index, row in enumerate(filing_rows)
        if (
            filing := _normalise_filing(row, index)
        ) is not None
    ]

    filings = _latest_filing_per_period(normalised)[:int(limit)]

    if not filings:
        raise ShareholdingDataError(
            f"No NSE shareholding XBRL filings were found for {ticker}."
        )

    parsed_rows: list[dict[str, Any]] = []
    filing_errors: list[str] = []

    for filing in reversed(filings):
        try:
            xml_bytes = _get_bytes(
                opener,
                filing["xbrl_url"],
                NSE_SHAREHOLDING_PAGE,
            )

            parsed = parse_shareholding_xbrl(xml_bytes)

        except ShareholdingDataError as exc:
            filing_errors.append(str(exc))
            continue

        parsed_rows.append({
            "symbol": ticker,
            "as_on_date": filing["as_on_date"],
            "submission_date": filing["submission_date"],
            "revision_date": filing["revision_date"],
            "revised": filing["revised"],
            "xbrl_url": filing["xbrl_url"],
            "source_url": NSE_SHAREHOLDING_PAGE,
            **parsed,
        })

    if not parsed_rows:
        detail = (
            filing_errors[0]
            if filing_errors
            else "No filing could be parsed."
        )

        raise ShareholdingDataError(
            f"Shareholding data is unavailable for {ticker}. {detail}"
        )

    return parsed_rows


__all__ = [
    "NSE_SHAREHOLDING_PAGE",
    "ShareholdingDataError",
    "fetch_shareholding_history",
    "parse_shareholding_xbrl",
]
