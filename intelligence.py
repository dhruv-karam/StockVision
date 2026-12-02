"""
STOCKVISION AI — Market Intelligence Engine
============================================

Responsibilities
----------------
1. Retrieve Indian-market and company news using Google News RSS.
2. Parse and normalize news articles.
3. Perform transparent keyword-based sentiment classification.
4. Rank a stock universe using market-price and volume data.
5. Calculate momentum, trend, volume, volatility and breakout scores.
6. Return scanner results in a consistent Pandas DataFrame.

Data integrity
--------------
- News is retrieved from an external RSS source.
- Market prices are retrieved through market_data.py.
- Missing observations remain missing.
- No artificial stock prices, headlines or returns are generated.
- Sentiment is a simple lexical indicator, not a trained language model.
- Scanner scores are heuristic rankings, not probabilities of returns.
"""

from __future__ import annotations

import html
import logging
import math
import re
import time

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Iterable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from market_data import history, normalize_symbol


logger = logging.getLogger("stockvision.intelligence")


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

NEWS_RSS_ENDPOINT = "https://news.google.com/rss/search"

NEWS_LANGUAGE = "en-IN"
NEWS_REGION = "IN"
NEWS_EDITION = "IN:en"

NEWS_TIMEOUT_SECONDS = 12
NEWS_MAX_LIMIT = 50

DEFAULT_NEWS_QUERY = "Indian stock market NSE"

DEFAULT_SCANNER_WEIGHTS = {
    "momentum": 0.30,
    "trend": 0.30,
    "volume": 0.15,
    "volatility": 0.10,
    "breakout": 0.15,
}

MIN_HISTORY_ROWS = 65

SCANNER_COLUMNS = [
    "symbol",
    "score",
    "rank",
    "price",
    "change_1d",
    "return_5d",
    "return_21d",
    "return_63d",
    "trend",
    "trend_score",
    "momentum_score",
    "volume_score",
    "volatility_score",
    "breakout_score",
    "rsi",
    "relative_volume",
    "volatility_annualized",
    "max_drawdown",
    "breakout",
    "signal",
    "data_points",
    "data_status",
]


# ---------------------------------------------------------------------
# Sentiment vocabulary
# ---------------------------------------------------------------------

POSITIVE_TERMS = {
    "beat",
    "beats",
    "bullish",
    "buyback",
    "growth",
    "grew",
    "gain",
    "gains",
    "higher",
    "improved",
    "improvement",
    "increase",
    "increased",
    "increasing",
    "innovation",
    "investment",
    "launch",
    "launched",
    "leadership",
    "margin expansion",
    "outperform",
    "outperformed",
    "partnership",
    "positive",
    "profit",
    "profitable",
    "profits",
    "record",
    "recovery",
    "rise",
    "rises",
    "rising",
    "strong",
    "surge",
    "surged",
    "upgrade",
    "upgraded",
    "upside",
    "winner",
    "wins",
    "approval",
    "approved",
    "dividend",
    "expansion",
    "expands",
    "orders",
    "contract win",
    "order win",
    "acquisition",
    "acquires",
}

NEGATIVE_TERMS = {
    "bankruptcy",
    "bearish",
    "below expectations",
    "breach",
    "crash",
    "decline",
    "declined",
    "decrease",
    "decreased",
    "downgrade",
    "downgraded",
    "drop",
    "dropped",
    "fall",
    "falls",
    "falling",
    "fraud",
    "investigation",
    "lawsuit",
    "loss",
    "losses",
    "lower",
    "miss",
    "missed",
    "negative",
    "penalty",
    "probe",
    "recall",
    "regulatory action",
    "resignation",
    "risk",
    "scam",
    "selloff",
    "slump",
    "slumped",
    "weak",
    "weaker",
    "warning",
    "writedown",
    "debt default",
    "default",
    "delay",
    "delayed",
    "fine",
    "fined",
    "fraudulent",
    "underperform",
    "underperformed",
    "downtime",
    "shutdown",
}


# ---------------------------------------------------------------------
# HTML and text helpers
# ---------------------------------------------------------------------

class _TextExtractor(HTMLParser):
    """Extract readable text from an HTML fragment."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self.parts.append(data)

    def get_text(self) -> str:
        return " ".join(self.parts)


def strip_html(value: Any) -> str:
    """Remove HTML markup and normalize whitespace."""
    if value is None:
        return ""

    raw = html.unescape(str(value))

    parser = _TextExtractor()

    try:
        parser.feed(raw)
        text = parser.get_text()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw)

    return re.sub(r"\s+", " ", text).strip()


def normalize_text(value: Any) -> str:
    """Normalize text for keyword analysis."""
    text = strip_html(value).lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _safe_string(value: Any, default: str = "") -> str:
    if value is None:
        return default

    try:
        result = str(value).strip()
    except Exception:
        return default

    return result or default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(
    value: Any,
    default: Optional[float] = None,
) -> Optional[float]:
    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except (TypeError, ValueError, OverflowError):
        pass

    return default


# ---------------------------------------------------------------------
# News sentiment
# ---------------------------------------------------------------------

def analyse_sentiment(
    title: str,
    description: str = "",
) -> dict[str, Any]:
    """
    Classify a news item using a transparent keyword approach.

    Returns:
        label:
            Positive, Negative or Neutral.

        positive_terms:
            Matched positive keywords.

        negative_terms:
            Matched negative keywords.

        sentiment_score:
            Positive matches minus negative matches.

    Limitations:
        Keyword analysis does not understand context, sarcasm,
        negation or complex financial language.
    """
    text = normalize_text(f"{title} {description}")

    if not text:
        return {
            "label": "Neutral",
            "positive_terms": [],
            "negative_terms": [],
            "positive_score": 0,
            "negative_score": 0,
            "sentiment_score": 0,
        }

    positive_matches: list[str] = []
    negative_matches: list[str] = []

    for term in sorted(POSITIVE_TERMS):
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"

        if re.search(pattern, text):
            positive_matches.append(term)

    for term in sorted(NEGATIVE_TERMS):
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"

        if re.search(pattern, text):
            negative_matches.append(term)

    positive_score = len(positive_matches)
    negative_score = len(negative_matches)

    sentiment_score = positive_score - negative_score

    if sentiment_score > 0:
        label = "Positive"
    elif sentiment_score < 0:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "label": label,
        "positive_terms": positive_matches,
        "negative_terms": negative_matches,
        "positive_score": positive_score,
        "negative_score": negative_score,
        "sentiment_score": sentiment_score,
    }


# ---------------------------------------------------------------------
# News date parsing
# ---------------------------------------------------------------------

def _parse_news_date(value: Any) -> Optional[datetime]:
    """Parse an RSS publication date into UTC."""
    if value is None:
        return None

    raw = str(value).strip()

    if not raw:
        return None

    try:
        parsed = parsedate_to_datetime(raw)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (TypeError, ValueError, OverflowError):
        pass

    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------------------
# RSS parsing
# ---------------------------------------------------------------------

def _element_text(
    element: Optional[ET.Element],
    tag: str,
) -> str:
    if element is None:
        return ""

    child = element.find(tag)

    if child is None or child.text is None:
        return ""

    return child.text.strip()


def _parse_rss_item(item: ET.Element) -> Optional[dict[str, Any]]:
    """Convert an RSS item into a normalized news record."""
    title = _element_text(item, "title")
    link = _element_text(item, "link")
    description = _element_text(item, "description")
    source = _element_text(item, "source")
    published_raw = _element_text(item, "pubDate")

    title = strip_html(title)
    description = strip_html(description)
    source = strip_html(source)

    if not title:
        return None

    published_at = _parse_news_date(published_raw)

    if published_at is None:
        published = "Unknown"
        published_iso = None
    else:
        published = published_at.strftime("%Y-%m-%d %H:%M UTC")
        published_iso = published_at.isoformat()

    sentiment = analyse_sentiment(title, description)

    return {
        "title": title,
        "source": source or "Unknown source",
        "published": published,
        "published_iso": published_iso,
        "link": link,
        "description": description,
        "label": sentiment["label"],
        "positive_terms": sentiment["positive_terms"],
        "negative_terms": sentiment["negative_terms"],
        "positive_score": sentiment["positive_score"],
        "negative_score": sentiment["negative_score"],
        "sentiment_score": sentiment["sentiment_score"],
    }


def _deduplicate_news(
    articles: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove duplicate headlines and links."""
    result: list[dict[str, Any]] = []

    seen_titles: set[str] = set()
    seen_links: set[str] = set()

    for article in articles:
        title_key = normalize_text(article.get("title"))
        link_key = _safe_string(article.get("link"))

        if not title_key:
            continue

        if title_key in seen_titles:
            continue

        if link_key and link_key in seen_links:
            continue

        seen_titles.add(title_key)

        if link_key:
            seen_links.add(link_key)

        result.append(article)

    return result


# ---------------------------------------------------------------------
# Public news retrieval function
# ---------------------------------------------------------------------

def fetch_news(
    query: Optional[str] = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """
    Retrieve recent news through Google News RSS.

    Parameters
    ----------
    query:
        Search terms, for example:
            "Reliance Industries NSE"
            "Indian banking sector"
            "Nifty 50 market"

    limit:
        Maximum number of returned articles.

    Returns
    -------
    list[dict]

    Each record contains:
        title
        source
        published
        published_iso
        link
        description
        label
        positive_terms
        negative_terms
        positive_score
        negative_score
        sentiment_score

    An empty list is returned when the news provider is unavailable.
    No placeholder articles are created.
    """
    search_query = _safe_string(query, DEFAULT_NEWS_QUERY)

    article_limit = _safe_int(limit, 15)
    article_limit = min(max(article_limit, 1), NEWS_MAX_LIMIT)

    params = {
        "q": search_query,
        "hl": NEWS_LANGUAGE,
        "gl": NEWS_REGION,
        "ceid": NEWS_EDITION,
    }

    url = f"{NEWS_RSS_ENDPOINT}?{urlencode(params)}"

    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 "
                "(compatible; STOCKVISION-AI/1.0; "
                "+https://news.google.com)"
            ),
            "Accept": "application/rss+xml, application/xml, text/xml",
        },
        method="GET",
    )

    try:
        with urlopen(
            request,
            timeout=NEWS_TIMEOUT_SECONDS,
        ) as response:
            status_code = getattr(response, "status", 200)

            if status_code != 200:
                logger.warning(
                    "News provider returned HTTP status %s",
                    status_code,
                )
                return []

            raw_data = response.read()

        if not raw_data:
            logger.warning("News provider returned an empty response.")
            return []

        root = ET.fromstring(raw_data)

        channel = root.find("channel")

        if channel is None:
            logger.warning("RSS response did not contain a channel.")
            return []

        articles: list[dict[str, Any]] = []

        for item in channel.findall("item"):
            article = _parse_rss_item(item)

            if article is not None:
                articles.append(article)

        articles = _deduplicate_news(articles)

        # Sort by publication timestamp when available.
        articles.sort(
            key=lambda article: (
                article.get("published_iso") or ""
            ),
            reverse=True,
        )

        return articles[:article_limit]

    except HTTPError as exc:
        logger.warning("News HTTP error: %s", exc.code)
        return []

    except URLError as exc:
        logger.warning("News provider connection error: %s", exc)
        return []

    except ET.ParseError as exc:
        logger.warning("News RSS parsing error: %s", exc)
        return []

    except TimeoutError:
        logger.warning("News provider request timed out.")
        return []

    except Exception:
        logger.exception("Unexpected error retrieving news.")
        return []


# ---------------------------------------------------------------------
# Scanner numeric helpers
# ---------------------------------------------------------------------

def _clip_score(value: Any) -> float:
    """Clamp a score into the 0–100 range."""
    number = _safe_float(value, 50.0)

    if number is None:
        return 50.0

    return float(min(max(number, 0.0), 100.0))


def _return_score(
    percentage_return: Optional[float],
    scale: float = 20.0,
) -> float:
    """
    Convert a percentage return to a smooth 0–100 score.

    This is a ranking transformation, not a probability.
    """
    if percentage_return is None:
        return 50.0

    scaled = math.tanh(percentage_return / scale)

    return _clip_score(50.0 + (50.0 * scaled))


def _calculate_rsi(
    close: pd.Series,
    period: int = 14,
) -> Optional[float]:
    """Calculate the latest RSI value."""
    prices = pd.to_numeric(close, errors="coerce").dropna()

    if len(prices) < period + 2:
        return None

    delta = prices.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    latest_gain = _safe_float(average_gain.iloc[-1])
    latest_loss = _safe_float(average_loss.iloc[-1])

    if latest_gain is None or latest_loss is None:
        return None

    if latest_loss == 0:
        return 100.0 if latest_gain > 0 else 50.0

    relative_strength = latest_gain / latest_loss

    return 100.0 - (100.0 / (1.0 + relative_strength))


def _calculate_returns(
    close: pd.Series,
) -> dict[str, Optional[float]]:
    """Calculate historical percentage returns."""
    prices = pd.to_numeric(close, errors="coerce").dropna()

    result: dict[str, Optional[float]] = {
        "change_1d": None,
        "return_5d": None,
        "return_21d": None,
        "return_63d": None,
    }

    if len(prices) < 2:
        return result

    latest = _safe_float(prices.iloc[-1])

    if latest is None or latest <= 0:
        return result

    lookbacks = {
        "change_1d": 1,
        "return_5d": 5,
        "return_21d": 21,
        "return_63d": 63,
    }

    for name, periods in lookbacks.items():
        if len(prices) <= periods:
            continue

        previous = _safe_float(prices.iloc[-periods - 1])

        if previous is None or previous <= 0:
            continue

        result[name] = ((latest / previous) - 1.0) * 100.0

    return result


def _calculate_annualized_volatility(
    close: pd.Series,
) -> Optional[float]:
    """Calculate annualized historical volatility as a percentage."""
    prices = pd.to_numeric(close, errors="coerce").dropna()

    if len(prices) < 22:
        return None

    returns = prices.pct_change().dropna()

    if len(returns) < 20:
        return None

    daily_volatility = returns.tail(63).std(ddof=1)

    if pd.isna(daily_volatility):
        return None

    return float(daily_volatility * math.sqrt(252) * 100.0)


def _calculate_max_drawdown(
    close: pd.Series,
) -> Optional[float]:
    """Calculate maximum historical drawdown over the available series."""
    prices = pd.to_numeric(close, errors="coerce").dropna()

    if len(prices) < 2:
        return None

    running_peak = prices.cummax()

    drawdown = (prices / running_peak) - 1.0

    if drawdown.empty:
        return None

    return float(drawdown.min() * 100.0)


def _calculate_relative_volume(
    frame: pd.DataFrame,
) -> Optional[float]:
    """Compare latest volume with the preceding 20-session average."""
    if "Volume" not in frame.columns:
        return None

    volume = pd.to_numeric(
        frame["Volume"],
        errors="coerce",
    ).dropna()

    if len(volume) < 6:
        return None

    latest_volume = _safe_float(volume.iloc[-1])

    if latest_volume is None:
        return None

    # Exclude today's observation from the comparison average.
    reference = volume.iloc[-21:-1]

    if reference.empty:
        reference = volume.iloc[:-1].tail(20)

    if reference.empty:
        return None

    average_volume = _safe_float(reference.mean())

    if average_volume is None or average_volume <= 0:
        return None

    return float(latest_volume / average_volume)


# ---------------------------------------------------------------------
# Scanner scoring components
# ---------------------------------------------------------------------

def _momentum_component(
    returns: dict[str, Optional[float]],
) -> float:
    """Combine 5-, 21- and 63-session returns into a momentum score."""
    short_term = _return_score(returns.get("return_5d"))
    medium_term = _return_score(
        returns.get("return_21d"),
        scale=35.0,
    )
    long_term = _return_score(
        returns.get("return_63d"),
        scale=50.0,
    )

    return _clip_score(
        (short_term * 0.20)
        + (medium_term * 0.35)
        + (long_term * 0.45)
    )


def _trend_component(
    price: float,
    sma20: Optional[float],
    sma50: Optional[float],
) -> tuple[float, str]:
    """Assess price versus 20- and 50-session moving averages."""
    if sma20 is None or sma50 is None:
        return 50.0, "Insufficient data"

    score = 50.0

    if price > sma20:
        score += 25.0
    else:
        score -= 25.0

    if sma20 > sma50:
        score += 25.0
    else:
        score -= 25.0

    score = _clip_score(score)

    if price > sma20 and sma20 > sma50:
        trend = "Strong uptrend"
    elif price > sma20:
        trend = "Positive"
    elif price < sma20 and sma20 < sma50:
        trend = "Downtrend"
    else:
        trend = "Mixed"

    return score, trend


def _volume_component(
    relative_volume: Optional[float],
) -> float:
    """Convert relative volume into a 0–100 score."""
    if relative_volume is None:
        return 50.0

    # 1.0x relative volume maps to 50.
    # Higher activity increases the score, with a cap.
    score = 50.0 + (25.0 * (relative_volume - 1.0))

    return _clip_score(score)


def _volatility_component(
    annualized_volatility: Optional[float],
) -> float:
    """
    Convert annualized volatility into a relative stability score.

    Lower historical volatility receives a higher score.
    It does not imply lower future risk.
    """
    if annualized_volatility is None:
        return 50.0

    if annualized_volatility < 0:
        return 50.0

    return _clip_score(
        100.0 - (annualized_volatility * 1.5)
    )


def _breakout_component(
    price: float,
    previous_high: Optional[float],
) -> tuple[float, str]:
    """Score price relative to the previous 20-session high."""
    if previous_high is None or previous_high <= 0:
        return 50.0, "Unavailable"

    if price > previous_high:
        return 100.0, "Breakout"

    distance = ((price / previous_high) - 1.0) * 100.0

    if distance >= -2.0:
        return 75.0, "Near breakout"

    if distance >= -5.0:
        return 60.0, "Approaching high"

    return 35.0, "Below recent high"


def _rsi_component(rsi: Optional[float]) -> float:
    """Create a conservative RSI-based score."""
    if rsi is None:
        return 50.0

    if 50 <= rsi <= 65:
        return 90.0

    if 40 <= rsi < 50:
        return 75.0

    if 65 < rsi <= 70:
        return 75.0

    if 30 <= rsi < 40:
        return 55.0

    if 70 < rsi <= 80:
        return 45.0

    if rsi > 80:
        return 25.0

    return 35.0


# ---------------------------------------------------------------------
# Weight handling
# ---------------------------------------------------------------------

_WEIGHT_ALIASES = {
    "momentum": "momentum",
    "momentum score": "momentum",
    "trend": "trend",
    "trend score": "trend",
    "volume": "volume",
    "volume score": "volume",
    "relative volume": "volume",
    "volatility": "volatility",
    "volatility score": "volatility",
    "stability": "volatility",
    "breakout": "breakout",
    "breakout score": "breakout",
}


def _normalise_weights(
    weights: Optional[dict[str, Any]],
) -> dict[str, float]:
    """
    Normalize caller-supplied scoring weights.

    Accepted input example:
        {
            "Momentum": 30,
            "Trend": 30,
            "Volume": 15,
            "Volatility": 10,
            "Breakout": 15
        }

    Weights are normalized to sum to 1.
    """
    if not isinstance(weights, dict) or not weights:
        return dict(DEFAULT_SCANNER_WEIGHTS)

    cleaned = {
        "momentum": 0.0,
        "trend": 0.0,
        "volume": 0.0,
        "volatility": 0.0,
        "breakout": 0.0,
    }

    for key, value in weights.items():
        normalized_key = re.sub(
            r"\s+",
            " ",
            str(key).strip().lower(),
        )

        component = _WEIGHT_ALIASES.get(normalized_key)

        if component is None:
            continue

        number = _safe_float(value)

        if number is None or number < 0:
            continue

        cleaned[component] += number

    total = sum(cleaned.values())

    if total <= 0:
        return dict(DEFAULT_SCANNER_WEIGHTS)

    return {
        key: value / total
        for key, value in cleaned.items()
    }


# ---------------------------------------------------------------------
# Single-stock scan
# ---------------------------------------------------------------------

def _scan_symbol(
    symbol: str,
    weights: dict[str, float],
) -> Optional[dict[str, Any]]:
    """Calculate scanner metrics for one stock."""
    normalized_symbol = normalize_symbol(symbol)

    if not normalized_symbol:
        return None

    try:
        frame = history(
            normalized_symbol,
            period="1y",
            interval="1d",
        )

        if frame is None or frame.empty:
            logger.info(
                "No market history available for %s",
                normalized_symbol,
            )
            return None

        required_columns = {"Close"}

        if not required_columns.issubset(frame.columns):
            logger.warning(
                "Missing close-price data for %s",
                normalized_symbol,
            )
            return None

        data = frame.copy()

        data["Close"] = pd.to_numeric(
            data["Close"],
            errors="coerce",
        )

        data = data.dropna(subset=["Close"])

        if len(data) < 2:
            return None

        close = data["Close"]

        latest_price = _safe_float(close.iloc[-1])

        if latest_price is None or latest_price <= 0:
            return None

        returns = _calculate_returns(close)

        sma20 = (
            _safe_float(close.tail(20).mean())
            if len(close) >= 20
            else None
        )

        sma50 = (
            _safe_float(close.tail(50).mean())
            if len(close) >= 50
            else None
        )

        trend_score, trend_label = _trend_component(
            latest_price,
            sma20,
            sma50,
        )

        momentum_score = _momentum_component(returns)

        relative_volume = _calculate_relative_volume(data)

        volume_score = _volume_component(relative_volume)

        annualized_volatility = _calculate_annualized_volatility(
            close
        )

        volatility_score = _volatility_component(
            annualized_volatility
        )

        # Exclude the latest session from the reference high.
        if len(close) >= 21:
            previous_high = _safe_float(
                close.iloc[-21:-1].max()
            )
        else:
            previous_high = None

        breakout_score, breakout_label = _breakout_component(
            latest_price,
            previous_high,
        )

        rsi = _calculate_rsi(close)

        rsi_score = _rsi_component(rsi)

        component_scores = {
            "momentum": momentum_score,
            "trend": trend_score,
            "volume": volume_score,
            "volatility": volatility_score,
            "breakout": breakout_score,
        }

        weighted_score = sum(
            component_scores[key] * weights[key]
            for key in component_scores
        )

        # RSI is displayed separately and does not silently alter the
        # user-selected scanner weights.
        weighted_score = _clip_score(weighted_score)

        if weighted_score >= 75:
            signal = "Strong"
        elif weighted_score >= 60:
            signal = "Positive"
        elif weighted_score >= 45:
            signal = "Neutral"
        elif weighted_score >= 30:
            signal = "Weak"
        else:
            signal = "Very weak"

        if (
            trend_label == "Strong uptrend"
            and breakout_label == "Breakout"
        ):
            signal = "Strong breakout"

        max_drawdown = _calculate_max_drawdown(close)

        return {
            "symbol": normalized_symbol,
            "score": round(weighted_score, 2),
            "rank": None,
            "price": round(latest_price, 2),
            "change_1d": _safe_float(returns.get("change_1d")),
            "return_5d": _safe_float(returns.get("return_5d")),
            "return_21d": _safe_float(returns.get("return_21d")),
            "return_63d": _safe_float(returns.get("return_63d")),
            "trend": trend_label,
            "trend_score": round(trend_score, 2),
            "momentum_score": round(momentum_score, 2),
            "volume_score": round(volume_score, 2),
            "volatility_score": round(volatility_score, 2),
            "breakout_score": round(breakout_score, 2),
            "rsi": _safe_float(rsi),
            "relative_volume": _safe_float(relative_volume),
            "volatility_annualized": _safe_float(
                annualized_volatility
            ),
            "max_drawdown": _safe_float(max_drawdown),
            "breakout": breakout_label,
            "signal": signal,
            "data_points": int(len(data)),
            "data_status": "Available",
        }

    except Exception:
        logger.exception(
            "Scanner error for symbol %s",
            normalized_symbol,
        )
        return None


# ---------------------------------------------------------------------
# Public stock scanner
# ---------------------------------------------------------------------

def rank_universe(
    symbols: Iterable[str],
    weights: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Rank stocks using historical market data.

    Parameters
    ----------
    symbols:
        Iterable of NSE symbols.

    weights:
        Optional component weights.

    Example:
        {
            "Momentum": 30,
            "Trend": 30,
            "Volume": 15,
            "Volatility": 10,
            "Breakout": 15
        }

    Returns
    -------
    pandas.DataFrame

    Each row contains scanner measurements and a composite score.

    Important:
        The score is a relative heuristic ranking. It is not:
        - A probability of future returns.
        - A guarantee of outperformance.
        - A personalized buy or sell recommendation.
    """
    if symbols is None:
        return pd.DataFrame(columns=SCANNER_COLUMNS)

    try:
        symbol_list = list(symbols)
    except TypeError:
        return pd.DataFrame(columns=SCANNER_COLUMNS)

    normalized_symbols: list[str] = []
    seen: set[str] = set()

    for symbol in symbol_list:
        normalized = normalize_symbol(symbol)

        if not normalized or normalized in seen:
            continue

        normalized_symbols.append(normalized)
        seen.add(normalized)

    if not normalized_symbols:
        return pd.DataFrame(columns=SCANNER_COLUMNS)

    scoring_weights = _normalise_weights(weights)

    results: list[dict[str, Any]] = []

    for symbol in normalized_symbols:
        result = _scan_symbol(
            symbol,
            scoring_weights,
        )

        if result is not None:
            results.append(result)

    if not results:
        return pd.DataFrame(columns=SCANNER_COLUMNS)

    output = pd.DataFrame(results)

    output = output.sort_values(
        by=["score", "return_21d"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)

    output["rank"] = np.arange(1, len(output) + 1)

    # Keep a stable schema for the application.
    for column in SCANNER_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan

    output = output[SCANNER_COLUMNS]

    numeric_columns = [
        "score",
        "price",
        "change_1d",
        "return_5d",
        "return_21d",
        "return_63d",
        "trend_score",
        "momentum_score",
        "volume_score",
        "volatility_score",
        "breakout_score",
        "rsi",
        "relative_volume",
        "volatility_annualized",
        "max_drawdown",
    ]

    for column in numeric_columns:
        output[column] = pd.to_numeric(
            output[column],
            errors="coerce",
        )

    return output


# ---------------------------------------------------------------------
# Scanner filtering helpers
# ---------------------------------------------------------------------

def filter_scanner_results(
    frame: pd.DataFrame,
    min_score: float = 0.0,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    trend: Optional[str] = None,
    breakout_only: bool = False,
) -> pd.DataFrame:
    """
    Filter an existing scanner DataFrame.

    This function does not retrieve new market data.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=SCANNER_COLUMNS)

    filtered = frame.copy()

    if "score" in filtered.columns:
        filtered = filtered[
            pd.to_numeric(
                filtered["score"],
                errors="coerce",
            ) >= float(min_score)
        ]

    if min_price is not None and "price" in filtered.columns:
        filtered = filtered[
            pd.to_numeric(
                filtered["price"],
                errors="coerce",
            ) >= float(min_price)
        ]

    if max_price is not None and "price" in filtered.columns:
        filtered = filtered[
            pd.to_numeric(
                filtered["price"],
                errors="coerce",
            ) <= float(max_price)
        ]

    if trend and trend != "All" and "trend" in filtered.columns:
        filtered = filtered[
            filtered["trend"].astype(str) == str(trend)
        ]

    if breakout_only and "breakout" in filtered.columns:
        filtered = filtered[
            filtered["breakout"].astype(str) == "Breakout"
        ]

    return filtered.reset_index(drop=True)


# ---------------------------------------------------------------------
# News filtering and aggregation helpers
# ---------------------------------------------------------------------

def filter_news_by_sentiment(
    articles: Iterable[dict[str, Any]],
    sentiment: str = "All",
) -> list[dict[str, Any]]:
    """Filter retrieved news by sentiment label."""
    desired = _safe_string(sentiment, "All").lower()

    if desired == "all":
        return list(articles)

    return [
        article
        for article in articles
        if _safe_string(
            article.get("label"),
            "Neutral",
        ).lower() == desired
    ]


def news_sentiment_summary(
    articles: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize sentiment labels across a news collection."""
    records = list(articles)

    positive = 0
    negative = 0
    neutral = 0

    for article in records:
        label = _safe_string(
            article.get("label"),
            "Neutral",
        ).lower()

        if label == "positive":
            positive += 1
        elif label == "negative":
            negative += 1
        else:
            neutral += 1

    total = len(records)

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "positive_percent": (
            (positive / total) * 100.0 if total else None
        ),
        "negative_percent": (
            (negative / total) * 100.0 if total else None
        ),
        "neutral_percent": (
            (neutral / total) * 100.0 if total else None
        ),
        "net_sentiment": positive - negative,
        "message": (
            "News sentiment summary calculated."
            if total
            else "No news articles available."
        ),
    }


def search_news_for_symbol(
    symbol: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve news for a single normalized stock symbol."""
    normalized = normalize_symbol(symbol)

    if not normalized:
        return []

    query = f"{normalized} NSE India stock"

    return fetch_news(
        query=query,
        limit=limit,
    )


# ---------------------------------------------------------------------
# Module information
# ---------------------------------------------------------------------

def intelligence_status() -> dict[str, Any]:
    """
    Return information about this module's configured sources.

    This reports the configured source, not a guarantee that it is online.
    """
    return {
        "news_provider": "Google News RSS",
        "market_data_module": "market_data.py",
        "sentiment_method": "Keyword-based lexical classification",
        "scanner_method": "Weighted historical market indicators",
        "news_timeout_seconds": NEWS_TIMEOUT_SECONDS,
        "maximum_news_results": NEWS_MAX_LIMIT,
        "default_scanner_weights": dict(DEFAULT_SCANNER_WEIGHTS),
        "synthetic_data_enabled": False,
    }


# ---------------------------------------------------------------------
# Direct execution
# ---------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("STOCKVISION AI — Intelligence Engine")
    print("------------------------------------")

    print("\n1. Sentiment example")

    sentiment = analyse_sentiment(
        "Company reports strong profit growth and announces expansion"
    )

    print(sentiment)

    print("\n2. News retrieval")

    news = fetch_news(
        query="NSE India stock market",
        limit=5,
    )

    if news:
        for index, article in enumerate(news, start=1):
            print(f"\nArticle {index}")
            print("Title:", article["title"])
            print("Source:", article["source"])
            print("Published:", article["published"])
            print("Sentiment:", article["label"])
            print("Link:", article["link"])
    else:
        print("No news results returned by the provider.")

    print("\n3. News sentiment summary")
    print(news_sentiment_summary(news))

    print("\n4. Scanner example")

    demo_symbols = [
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "ICICIBANK.NS",
        "HDFCBANK.NS",
    ]

    scanner = rank_universe(demo_symbols)

    if not scanner.empty:
        print(scanner.to_string(index=False))
    else:
        print("No scanner results. Check market-data availability.")

    print("\nIntelligence engine execution completed.")
