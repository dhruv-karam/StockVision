"""
STOCKVISION AI — Valuation Engine
=================================

Provides:
    1. EPS-based forward valuation scenarios
    2. Discounted Cash Flow (DCF) valuation
    3. DCF sensitivity analysis
    4. Trade entry, stop-loss and target calculations
    5. Valuation helper functions

Important:
    - This module does not fetch market data.
    - All financial inputs must come from the configured data provider
      or be explicitly supplied by the calling application.
    - Missing financial inputs are not silently replaced with invented data.
    - Valuation outputs are estimates, not investment recommendations.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd


logger = logging.getLogger("stockvision.valuation")


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_GROWTH_RATES = (0.05, 0.10, 0.15, 0.20)
DEFAULT_EXIT_MULTIPLES = (12.0, 15.0, 20.0, 25.0)

DEFAULT_DCF_GROWTH_RATE = 0.08
DEFAULT_DCF_DISCOUNT_RATE = 0.12
DEFAULT_DCF_TERMINAL_GROWTH = 0.04

DEFAULT_FORECAST_YEARS = 5
DEFAULT_MARGIN_OF_SAFETY = 0.20

MIN_DISCOUNT_RATE = 0.001
MAX_TERMINAL_GROWTH = 0.15


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------

def _number(
    value: Any,
    default: Optional[float] = None,
) -> Optional[float]:
    """Convert a value to a finite float."""
    try:
        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except (TypeError, ValueError, OverflowError):
        return default


def _positive(
    value: Any,
    default: Optional[float] = None,
) -> Optional[float]:
    """Return a positive finite float."""
    result = _number(value, default)

    if result is None or result <= 0:
        return default

    return result


def _bounded(
    value: Any,
    lower: float,
    upper: float,
    default: float,
) -> float:
    """Convert and clamp a value into a specified range."""
    result = _number(value, default)

    if result is None:
        return default

    return min(max(result, lower), upper)


def _clean_sequence(
    values: Optional[Iterable[Any]],
    defaults: Sequence[float],
) -> list[float]:
    """Validate a sequence of numeric assumptions."""
    if values is None:
        return list(defaults)

    cleaned: list[float] = []

    try:
        for value in values:
            converted = _number(value)

            if converted is not None:
                cleaned.append(converted)

    except TypeError:
        return list(defaults)

    return cleaned or list(defaults)


def _safe_divide(
    numerator: Optional[float],
    denominator: Optional[float],
) -> Optional[float]:
    """Divide two numeric values safely."""
    if numerator is None or denominator is None:
        return None

    if denominator == 0:
        return None

    result = numerator / denominator

    if not math.isfinite(result):
        return None

    return float(result)


def _round_or_none(
    value: Optional[float],
    digits: int = 2,
) -> Optional[float]:
    """Round a number while preserving missing values."""
    if value is None:
        return None

    if not math.isfinite(value):
        return None

    return round(float(value), digits)


def _validate_years(years: Any) -> int:
    """Validate a forecast horizon."""
    try:
        result = int(years)
    except (TypeError, ValueError):
        result = DEFAULT_FORECAST_YEARS

    return min(max(result, 1), 30)


def _normalise_direction(direction: Any) -> str:
    """Normalise trade direction."""
    value = str(direction or "LONG").strip().upper()

    if value in {"SHORT", "SELL", "BEARISH"}:
        return "SHORT"

    return "LONG"


# ---------------------------------------------------------------------
# EPS MULTIPLE VALUATION
# ---------------------------------------------------------------------

def eps_multiple_scenarios(
    current_price: Optional[float],
    eps: Optional[float] = None,
    growth_rates: Optional[Iterable[float]] = None,
    exit_multiples: Optional[Iterable[float]] = None,
    years: int = DEFAULT_FORECAST_YEARS,
    margin_of_safety: float = DEFAULT_MARGIN_OF_SAFETY,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Calculate future valuation scenarios using projected EPS and exit P/E.

    Parameters
    ----------
    current_price:
        Current market price per share.

    eps:
        Current earnings per share.

    growth_rates:
        EPS growth assumptions expressed as decimals.
        Example: 0.10 means 10% annual EPS growth.

    exit_multiples:
        Future P/E valuation assumptions.

    years:
        Number of years used for the projection.

    margin_of_safety:
        Discount applied to the illustrative future value.
        Example: 0.20 means 20%.

    Returns
    -------
    pandas.DataFrame

    Columns:
        EPS growth
        Projected EPS
        Exit P/E
        Illustrative value
        CAGR
        Margin of safety

    Notes
    -----
    The function calculates a range of scenarios, not a price prediction.
    """
    # Support common alternative parameter names.
    if eps is None:
        eps = kwargs.get("current_eps")

    if current_price is None:
        current_price = kwargs.get("price")

    if growth_rates is None:
        growth_rates = kwargs.get("annual_growth_rates")

    if exit_multiples is None:
        exit_multiples = kwargs.get("pe_multiples")

    price = _positive(current_price)
    earnings = _number(eps)

    forecast_years = _validate_years(years)

    safety_discount = _bounded(
        margin_of_safety,
        0.0,
        0.90,
        DEFAULT_MARGIN_OF_SAFETY,
    )

    growth_values = _clean_sequence(
        growth_rates,
        DEFAULT_GROWTH_RATES,
    )

    multiple_values = _clean_sequence(
        exit_multiples,
        DEFAULT_EXIT_MULTIPLES,
    )

    columns = [
        "EPS growth",
        "Projected EPS",
        "Exit P/E",
        "Illustrative value",
        "CAGR",
        "Margin of safety",
    ]

    if price is None or earnings is None:
        return pd.DataFrame(columns=columns)

    if price <= 0 or earnings == 0:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, float]] = []

    for growth in growth_values:
        if growth <= -1:
            continue

        projected_eps = earnings * ((1.0 + growth) ** forecast_years)

        for multiple in multiple_values:
            if multiple <= 0:
                continue

            projected_value = projected_eps * multiple

            if not math.isfinite(projected_value):
                continue

            discounted_value = projected_value * (1.0 - safety_discount)

            cagr = None

            if projected_value > 0 and price > 0:
                cagr = ((projected_value / price) ** (
                    1.0 / forecast_years
                ) - 1.0) * 100.0

            rows.append({
                "EPS growth": growth * 100.0,
                "Projected EPS": projected_eps,
                "Exit P/E": multiple,
                "Illustrative value": projected_value,
                "CAGR": cagr if cagr is not None else np.nan,
                "Margin of safety": discounted_value,
            })

    result = pd.DataFrame(rows, columns=columns)

    if not result.empty:
        result = result.sort_values(
            ["EPS growth", "Exit P/E"]
        ).reset_index(drop=True)

        numeric_columns = [
            "EPS growth",
            "Projected EPS",
            "Exit P/E",
            "Illustrative value",
            "CAGR",
            "Margin of safety",
        ]

        result[numeric_columns] = result[numeric_columns].round(2)

    return result


# ---------------------------------------------------------------------
# DISCOUNTED CASH FLOW VALUATION
# ---------------------------------------------------------------------

def dcf_value(
    free_cash_flow: Optional[float] = None,
    growth_rate: float = DEFAULT_DCF_GROWTH_RATE,
    discount_rate: float = DEFAULT_DCF_DISCOUNT_RATE,
    terminal_growth_rate: float = DEFAULT_DCF_TERMINAL_GROWTH,
    years: int = DEFAULT_FORECAST_YEARS,
    shares_outstanding: Optional[float] = None,
    net_debt: float = 0.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Calculate an illustrative DCF valuation.

    The model uses a constant annual FCF growth assumption for the explicit
    forecast period, followed by a Gordon Growth terminal value.

    Parameters
    ----------
    free_cash_flow:
        Latest annual free cash flow in the same currency units used by
        net_debt and shares_outstanding.

    growth_rate:
        Annual FCF growth assumption as a decimal.

    discount_rate:
        Required return / discount rate as a decimal.

    terminal_growth_rate:
        Perpetual terminal growth assumption as a decimal.

    years:
        Explicit forecast horizon.

    shares_outstanding:
        Number of shares. Must use units consistent with the cash flow
        and net debt inputs.

    net_debt:
        Total debt less cash. Positive values reduce equity value.
        Negative values increase equity value.

    Returns
    -------
    dict

    If required inputs are absent or assumptions are invalid, the result
    includes available=False and an explanatory message.
    """
    # Accept alternative names used by different data providers.
    if free_cash_flow is None:
        free_cash_flow = kwargs.get("fcf")

    if free_cash_flow is None:
        free_cash_flow = kwargs.get("latest_fcf")

    if shares_outstanding is None:
        shares_outstanding = kwargs.get("shares")

    if "net_debt" not in kwargs:
        debt = _number(kwargs.get("total_debt"), 0.0) or 0.0
        cash = _number(kwargs.get("cash"), 0.0) or 0.0
        net_debt = debt - cash

    fcf = _number(free_cash_flow)
    share_count = _positive(shares_outstanding)

    growth = _number(growth_rate)
    discount = _number(discount_rate)
    terminal_growth = _number(terminal_growth_rate)

    forecast_years = _validate_years(years)

    result: dict[str, Any] = {
        "available": False,
        "message": "",
        "free_cash_flow": fcf,
        "growth_rate": growth,
        "discount_rate": discount,
        "terminal_growth_rate": terminal_growth,
        "years": forecast_years,
        "shares_outstanding": share_count,
        "net_debt": _number(net_debt, 0.0),
        "projected_cash_flows": [],
        "present_values": [],
        "present_value_of_forecast": None,
        "terminal_value": None,
        "present_value_of_terminal": None,
        "enterprise_value": None,
        "equity_value": None,
        "value_per_share": None,
        "implied_value_per_share": None,
    }

    if fcf is None:
        result["message"] = "Free cash flow is unavailable."
        return result

    if fcf <= 0:
        result["message"] = (
            "DCF valuation is unavailable for zero or negative free cash flow."
        )
        return result

    if growth is None or discount is None or terminal_growth is None:
        result["message"] = "One or more DCF assumptions are invalid."
        return result

    if discount <= 0:
        result["message"] = "Discount rate must be greater than zero."
        return result

    if terminal_growth >= discount:
        result["message"] = (
            "Terminal growth must be lower than the discount rate."
        )
        return result

    if terminal_growth > MAX_TERMINAL_GROWTH:
        result["message"] = (
            "Terminal growth assumption is unusually high. "
            "Review the assumption before using this valuation."
        )
        return result

    if growth <= -1:
        result["message"] = "FCF growth assumption must be above -100%."
        return result

    if not math.isfinite(float(net_debt)):
        result["message"] = "Net debt input is invalid."
        return result

    projected_cash_flows: list[float] = []
    present_values: list[float] = []

    for year in range(1, forecast_years + 1):
        projected_fcf = fcf * ((1.0 + growth) ** year)
        present_value = projected_fcf / ((1.0 + discount) ** year)

        if not math.isfinite(projected_fcf):
            result["message"] = "Projected cash flow calculation overflowed."
            return result

        if not math.isfinite(present_value):
            result["message"] = "Present value calculation failed."
            return result

        projected_cash_flows.append(projected_fcf)
        present_values.append(present_value)

    present_value_forecast = float(sum(present_values))

    final_fcf = projected_cash_flows[-1]
    terminal_fcf = final_fcf * (1.0 + terminal_growth)

    terminal_value = terminal_fcf / (discount - terminal_growth)

    present_value_terminal = terminal_value / (
        (1.0 + discount) ** forecast_years
    )

    enterprise_value = present_value_forecast + present_value_terminal

    debt_value = _number(net_debt, 0.0) or 0.0
    equity_value = enterprise_value - debt_value

    value_per_share = None

    if share_count is not None:
        value_per_share = equity_value / share_count

    result.update({
        "available": True,
        "message": "DCF calculation completed.",
        "projected_cash_flows": projected_cash_flows,
        "present_values": present_values,
        "present_value_of_forecast": present_value_forecast,
        "terminal_value": terminal_value,
        "present_value_of_terminal": present_value_terminal,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "value_per_share": value_per_share,
        "implied_value_per_share": value_per_share,
    })

    return result


# ---------------------------------------------------------------------
# DCF SENSITIVITY ANALYSIS
# ---------------------------------------------------------------------

def dcf_sensitivity(
    free_cash_flow: Optional[float] = None,
    growth_rates: Optional[Iterable[float]] = None,
    discount_rates: Optional[Iterable[float]] = None,
    terminal_growth_rate: float = DEFAULT_DCF_TERMINAL_GROWTH,
    years: int = DEFAULT_FORECAST_YEARS,
    shares_outstanding: Optional[float] = None,
    net_debt: float = 0.0,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Generate DCF valuation sensitivity across growth and discount rates.

    Rows represent discount-rate assumptions.
    Columns represent FCF growth assumptions.

    When shares_outstanding is provided, values are per-share estimates.
    Otherwise, values are equity-value estimates.

    Invalid combinations are represented as NaN instead of being fabricated.
    """
    if free_cash_flow is None:
        free_cash_flow = kwargs.get("fcf")

    if shares_outstanding is None:
        shares_outstanding = kwargs.get("shares")

    fcf = _number(free_cash_flow)
    share_count = _positive(shares_outstanding)

    growth_values = _clean_sequence(
        growth_rates,
        (0.04, 0.06, 0.08, 0.10, 0.12),
    )

    discount_values = _clean_sequence(
        discount_rates,
        (0.09, 0.10, 0.11, 0.12, 0.13, 0.14),
    )

    terminal_growth = _number(terminal_growth_rate)
    forecast_years = _validate_years(years)
    net_debt_value = _number(net_debt, 0.0) or 0.0

    if fcf is None or fcf <= 0:
        return pd.DataFrame(
            index=pd.Index([], name="Discount rate")
        )

    if terminal_growth is None:
        return pd.DataFrame(
            index=pd.Index([], name="Discount rate")
        )

    if not growth_values or not discount_values:
        return pd.DataFrame(
            index=pd.Index([], name="Discount rate")
        )

    rows: list[dict[str, float]] = []

    for discount in discount_values:
        row: dict[str, float] = {
            "Discount rate": discount * 100.0
        }

        for growth in growth_values:
            column_name = f"{growth * 100.0:.1f}% growth"

            if discount <= 0 or discount <= terminal_growth:
                row[column_name] = np.nan
                continue

            if growth <= -1:
                row[column_name] = np.nan
                continue

            projected_cash_flows = [
                fcf * ((1.0 + growth) ** year)
                for year in range(1, forecast_years + 1)
            ]

            present_value_forecast = sum(
                cash_flow / ((1.0 + discount) ** year)
                for year, cash_flow in enumerate(
                    projected_cash_flows,
                    start=1,
                )
            )

            terminal_fcf = (
                projected_cash_flows[-1] * (1.0 + terminal_growth)
            )

            terminal_value = terminal_fcf / (
                discount - terminal_growth
            )

            present_value_terminal = terminal_value / (
                (1.0 + discount) ** forecast_years
            )

            enterprise_value = (
                present_value_forecast + present_value_terminal
            )

            equity_value = enterprise_value - net_debt_value

            if share_count is not None:
                valuation = equity_value / share_count
            else:
                valuation = equity_value

            row[column_name] = (
                valuation if math.isfinite(valuation) else np.nan
            )

        rows.append(row)

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.set_index("Discount rate")
        result.index.name = "Discount rate"

        result = result.round(2)

    return result


# ---------------------------------------------------------------------
# TRADE LEVEL CALCULATIONS
# ---------------------------------------------------------------------

def trade_levels(
    entry_price: Optional[float],
    atr: Optional[float] = None,
    risk_reward: float = 2.0,
    direction: str = "LONG",
    stop_atr_multiple: float = 2.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Calculate illustrative entry, stop-loss and target levels using ATR.

    Parameters
    ----------
    entry_price:
        Proposed entry price.

    atr:
        Average True Range. Must be in the same units as entry_price.

    risk_reward:
        Desired reward-to-risk ratio.

    direction:
        LONG or SHORT.

    stop_atr_multiple:
        Number of ATR units used to determine stop distance.

    Returns
    -------
    dict
        Contains entry, stop_loss, target, risk_per_share,
        reward_per_share and risk_reward.

    Notes
    -----
    This function calculates price levels only. It does not place orders,
    account for brokerage, taxes, slippage or liquidity.
    """
    if atr is None:
        atr = kwargs.get("average_true_range")

    if atr is None:
        atr = kwargs.get("ATR")

    if entry_price is None:
        entry_price = kwargs.get("price")

    entry = _positive(entry_price)
    atr_value = _positive(atr)

    rr = _positive(risk_reward, 2.0)
    atr_multiple = _positive(stop_atr_multiple, 2.0)

    trade_direction = _normalise_direction(direction)

    result: dict[str, Any] = {
        "available": False,
        "message": "",
        "direction": trade_direction,
        "entry": entry,
        "entry_price": entry,
        "stop_loss": None,
        "target": None,
        "target_price": None,
        "risk_per_share": None,
        "reward_per_share": None,
        "risk_percent": None,
        "reward_percent": None,
        "risk_reward": rr,
        "stop_distance": None,
    }

    if entry is None:
        result["message"] = "A valid entry price is required."
        return result

    if atr_value is None:
        result["message"] = "A valid ATR value is required."
        return result

    if rr is None or rr <= 0:
        result["message"] = "Risk-reward ratio must be positive."
        return result

    if atr_multiple is None or atr_multiple <= 0:
        result["message"] = "ATR stop multiplier must be positive."
        return result

    distance = atr_value * atr_multiple

    if distance >= entry and trade_direction == "LONG":
        result["message"] = (
            "Stop distance is greater than or equal to entry price. "
            "Review ATR and stop assumptions."
        )
        return result

    if trade_direction == "LONG":
        stop_loss = entry - distance
        target = entry + (distance * rr)
    else:
        stop_loss = entry + distance
        target = entry - (distance * rr)

    risk_percent = (distance / entry) * 100.0

    reward_distance = distance * rr
    reward_percent = (reward_distance / entry) * 100.0

    result.update({
        "available": True,
        "message": "Trade levels calculated.",
        "stop_loss": stop_loss,
        "target": target,
        "target_price": target,
        "risk_per_share": distance,
        "reward_per_share": reward_distance,
        "risk_percent": risk_percent,
        "reward_percent": reward_percent,
        "stop_distance": distance,
    })

    return result


# ---------------------------------------------------------------------
# VALUATION COMPARISON HELPERS
# ---------------------------------------------------------------------

def valuation_difference(
    market_price: Optional[float],
    intrinsic_value: Optional[float],
) -> dict[str, Any]:
    """
    Compare a market price with an estimated intrinsic value.

    This is a mathematical comparison, not a buy/sell recommendation.
    """
    price = _positive(market_price)
    value = _number(intrinsic_value)

    result = {
        "available": False,
        "market_price": price,
        "intrinsic_value": value,
        "difference": None,
        "upside_percent": None,
        "downside_percent": None,
        "message": "",
    }

    if price is None or value is None:
        result["message"] = "Market price or intrinsic value is unavailable."
        return result

    if price <= 0:
        result["message"] = "Market price must be positive."
        return result

    difference = value - price
    percentage = (difference / price) * 100.0

    result.update({
        "available": True,
        "difference": difference,
        "upside_percent": percentage if percentage >= 0 else None,
        "downside_percent": abs(percentage) if percentage < 0 else None,
        "message": "Comparison calculated.",
    })

    return result


def margin_of_safety(
    market_price: Optional[float],
    intrinsic_value: Optional[float],
) -> Optional[float]:
    """
    Calculate margin of safety relative to intrinsic value.

    Formula:
        (Intrinsic Value - Market Price) / Intrinsic Value

    Returns a percentage, or None when inputs are invalid.
    """
    price = _positive(market_price)
    value = _positive(intrinsic_value)

    if price is None or value is None:
        return None

    return ((value - price) / value) * 100.0


def implied_pe(
    market_price: Optional[float],
    earnings_per_share: Optional[float],
) -> Optional[float]:
    """Calculate the P/E ratio from price and EPS."""
    price = _positive(market_price)
    earnings = _number(earnings_per_share)

    if price is None or earnings is None or earnings <= 0:
        return None

    return price / earnings


def implied_earnings_yield(
    market_price: Optional[float],
    earnings_per_share: Optional[float],
) -> Optional[float]:
    """Calculate earnings yield as a percentage."""
    pe = implied_pe(market_price, earnings_per_share)

    if pe is None or pe == 0:
        return None

    return (1.0 / pe) * 100.0


# ---------------------------------------------------------------------
# VALUATION SUMMARY
# ---------------------------------------------------------------------

def valuation_summary(
    market_price: Optional[float],
    eps: Optional[float] = None,
    dcf_per_share: Optional[float] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Create a compact valuation summary.

    Inputs are optional so that missing metrics remain explicitly missing.
    """
    if market_price is None:
        market_price = kwargs.get("current_price")

    if eps is None:
        eps = kwargs.get("earnings_per_share")

    if dcf_per_share is None:
        dcf_per_share = kwargs.get("intrinsic_value")

    price = _positive(market_price)
    earnings = _number(eps)
    dcf_value_per_share = _number(dcf_per_share)

    pe = implied_pe(price, earnings)
    earnings_yield = implied_earnings_yield(price, earnings)

    comparison = valuation_difference(
        price,
        dcf_value_per_share,
    )

    return {
        "available": price is not None,
        "market_price": price,
        "eps": earnings,
        "pe_ratio": pe,
        "earnings_yield_percent": earnings_yield,
        "dcf_value_per_share": dcf_value_per_share,
        "dcf_upside_percent": comparison.get("upside_percent"),
        "dcf_downside_percent": comparison.get("downside_percent"),
        "margin_of_safety_percent": margin_of_safety(
            price,
            dcf_value_per_share,
        ),
        "message": (
            "Valuation summary calculated."
            if price is not None
            else "Market price is unavailable."
        ),
    }


# ---------------------------------------------------------------------
# FORMATTING HELPERS
# ---------------------------------------------------------------------

def format_currency(
    value: Optional[float],
    currency_symbol: str = "₹",
    decimals: int = 2,
) -> str:
    """Format a numeric value as an Indian rupee-style display string."""
    number = _number(value)

    if number is None:
        return "N/A"

    return f"{currency_symbol}{number:,.{decimals}f}"


def format_percentage(
    value: Optional[float],
    decimals: int = 2,
) -> str:
    """Format a numeric percentage."""
    number = _number(value)

    if number is None:
        return "N/A"

    return f"{number:,.{decimals}f}%"


def format_multiple(
    value: Optional[float],
    decimals: int = 2,
) -> str:
    """Format a valuation multiple."""
    number = _number(value)

    if number is None:
        return "N/A"

    return f"{number:,.{decimals}f}x"


# ---------------------------------------------------------------------
# MODULE SELF-CHECK
# ---------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("STOCKVISION AI — Valuation Engine")
    print("---------------------------------")

    scenarios = eps_multiple_scenarios(
        current_price=1000,
        eps=50,
        growth_rates=[0.08, 0.12, 0.16],
        exit_multiples=[15, 20, 25],
        years=5,
    )

    print("\nEPS valuation scenarios:")
    print(scenarios.to_string(index=False))

    dcf = dcf_value(
        free_cash_flow=100000000,
        growth_rate=0.08,
        discount_rate=0.12,
        terminal_growth_rate=0.04,
        years=5,
        shares_outstanding=10000000,
        net_debt=20000000,
    )

    print("\nDCF valuation:")
    for key, value in dcf.items():
        print(f"{key}: {value}")

    sensitivity = dcf_sensitivity(
        free_cash_flow=100000000,
        growth_rates=[0.06, 0.08, 0.10],
        discount_rates=[0.10, 0.12, 0.14],
        terminal_growth_rate=0.04,
        years=5,
        shares_outstanding=10000000,
        net_debt=20000000,
    )

    print("\nDCF sensitivity:")
    print(sensitivity)

    levels = trade_levels(
        entry_price=1000,
        atr=20,
        risk_reward=2,
        direction="LONG",
        stop_atr_multiple=2,
    )

    print("\nTrade levels:")
    for key, value in levels.items():
        print(f"{key}: {value}")
