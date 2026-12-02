"""
STOCKVISION AI
Fundamental Analysis Engine

Features:
- Company fundamental snapshots
- Profitability and efficiency ratios
- Valuation ratios
- Balance-sheet strength
- Financial statement growth
- Financial health scoring
- Peer comparison tables
- Ratio explanations
- Data availability checks

Data is sourced from the market-data provider.
Missing values remain unavailable; this module does not
invent financial figures or fill missing fundamentals
with fabricated values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONSTANTS
# ============================================================

RATIO_EXPLANATIONS = {
    "PE": (
        "Price-to-Earnings ratio compares the share price "
        "with earnings per share. A higher value may reflect "
        "higher growth expectations or a more expensive valuation."
    ),
    "PB": (
        "Price-to-Book ratio compares market value with "
        "reported book value. Interpretation varies by industry."
    ),
    "PS": (
        "Price-to-Sales ratio compares market capitalization "
        "with revenue."
    ),
    "PEG": (
        "Price/Earnings-to-Growth compares the PE ratio "
        "with an earnings-growth estimate. Its usefulness "
        "depends on the quality of the growth estimate."
    ),
    "ROE": (
        "Return on Equity measures profit relative to "
        "shareholders' equity."
    ),
    "ROA": (
        "Return on Assets measures profit relative to "
        "total assets."
    ),
    "ROCE": (
        "Return on Capital Employed measures operating "
        "profit relative to capital employed."
    ),
    "DEBT_TO_EQUITY": (
        "Debt-to-Equity compares reported debt with "
        "shareholders' equity."
    ),
    "CURRENT_RATIO": (
        "Current Ratio compares current assets with "
        "current liabilities."
    ),
    "QUICK_RATIO": (
        "Quick Ratio measures short-term liquidity after "
        "excluding less-liquid inventory."
    ),
    "OPERATING_MARGIN": (
        "Operating Margin measures operating profit "
        "as a percentage of revenue."
    ),
    "NET_MARGIN": (
        "Net Profit Margin measures net income "
        "as a percentage of revenue."
    ),
    "GROSS_MARGIN": (
        "Gross Margin measures gross profit "
        "as a percentage of revenue."
    ),
    "DIVIDEND_YIELD": (
        "Dividend Yield compares annual dividend per share "
        "with the current share price."
    ),
    "EV_TO_EBITDA": (
        "Enterprise Value to EBITDA compares enterprise "
        "value with earnings before interest, taxes, "
        "depreciation and amortization."
    ),
    "FREE_CASH_FLOW": (
        "Free Cash Flow is operating cash flow less "
        "capital expenditure."
    ),
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _number(value: Any) -> float:
    """
    Convert a value into a finite float.

    Returns NaN for missing, invalid or infinite values.
    """

    if value is None:
        return np.nan

    try:
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def _first_valid(
    mapping: dict[str, Any],
    keys: list[str],
) -> float:
    """
    Return the first valid value from a mapping.
    """

    for key in keys:

        if key not in mapping:
            continue

        value = _number(
            mapping.get(key)
        )

        if np.isfinite(value):
            return value

    return np.nan


def _safe_divide(
    numerator: Any,
    denominator: Any,
) -> float:
    """
    Divide two values safely.
    """

    n = _number(numerator)
    d = _number(denominator)

    if not np.isfinite(n):
        return np.nan

    if not np.isfinite(d) or d == 0:
        return np.nan

    return n / d


def _percentage(
    numerator: Any,
    denominator: Any,
) -> float:
    """
    Return a percentage ratio.
    """

    value = _safe_divide(
        numerator,
        denominator,
    )

    if not np.isfinite(value):
        return np.nan

    return value * 100


def _clean_mapping(
    mapping: Any,
) -> dict[str, Any]:
    """
    Normalize a provider dictionary.
    """

    if mapping is None:
        return {}

    if isinstance(mapping, dict):
        return mapping.copy()

    return {}


def _latest_statement_value(
    statement: pd.DataFrame | None,
    possible_names: list[str],
) -> float:
    """
    Retrieve the most recent available statement value.

    Provider statement DataFrames commonly have line items
    as rows and reporting periods as columns.
    """

    if statement is None:
        return np.nan

    if not isinstance(statement, pd.DataFrame):
        return np.nan

    if statement.empty:
        return np.nan

    normalized_index = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    matched_index = None

    for candidate in possible_names:

        key = candidate.strip().lower()

        if key in normalized_index:
            matched_index = normalized_index[key]
            break

    if matched_index is None:
        return np.nan

    row = statement.loc[
        matched_index
    ]

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    numeric = pd.to_numeric(
        row,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return np.nan

    return _number(
        numeric.iloc[0]
    )


def _statement_series(
    statement: pd.DataFrame | None,
    possible_names: list[str],
) -> pd.Series:
    """
    Return a statement row as a chronological series.

    Output is sorted by reporting date where possible.
    """

    if statement is None:
        return pd.Series(
            dtype=float
        )

    if not isinstance(statement, pd.DataFrame):
        return pd.Series(
            dtype=float
        )

    if statement.empty:
        return pd.Series(
            dtype=float
        )

    normalized_index = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    matched_index = None

    for candidate in possible_names:

        key = candidate.strip().lower()

        if key in normalized_index:
            matched_index = normalized_index[key]
            break

    if matched_index is None:
        return pd.Series(
            dtype=float
        )

    row = statement.loc[
        matched_index
    ]

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    result = pd.to_numeric(
        row,
        errors="coerce",
    ).dropna()

    if result.empty:
        return result

    try:
        result.index = pd.to_datetime(
            result.index
        )

        result = result.sort_index()

    except (TypeError, ValueError):
        pass

    return result.astype(float)


# ============================================================
# STATEMENT EXTRACTION
# ============================================================

def extract_income_statement(
    income: pd.DataFrame | None,
) -> dict[str, float]:
    """
    Extract important income-statement line items.
    """

    revenue = _latest_statement_value(
        income,
        [
            "Total Revenue",
            "TotalRevenue",
            "Operating Revenue",
            "Revenue",
        ],
    )

    gross_profit = _latest_statement_value(
        income,
        [
            "Gross Profit",
            "GrossProfit",
        ],
    )

    operating_income = _latest_statement_value(
        income,
        [
            "Operating Income",
            "OperatingIncome",
            "EBIT",
        ],
    )

    ebitda = _latest_statement_value(
        income,
        [
            "EBITDA",
            "Normalized EBITDA",
        ],
    )

    net_income = _latest_statement_value(
        income,
        [
            "Net Income",
            "NetIncome",
            "Net Income Common Stockholders",
            "Net Income Continuous Operations",
        ],
    )

    interest_expense = _latest_statement_value(
        income,
        [
            "Interest Expense",
            "InterestExpense",
            "Interest Expense Non Operating",
        ],
    )

    basic_eps = _latest_statement_value(
        income,
        [
            "Basic EPS",
            "BasicEPS",
        ],
    )

    diluted_eps = _latest_statement_value(
        income,
        [
            "Diluted EPS",
            "DilutedEPS",
        ],
    )

    return {
        "revenue": revenue,
        "gross_profit": gross_profit,
        "operating_income": operating_income,
        "ebitda": ebitda,
        "net_income": net_income,
        "interest_expense": interest_expense,
        "basic_eps": basic_eps,
        "diluted_eps": diluted_eps,
    }


def extract_balance_sheet(
    balance: pd.DataFrame | None,
) -> dict[str, float]:
    """
    Extract important balance-sheet line items.
    """

    total_assets = _latest_statement_value(
        balance,
        [
            "Total Assets",
            "TotalAssets",
        ],
    )

    total_liabilities = _latest_statement_value(
        balance,
        [
            "Total Liabilities Net Minority Interest",
            "Total Liabilities",
            "TotalLiabilities",
        ],
    )

    equity = _latest_statement_value(
        balance,
        [
            "Stockholders Equity",
            "Total Stockholder Equity",
            "Total Equity Gross Minority Interest",
            "Common Stock Equity",
        ],
    )

    total_debt = _latest_statement_value(
        balance,
        [
            "Total Debt",
            "TotalDebt",
            "Long Term Debt And Capital Lease Obligation",
        ],
    )

    current_assets = _latest_statement_value(
        balance,
        [
            "Current Assets",
            "Total Current Assets",
        ],
    )

    current_liabilities = _latest_statement_value(
        balance,
        [
            "Current Liabilities",
            "Total Current Liabilities",
        ],
    )

    inventory = _latest_statement_value(
        balance,
        [
            "Inventory",
            "Inventories",
        ],
    )

    cash = _latest_statement_value(
        balance,
        [
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments",
            "Cash",
        ],
    )

    return {
        "total_assets": total_assets,
        "total_liabilities": total_liabilities,
        "equity": equity,
        "total_debt": total_debt,
        "current_assets": current_assets,
        "current_liabilities": current_liabilities,
        "inventory": inventory,
        "cash": cash,
    }


def extract_cash_flow(
    cashflow: pd.DataFrame | None,
) -> dict[str, float]:
    """
    Extract important cash-flow statement line items.
    """

    operating_cash_flow = _latest_statement_value(
        cashflow,
        [
            "Operating Cash Flow",
            "OperatingCashFlow",
            "Cash Flow From Continuing Operating Activities",
        ],
    )

    capital_expenditure = _latest_statement_value(
        cashflow,
        [
            "Capital Expenditure",
            "Capital Expenditures",
            "CapitalExpenditure",
        ],
    )

    free_cash_flow = _latest_statement_value(
        cashflow,
        [
            "Free Cash Flow",
            "FreeCashFlow",
        ],
    )

    dividends_paid = _latest_statement_value(
        cashflow,
        [
            "Cash Dividends Paid",
            "Common Stock Dividend Paid",
            "Dividends Paid",
        ],
    )

    return {
        "operating_cash_flow": operating_cash_flow,
        "capital_expenditure": capital_expenditure,
        "free_cash_flow": free_cash_flow,
        "dividends_paid": dividends_paid,
    }


# ============================================================
# FUNDAMENTAL RATIO CALCULATIONS
# ============================================================

def profitability_ratios(
    income_data: dict[str, float],
    balance_data: dict[str, float],
    info: dict[str, Any],
) -> dict[str, float]:
    """
    Calculate profitability ratios.
    """

    revenue = income_data.get(
        "revenue",
        np.nan,
    )

    gross_profit = income_data.get(
        "gross_profit",
        np.nan,
    )

    operating_income = income_data.get(
        "operating_income",
        np.nan,
    )

    net_income = income_data.get(
        "net_income",
        np.nan,
    )

    total_assets = balance_data.get(
        "total_assets",
        np.nan,
    )

    equity = balance_data.get(
        "equity",
        np.nan,
    )

    gross_margin = _percentage(
        gross_profit,
        revenue,
    )

    operating_margin = _percentage(
        operating_income,
        revenue,
    )

    net_margin = _percentage(
        net_income,
        revenue,
    )

    roe = _percentage(
        net_income,
        equity,
    )

    roa = _percentage(
        net_income,
        total_assets,
    )

    provider_roe = _number(
        info.get("returnOnEquity")
    )

    provider_roa = _number(
        info.get("returnOnAssets")
    )

    provider_operating_margin = _number(
        info.get("operatingMargins")
    )

    provider_profit_margin = _number(
        info.get("profitMargins")
    )

    if not np.isfinite(roe):
        roe = (
            provider_roe * 100
            if np.isfinite(provider_roe)
            else np.nan
        )

    if not np.isfinite(roa):
        roa = (
            provider_roa * 100
            if np.isfinite(provider_roa)
            else np.nan
        )

    if not np.isfinite(operating_margin):
        operating_margin = (
            provider_operating_margin * 100
            if np.isfinite(provider_operating_margin)
            else np.nan
        )

    if not np.isfinite(net_margin):
        net_margin = (
            provider_profit_margin * 100
            if np.isfinite(provider_profit_margin)
            else np.nan
        )

    return {
        "gross_margin": gross_margin,
        "operating_margin": operating_margin,
        "net_margin": net_margin,
        "roe": roe,
        "roa": roa,
    }


def valuation_ratios(
    info: dict[str, Any],
) -> dict[str, float]:
    """
    Extract provider-reported valuation ratios.
    """

    return {
        "pe": _first_valid(
            info,
            [
                "trailingPE",
                "forwardPE",
            ],
        ),

        "forward_pe": _number(
            info.get("forwardPE")
        ),

        "pb": _number(
            info.get("priceToBook")
        ),

        "ps": _number(
            info.get("priceToSalesTrailing12Months")
        ),

        "peg": _number(
            info.get("trailingPegRatio")
        ),

        "ev_to_ebitda": _number(
            info.get("enterpriseToEbitda")
        ),

        "enterprise_value": _number(
            info.get("enterpriseValue")
        ),

        "market_cap": _number(
            info.get("marketCap")
        ),

        "dividend_yield": _number(
            info.get("dividendYield")
        ),

        "book_value": _number(
            info.get("bookValue")
        ),

        "eps": _first_valid(
            info,
            [
                "trailingEps",
                "forwardEps",
            ],
        ),
    }


def balance_sheet_ratios(
    balance_data: dict[str, float],
    income_data: dict[str, float],
    info: dict[str, Any],
) -> dict[str, float]:
    """
    Calculate leverage and liquidity ratios.
    """

    debt = balance_data.get(
        "total_debt",
        np.nan,
    )

    equity = balance_data.get(
        "equity",
        np.nan,
    )

    current_assets = balance_data.get(
        "current_assets",
        np.nan,
    )

    current_liabilities = balance_data.get(
        "current_liabilities",
        np.nan,
    )

    inventory = balance_data.get(
        "inventory",
        np.nan,
    )

    cash = balance_data.get(
        "cash",
        np.nan,
    )

    interest_expense = income_data.get(
        "interest_expense",
        np.nan,
    )

    operating_income = income_data.get(
        "operating_income",
        np.nan,
    )

    debt_to_equity = _safe_divide(
        debt,
        equity,
    )

    current_ratio = _safe_divide(
        current_assets,
        current_liabilities,
    )

    quick_assets = (
        current_assets - inventory
        if np.isfinite(current_assets)
        and np.isfinite(inventory)
        else np.nan
    )

    quick_ratio = _safe_divide(
        quick_assets,
        current_liabilities,
    )

    cash_ratio = _safe_divide(
        cash,
        current_liabilities,
    )

    interest_coverage = _safe_divide(
        operating_income,
        abs(interest_expense)
        if np.isfinite(interest_expense)
        else np.nan,
    )

    provider_debt_to_equity = _number(
        info.get("debtToEquity")
    )

    # Some providers report debt-to-equity as a percentage.
    if not np.isfinite(debt_to_equity):
        debt_to_equity = (
            provider_debt_to_equity / 100
            if np.isfinite(provider_debt_to_equity)
            else np.nan
        )

    return {
        "debt_to_equity": debt_to_equity,
        "current_ratio": current_ratio,
        "quick_ratio": quick_ratio,
        "cash_ratio": cash_ratio,
        "interest_coverage": interest_coverage,
    }


def cash_flow_ratios(
    cashflow_data: dict[str, float],
    income_data: dict[str, float],
) -> dict[str, float]:
    """
    Calculate cash-flow measures.
    """

    operating_cash_flow = cashflow_data.get(
        "operating_cash_flow",
        np.nan,
    )

    capex = cashflow_data.get(
        "capital_expenditure",
        np.nan,
    )

    free_cash_flow = cashflow_data.get(
        "free_cash_flow",
        np.nan,
    )

    revenue = income_data.get(
        "revenue",
        np.nan,
    )

    if (
        not np.isfinite(free_cash_flow)
        and np.isfinite(operating_cash_flow)
        and np.isfinite(capex)
    ):
        free_cash_flow = (
            operating_cash_flow - abs(capex)
        )

    fcf_margin = _percentage(
        free_cash_flow,
        revenue,
    )

    operating_cash_flow_margin = _percentage(
        operating_cash_flow,
        revenue,
    )

    return {
        "operating_cash_flow": operating_cash_flow,
        "capital_expenditure": capex,
        "free_cash_flow": free_cash_flow,
        "fcf_margin": fcf_margin,
        "operating_cash_flow_margin": (
            operating_cash_flow_margin
        ),
    }


# ============================================================
# FINANCIAL HEALTH SCORING
# ============================================================

def financial_health_score(
    fundamentals: dict[str, Any],
) -> dict[str, Any]:
    """
    Calculate a transparent rule-based financial-health score.

    Each available check contributes equally.

    The score is not a credit rating, investment recommendation,
    or prediction of future returns.

    Checks:
        Positive ROE
        Positive ROA
        Positive operating margin
        Positive net margin
        Debt-to-equity below 1
        Current ratio above 1
        Positive free cash flow
        Positive operating cash flow
    """

    if not isinstance(fundamentals, dict):
        fundamentals = {}

    checks = {
        "Positive ROE": (
            _number(
                fundamentals.get("roe")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("roe"))
            )
            else None
        ),

        "Positive ROA": (
            _number(
                fundamentals.get("roa")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("roa"))
            )
            else None
        ),

        "Positive operating margin": (
            _number(
                fundamentals.get("operating_margin")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("operating_margin"))
            )
            else None
        ),

        "Positive net margin": (
            _number(
                fundamentals.get("net_margin")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("net_margin"))
            )
            else None
        ),

        "Debt-to-equity below 1": (
            _number(
                fundamentals.get("debt_to_equity")
            ) < 1
            if np.isfinite(
                _number(fundamentals.get("debt_to_equity"))
            )
            else None
        ),

        "Current ratio above 1": (
            _number(
                fundamentals.get("current_ratio")
            ) > 1
            if np.isfinite(
                _number(fundamentals.get("current_ratio"))
            )
            else None
        ),

        "Positive free cash flow": (
            _number(
                fundamentals.get("free_cash_flow")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("free_cash_flow"))
            )
            else None
        ),

        "Positive operating cash flow": (
            _number(
                fundamentals.get("operating_cash_flow")
            ) > 0
            if np.isfinite(
                _number(fundamentals.get("operating_cash_flow"))
            )
            else None
        ),
    }

    available = {
        key: value
        for key, value in checks.items()
        if value is not None
    }

    passed = {
        key: value
        for key, value in available.items()
        if value
    }

    available_count = len(
        available
    )

    passed_count = len(
        passed
    )

    score = (
        passed_count / available_count * 100
        if available_count
        else np.nan
    )

    if not available_count:
        category = "Insufficient data"

    elif score >= 80:
        category = "Strong"

    elif score >= 60:
        category = "Healthy"

    elif score >= 40:
        category = "Mixed"

    else:
        category = "Weak"

    return {
        "score": score,
        "category": category,
        "passed_checks": passed_count,
        "available_checks": available_count,
        "checks": checks,
        "passed": list(passed.keys()),
        "failed": [
            key
            for key, value in available.items()
            if not value
        ],
    }


# ============================================================
# GROWTH ANALYSIS
# ============================================================

def calculate_growth(
    series: pd.Series,
) -> dict[str, float]:
    """
    Calculate growth from a chronological financial series.

    Uses the most recent observation and the previous
    available observations.
    """

    if series is None or len(series) < 2:
        return {
            "latest": np.nan,
            "previous": np.nan,
            "growth": np.nan,
        }

    clean = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(clean) < 2:
        return {
            "latest": np.nan,
            "previous": np.nan,
            "growth": np.nan,
        }

    latest = _number(
        clean.iloc[-1]
    )

    previous = _number(
        clean.iloc[-2]
    )

    growth = _percentage(
        latest - previous,
        abs(previous),
    )

    return {
        "latest": latest,
        "previous": previous,
        "growth": growth,
    }


def statement_growth(
    statements: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """
    Calculate revenue, earnings and cash-flow growth.

    The statement columns are interpreted as reporting periods.
    """

    if not isinstance(statements, dict):
        statements = {}

    income = statements.get(
        "income"
    )

    cashflow = statements.get(
        "cashflow"
    )

    revenue_series = _statement_series(
        income,
        [
            "Total Revenue",
            "TotalRevenue",
            "Operating Revenue",
            "Revenue",
        ],
    )

    net_income_series = _statement_series(
        income,
        [
            "Net Income",
            "NetIncome",
            "Net Income Common Stockholders",
            "Net Income Continuous Operations",
        ],
    )

    operating_income_series = _statement_series(
        income,
        [
            "Operating Income",
            "OperatingIncome",
            "EBIT",
        ],
    )

    cashflow_series = _statement_series(
        cashflow,
        [
            "Operating Cash Flow",
            "OperatingCashFlow",
            "Cash Flow From Continuing Operating Activities",
        ],
    )

    revenue_growth = calculate_growth(
        revenue_series
    )

    earnings_growth = calculate_growth(
        net_income_series
    )

    operating_income_growth = calculate_growth(
        operating_income_series
    )

    cashflow_growth = calculate_growth(
        cashflow_series
    )

    return {
        "revenue": revenue_growth,
        "net_income": earnings_growth,
        "operating_income": operating_income_growth,
        "operating_cash_flow": cashflow_growth,
    }


# ============================================================
# FUNDAMENTAL SNAPSHOT
# ============================================================

def fundamentals_snapshot(
    info: dict[str, Any] | None,
    statements: dict[str, pd.DataFrame] | None,
) -> dict[str, Any]:
    """
    Build a unified fundamental-analysis snapshot.

    Expected input:
        info: company information dictionary
        statements: dictionary with income, balance and cashflow

    Missing information is represented as NaN.
    """

    company = _clean_mapping(
        info
    )

    statement_data = (
        statements
        if isinstance(statements, dict)
        else {}
    )

    income_frame = statement_data.get(
        "income"
    )

    balance_frame = statement_data.get(
        "balance"
    )

    cashflow_frame = statement_data.get(
        "cashflow"
    )

    income = extract_income_statement(
        income_frame
    )

    balance = extract_balance_sheet(
        balance_frame
    )

    cashflow = extract_cash_flow(
        cashflow_frame
    )

    profitability = profitability_ratios(
        income,
        balance,
        company,
    )

    valuation = valuation_ratios(
        company
    )

    leverage = balance_sheet_ratios(
        balance,
        income,
        company,
    )

    cashflow_ratios_data = cash_flow_ratios(
        cashflow,
        income,
    )

    # Provider-reported ROCE is not consistently available.
    roce = _number(
        company.get("returnOnCapitalEmployed")
    )

    if np.isfinite(roce):
        roce *= 100

    # Combine the normalized output.
    result = {
        "symbol": company.get(
            "symbol",
            company.get("shortName", "Unknown"),
        ),

        "company_name": company.get(
            "longName",
            company.get("shortName", "Unknown"),
        ),

        "sector": company.get(
            "sector",
            "Unavailable",
        ),

        "industry": company.get(
            "industry",
            "Unavailable",
        ),

        "currency": company.get(
            "currency",
            "INR",
        ),

        "market_cap": valuation["market_cap"],

        "enterprise_value": valuation["enterprise_value"],

        "pe": valuation["pe"],

        "forward_pe": valuation["forward_pe"],

        "pb": valuation["pb"],

        "ps": valuation["ps"],

        "peg": valuation["peg"],

        "ev_to_ebitda": valuation["ev_to_ebitda"],

        "dividend_yield": (
            valuation["dividend_yield"] * 100
            if np.isfinite(valuation["dividend_yield"])
            else np.nan
        ),

        "eps": valuation["eps"],

        "book_value": valuation["book_value"],

        "revenue": income["revenue"],

        "gross_profit": income["gross_profit"],

        "operating_income": income["operating_income"],

        "ebitda": income["ebitda"],

        "net_income": income["net_income"],

        "basic_eps": income["basic_eps"],

        "diluted_eps": income["diluted_eps"],

        "total_assets": balance["total_assets"],

        "total_liabilities": balance["total_liabilities"],

        "equity": balance["equity"],

        "total_debt": balance["total_debt"],

        "current_assets": balance["current_assets"],

        "current_liabilities": balance["current_liabilities"],

        "inventory": balance["inventory"],

        "cash": balance["cash"],

        "roe": profitability["roe"],

        "roa": profitability["roa"],

        "roce": roce,

        "gross_margin": profitability["gross_margin"],

        "operating_margin": profitability["operating_margin"],

        "net_margin": profitability["net_margin"],

        "debt_to_equity": leverage["debt_to_equity"],

        "current_ratio": leverage["current_ratio"],

        "quick_ratio": leverage["quick_ratio"],

        "cash_ratio": leverage["cash_ratio"],

        "interest_coverage": leverage["interest_coverage"],

        "operating_cash_flow": (
            cashflow_ratios_data["operating_cash_flow"]
        ),

        "capital_expenditure": (
            cashflow_ratios_data["capital_expenditure"]
        ),

        "free_cash_flow": (
            cashflow_ratios_data["free_cash_flow"]
        ),

        "fcf_margin": (
            cashflow_ratios_data["fcf_margin"]
        ),

        "operating_cash_flow_margin": (
            cashflow_ratios_data["operating_cash_flow_margin"]
        ),

        "employees": _number(
            company.get("fullTimeEmployees")
        ),

        "website": company.get(
            "website",
            "",
        ),

        "business_summary": company.get(
            "longBusinessSummary",
            "",
        ),

        "data_fields_available": 0,
    }

    numeric_fields = [
        key
        for key, value in result.items()
        if isinstance(value, (int, float, np.number))
        and np.isfinite(_number(value))
    ]

    result["data_fields_available"] = len(
        numeric_fields
    )

    health = financial_health_score(
        result
    )

    result["health_score"] = health["score"]

    result["health_category"] = health["category"]

    result["health_passed_checks"] = health["passed_checks"]

    result["health_available_checks"] = health["available_checks"]

    return result


# ============================================================
# PEER COMPARISON
# ============================================================

PEER_COLUMNS = [
    "Symbol",
    "Company",
    "Sector",
    "Market Cap",
    "PE",
    "PB",
    "ROE",
    "ROA",
    "ROCE",
    "Operating Margin",
    "Net Margin",
    "Debt to Equity",
    "Dividend Yield",
    "Health Score",
]


def peer_table(
    symbols: list[str],
    provider_data: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """
    Construct a peer-comparison table.

    provider_data is an optional mapping:
        {
            "SYMBOL.NS": {
                "info": {...},
                "statements": {...}
            }
        }

    If no provider data is supplied, an empty table is returned.
    This function does not independently download market data.
    """

    if not symbols:
        return pd.DataFrame(
            columns=PEER_COLUMNS
        )

    if not isinstance(provider_data, dict):
        provider_data = {}

    rows = []

    for symbol in symbols:

        payload = provider_data.get(
            symbol,
            {},
        )

        if not isinstance(payload, dict):
            payload = {}

        info = payload.get(
            "info",
            {},
        )

        statement_data = payload.get(
            "statements",
            {},
        )

        snapshot = fundamentals_snapshot(
            info,
            statement_data,
        )

        rows.append(
            {
                "Symbol": symbol,

                "Company": snapshot["company_name"],

                "Sector": snapshot["sector"],

                "Market Cap": snapshot["market_cap"],

                "PE": snapshot["pe"],

                "PB": snapshot["pb"],

                "ROE": snapshot["roe"],

                "ROA": snapshot["roa"],

                "ROCE": snapshot["roce"],

                "Operating Margin": (
                    snapshot["operating_margin"]
                ),

                "Net Margin": snapshot["net_margin"],

                "Debt to Equity": (
                    snapshot["debt_to_equity"]
                ),

                "Dividend Yield": (
                    snapshot["dividend_yield"]
                ),

                "Health Score": (
                    snapshot["health_score"]
                ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=PEER_COLUMNS,
    )


# ============================================================
# RATIO EXPLANATIONS
# ============================================================

def ratio_explanations() -> dict[str, str]:
    """
    Return explanations for fundamental ratios.
    """

    return RATIO_EXPLANATIONS.copy()


def ratio_interpretation(
    name: str,
    value: Any,
) -> str:
    """
    Return a basic descriptive interpretation.

    This is a general educational interpretation.
    Industry-specific thresholds are not assumed.
    """

    number = _number(
        value
    )

    if not np.isfinite(number):
        return "Unavailable"

    key = name.upper().replace(
        " ",
        "_",
    )

    if key in {
        "ROE",
        "ROA",
        "ROCE",
        "OPERATING_MARGIN",
        "NET_MARGIN",
        "GROSS_MARGIN",
    }:

        if number > 0:
            return "Positive"

        if number < 0:
            return "Negative"

        return "Break-even"

    if key == "DEBT_TO_EQUITY":

        if number < 0:
            return "Unusual or potentially incomplete data"

        if number < 0.5:
            return "Lower reported leverage"

        if number < 1:
            return "Moderate reported leverage"

        return "Higher reported leverage"

    if key in {
        "CURRENT_RATIO",
        "QUICK_RATIO",
    }:

        if number < 1:
            return "Below 1"

        if number < 2:
            return "Above 1"

        return "Higher liquidity ratio"

    if key in {
        "PE",
        "PB",
        "PS",
        "EV_TO_EBITDA",
    }:

        if number < 0:
            return "Negative ratio; interpretation requires care"

        if number == 0:
            return "Zero"

        return "Positive ratio; compare with peers and history"

    return "Numerical value available"


# ============================================================
# FUNDAMENTAL DATA AVAILABILITY
# ============================================================

def fundamental_data_quality(
    fundamentals: dict[str, Any],
) -> dict[str, Any]:
    """
    Assess the completeness of a fundamental snapshot.
    """

    fields = [
        "market_cap",
        "pe",
        "pb",
        "revenue",
        "net_income",
        "roe",
        "roa",
        "debt_to_equity",
        "current_ratio",
        "operating_cash_flow",
        "free_cash_flow",
    ]

    available = []

    missing = []

    for field in fields:

        value = _number(
            fundamentals.get(field)
        )

        if np.isfinite(value):
            available.append(field)

        else:
            missing.append(field)

    total = len(fields)

    completeness = (
        len(available) / total * 100
        if total
        else np.nan
    )

    return {
        "available_fields": available,
        "missing_fields": missing,
        "available_count": len(available),
        "total_count": total,
        "completeness_percent": completeness,
    }


# ============================================================
# FUNDAMENTAL SUMMARY
# ============================================================

def fundamental_summary(
    fundamentals: dict[str, Any],
) -> dict[str, Any]:
    """
    Create a concise company-fundamentals summary.
    """

    if not isinstance(fundamentals, dict):
        return {
            "available": False,
            "message": "Fundamental data unavailable.",
        }

    quality = fundamental_data_quality(
        fundamentals
    )

    health = financial_health_score(
        fundamentals
    )

    growth = {
        "revenue": np.nan,
        "net_income": np.nan,
    }

    return {
        "available": (
            quality["available_count"] > 0
        ),

        "company": fundamentals.get(
            "company_name",
            "Unknown",
        ),

        "sector": fundamentals.get(
            "sector",
            "Unavailable",
        ),

        "health_score": health["score"],

        "health_category": health["category"],

        "health_checks_passed": (
            health["passed_checks"]
        ),

        "health_checks_available": (
            health["available_checks"]
        ),

        "data_completeness": (
            quality["completeness_percent"]
        ),

        "data_quality": quality,

        "growth": growth,

        "interpretations": {
            "PE": ratio_interpretation(
                "PE",
                fundamentals.get("pe"),
            ),

            "ROE": ratio_interpretation(
                "ROE",
                fundamentals.get("roe"),
            ),

            "Debt to Equity": ratio_interpretation(
                "DEBT_TO_EQUITY",
                fundamentals.get("debt_to_equity"),
            ),

            "Current Ratio": ratio_interpretation(
                "CURRENT_RATIO",
                fundamentals.get("current_ratio"),
            ),
        },
    }


# ============================================================
# MODULE SELF-CHECK
# ============================================================

def self_check() -> dict[str, Any]:
    """
    Check fundamental calculations using explicitly
    synthetic test inputs.

    These values are for internal calculation checks only.
    They are not real company financial information.
    """

    test_fundamentals = {
        "roe": 18.0,
        "roa": 9.0,
        "operating_margin": 15.0,
        "net_margin": 10.0,
        "debt_to_equity": 0.4,
        "current_ratio": 1.8,
        "free_cash_flow": 100.0,
        "operating_cash_flow": 150.0,
    }

    health = financial_health_score(
        test_fundamentals
    )

    sample_series = pd.Series(
        [
            100.0,
            110.0,
            121.0,
        ]
    )

    growth = calculate_growth(
        sample_series
    )

    passed = (
        health["available_checks"] == 8
        and health["passed_checks"] == 8
        and np.isfinite(growth["growth"])
    )

    return {
        "passed": passed,
        "health_score": health["score"],
        "health_checks": health["available_checks"],
        "sample_growth": growth["growth"],
    }


if __name__ == "__main__":

    print(
        "STOCKVISION AI Fundamental Engine"
    )

    print(
        "Self-check:",
        self_check(),
    )
