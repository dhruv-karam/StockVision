from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from fundamentals import self_check as fundamentals_self_check
from market_data import _clean_ohlcv, normalize_symbol
from ml_model import (
    build_features as build_ml_features,
    forecast_verdict,
    recommendation_action_from_return,
)
from quant_engine import make_forecast_dataset, self_check as quant_self_check
from stockvision_database import _archive_legacy_unscoped_tables
from technical import self_check as technical_self_check


def make_ohlcv(rows: int = 360) -> pd.DataFrame:
    """Create deterministic OHLCV observations for calculation tests only."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2022-01-03", periods=rows)
    daily_returns = rng.normal(0.0004, 0.012, rows)
    close = 100.0 * np.cumprod(1.0 + daily_returns)
    open_price = close * (1.0 + rng.normal(0.0, 0.002, rows))
    high = np.maximum(open_price, close) * 1.008
    low = np.minimum(open_price, close) * 0.992
    volume = rng.integers(100_000, 800_000, rows)
    return pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def test_existing_engine_self_checks_pass() -> None:
    assert fundamentals_self_check()["passed"] is True
    assert technical_self_check()["passed"] is True
    assert quant_self_check()["passed"] is True


def test_market_symbol_normalization() -> None:
    assert normalize_symbol("reliance") == "RELIANCE.NS"
    assert normalize_symbol("TCS.NS") == "TCS.NS"
    assert normalize_symbol("^NSEI") == "^NSEI"


def test_market_data_cleaner_removes_bad_bars_and_deduplicates() -> None:
    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"]
    )
    raw = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 120.0, 103.0],
            "High": [102.0, 104.0, 119.0, 106.0],
            "Low": [99.0, 100.0, 118.0, 102.0],
            "Close": [101.0, 103.0, 121.0, 105.0],
            "Volume": [10.0, 20.0, 30.0, 40.0],
        },
        index=dates,
    )

    clean = _clean_ohlcv(raw)

    assert len(clean) == 2
    assert clean.index.is_monotonic_increasing
    assert clean.index.is_unique
    assert clean.loc[pd.Timestamp("2024-01-02"), "Close"] == 103.0
    assert clean.loc[pd.Timestamp("2024-01-04"), "Close"] == 105.0


def test_ml_features_are_finite_on_latest_observation() -> None:
    frame = make_ohlcv()
    features = build_ml_features(frame)

    expected = {
        "ret_1",
        "ret_2",
        "ret_3",
        "ret_5",
        "ret_10",
        "ret_20",
        "volatility_20",
        "volume_change",
        "sma20_gap",
        "sma50_gap",
        "rsi_scaled",
        "macd_scaled",
        "atr_scaled",
    }
    assert expected.issubset(features.columns)
    assert np.isfinite(features.iloc[-1][sorted(expected)].to_numpy(dtype=float)).all()


def test_ml_feature_values_do_not_change_when_future_bar_is_appended() -> None:
    frame = make_ohlcv()
    before = build_ml_features(frame).iloc[-1]

    next_date = frame.index[-1] + pd.offsets.BDay(1)
    next_close = float(frame["Close"].iloc[-1]) * 1.03
    future = pd.DataFrame(
        {
            "Open": [next_close * 0.999],
            "High": [next_close * 1.01],
            "Low": [next_close * 0.99],
            "Close": [next_close],
            "Volume": [500_000],
        },
        index=[next_date],
    )
    after = build_ml_features(pd.concat([frame, future])).loc[frame.index[-1]]

    pd.testing.assert_series_equal(before, after, check_names=False)


def test_quant_forecast_target_is_forward_horizon_return() -> None:
    frame = make_ohlcv()
    horizon = 5
    features, target = make_forecast_dataset(frame, horizon)

    expected = frame["Close"].shift(-horizon) / frame["Close"] - 1.0
    assert not features.empty
    assert features.index.equals(target.index)
    np.testing.assert_allclose(
        target.to_numpy(),
        expected.loc[target.index].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_forecast_verdict_requires_both_error_and_directional_edge() -> None:
    validated = forecast_verdict(
        {
            "return": 0.08,
            "mae": 0.04,
            "baseline_mae": 0.06,
            "directional_accuracy": 0.56,
        },
        neutral_band=0.02,
    )
    rejected = forecast_verdict(
        {
            "return": 0.08,
            "mae": 0.07,
            "baseline_mae": 0.06,
            "directional_accuracy": 0.56,
        },
        neutral_band=0.02,
    )

    assert validated["verdict"] == "BULLISH"
    assert validated["validation_passed"] is True
    assert rejected["verdict"] == "INCONCLUSIVE"
    assert rejected["validation_passed"] is False


def test_recommendation_thresholds_keep_a_symmetric_neutral_band() -> None:
    assert recommendation_action_from_return(0.03)[0] == "HOLD"
    assert recommendation_action_from_return(-0.03)[0] == "HOLD"
    assert recommendation_action_from_return(0.031)[0] == "ADD"
    assert recommendation_action_from_return(-0.031)[0] == "REDUCE"
    assert recommendation_action_from_return(0.12)[0] == "BUY"
    assert recommendation_action_from_return(-0.12)[0] == "SELL"



def test_legacy_personal_tables_are_archived_without_losing_rows() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(
        "CREATE TABLE saved_watchlists (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE saved_watchlist_items (watchlist_id INTEGER NOT NULL "
        "REFERENCES saved_watchlists(id), symbol TEXT NOT NULL)"
    )
    for table_name, column in (
        ("watchlist", "symbol"),
        ("alerts", "symbol"),
        ("research_notes", "body"),
        ("app_settings", "setting_key"),
    ):
        connection.execute(f'CREATE TABLE "{table_name}" ("{column}" TEXT)')
        connection.execute(
            f'INSERT INTO "{table_name}" ("{column}") VALUES (?)',
            (f"keep-{table_name}",),
        )
    connection.execute(
        "INSERT INTO saved_watchlists(id, name) VALUES (1, 'My old list')"
    )
    connection.execute(
        "INSERT INTO saved_watchlist_items(watchlist_id, symbol) "
        "VALUES (1, 'RELIANCE.NS')"
    )

    archived = _archive_legacy_unscoped_tables(connection)

    assert len(archived) == 6
    assert connection.execute(
        "SELECT name FROM legacy_unscoped_v1_saved_watchlists"
    ).fetchone()[0] == "My old list"
    assert connection.execute(
        "SELECT symbol FROM legacy_unscoped_v1_saved_watchlist_items"
    ).fetchone()[0] == "RELIANCE.NS"
    for table_name, column in (
        ("watchlist", "symbol"),
        ("alerts", "symbol"),
        ("research_notes", "body"),
        ("app_settings", "setting_key"),
    ):
        assert connection.execute(
            f'SELECT "{column}" FROM "legacy_unscoped_v1_{table_name}"'
        ).fetchone()[0] == f"keep-{table_name}"
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone() is None

    connection.close()
