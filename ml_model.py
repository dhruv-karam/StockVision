"""STOCKVISION AI forecasting and recommendation engine.

Keep this module beside app.py in the repository. It contains the feature
engineering, time-ordered model training, holdout validation, model selection,
and return-to-action mapping. It intentionally has no Streamlit dependency.
"""
from __future__ import annotations

import math
import json
from html import escape as html_escape
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "1.3.0"
RECOMMENDATION_MIN_MONTHS = 3
RECOMMENDATION_MAX_MONTHS = 12
FORECAST_NEWS_FEATURES = [
    "news_sentiment_1d", "news_sentiment_3d", "news_sentiment_7d",
    "news_volume_3d", "news_volume_7d",
    "news_positive_share_7d", "news_negative_share_7d",
    "news_earnings_events_7d", "news_regulatory_events_7d",
    "news_contract_events_7d", "news_macro_events_7d",
]


def safe_num(value: Any) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan

def add_model_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    data["SMA20"] = close.rolling(20, min_periods=20).mean()
    data["SMA50"] = close.rolling(50, min_periods=50).mean()
    data["SMA100"] = close.rolling(100, min_periods=100).mean()
    data["SMA200"] = close.rolling(200, min_periods=200).mean()
    data["EMA20"] = close.ewm(span=20, adjust=False).mean()
    data["EMA50"] = close.ewm(span=50, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACDSignal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACDHist"] = data["MACD"] - data["MACDSignal"]

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - 100 / (1 + relative_strength)
    data.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    data.loc[(gain == 0) & (loss > 0), "RSI"] = 0

    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std()
    data["BBMiddle"] = middle
    data["BBUpper"] = middle + 2 * deviation
    data["BBLower"] = middle - 2 * deviation

    true_range = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR"] = true_range.rolling(14, min_periods=14).mean()

    # Directional movement / ADX (14) and Money Flow Index (14).
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_for_adx = true_range.rolling(14, min_periods=14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    minus_di = 100 * minus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX"] = dx.rolling(14, min_periods=14).mean()

    typical = (high + low + close) / 3
    raw_money_flow = typical * volume
    positive_flow = raw_money_flow.where(typical.diff() > 0, 0.0).rolling(14, min_periods=14).sum()
    negative_flow = raw_money_flow.where(typical.diff() < 0, 0.0).rolling(14, min_periods=14).sum()
    money_ratio = positive_flow / negative_flow.replace(0, np.nan)
    data["MFI"] = 100 - (100 / (1 + money_ratio))
    data.loc[(negative_flow == 0) & (positive_flow > 0), "MFI"] = 100

    volume_sum = volume.rolling(20, min_periods=1).sum().replace(0, np.nan)
    data["VWAP20"] = (typical * volume).rolling(20, min_periods=1).sum() / volume_sum
    data["Return"] = close.pct_change()
    data["VolumeSMA20"] = volume.rolling(20, min_periods=1).mean()
    return data

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build price/technical ML features without importing the Streamlit app."""
    data = add_model_indicators(frame)
    close = data.Close
    for lag in [1, 2, 3, 5, 10, 20]:
        data[f"ret_{lag}"] = close.pct_change(lag)
    data["volatility_20"] = data.Return.rolling(20).std()
    data["volume_change"] = data.Volume.pct_change().replace([np.inf, -np.inf], np.nan)
    data["sma20_gap"] = close / data.SMA20 - 1
    data["sma50_gap"] = close / data.SMA50 - 1
    data["rsi_scaled"] = data.RSI / 100
    data["macd_scaled"] = data.MACD / close.replace(0, np.nan)
    data["atr_scaled"] = data.ATR / close.replace(0, np.nan)
    return data.replace([np.inf, -np.inf], np.nan)


PRICE_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
    "volatility_20", "volume_change", "sma20_gap", "sma50_gap",
    "rsi_scaled", "macd_scaled", "atr_scaled",
]


def _prepare_forecast_data(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Prepare features and forward labels while retaining original bar positions."""
    if frame is None or frame.empty:
        raise ValueError("No market observations are available.")

    data = build_features(frame)
    if data.empty:
        raise ValueError("Unable to build model features from the supplied history.")

    # Retain original bar positions so purging remains correct when timestamped
    # news coverage filters out intermediate sessions.
    data["_original_position"] = np.arange(len(data), dtype=int)
    data["target"] = data.Close.shift(-horizon) / data.Close - 1
    features = list(PRICE_FEATURES)

    if news_features is not None:
        news_aligned = news_features.reindex(data.index)
        if "news_coverage" not in news_aligned.columns:
            raise ValueError("News feature coverage flag is missing.")
        covered_mask = (
            pd.to_numeric(news_aligned["news_coverage"], errors="coerce")
            .fillna(0)
            .gt(0)
        )
        data = data.loc[covered_mask].copy()
        news_aligned = news_aligned.loc[covered_mask]
        for column in FORECAST_NEWS_FEATURES + ["news_coverage"]:
            if column in news_aligned.columns:
                data[column] = news_aligned[column].to_numpy()

        if include_news:
            missing_news = [
                column for column in FORECAST_NEWS_FEATURES
                if column not in data.columns
            ]
            if missing_news:
                raise ValueError(
                    "Required timestamped news features are missing: "
                    + ", ".join(missing_news)
                )
            features.extend(FORECAST_NEWS_FEATURES)
    elif include_news:
        raise ValueError(
            "News inputs were requested but no timestamped news feature frame was supplied."
        )

    clean = data.dropna(subset=features + ["target"]).copy()
    return data, features, clean


def run_forecast(
    frame: pd.DataFrame,
    horizon: int,
    model_name: str,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
    target_end_before_position: int | None = None,
) -> dict[str, Any]:
    """Fit a model and report a purged chronological holdout evaluation.

    target_end_before_position is an internal selection boundary. When provided,
    only labelled observations whose forward target ends strictly before that
    original bar position are eligible for model selection.
    """
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    data, features, clean = _prepare_forecast_data(
        frame, horizon, news_features, include_news
    )

    if target_end_before_position is not None:
        boundary = int(target_end_before_position)
        clean = clean.loc[
            clean["_original_position"] + int(horizon) < boundary
        ].copy()

    if len(clean) < max(200, horizon + 180):
        raise ValueError(
            f"Not enough clean observations for a {horizon}-bar forecast. "
            "Select a longer history window or a shorter horizon."
        )

    split = int(len(clean) * 0.8)
    if split >= len(clean):
        raise ValueError("Not enough observations for a chronological holdout.")
    test_start_position = int(clean["_original_position"].iloc[split])

    # Purge training rows whose forward target windows could overlap the first
    # holdout date. The gap is measured in original trading bars even when
    # news archive coverage has missing sessions.
    train = clean.loc[
        clean["_original_position"] < (test_start_position - horizon)
    ]
    test = clean.iloc[split:]
    if len(train) < 120 or len(test) < 25:
        raise ValueError(
            "Not enough observations after the chronological purge gap."
        )

    x_train = train[features]
    y_train = train.target
    x_test = test[features]
    y_test = test.target

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=240, max_depth=6, min_samples_leaf=4,
            n_jobs=-1, random_state=17,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=240, max_depth=6, min_samples_leaf=4,
            n_jobs=-1, random_state=17,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=15, l2_regularization=2.0,
            random_state=17,
        ),
        "Ridge Regression": make_pipeline(
            SimpleImputer(), StandardScaler(), Ridge(alpha=8.0),
        ),
    }
    if model_name not in models:
        raise ValueError("Unknown model selection.")

    model = models[model_name]
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)

    latest_rows = data.dropna(subset=features)
    if latest_rows.empty:
        raise ValueError("Latest feature row is incomplete.")
    latest_features = latest_rows[features].iloc[[-1]]
    estimated_return = float(model.predict(latest_features)[0])

    residual = y_test.to_numpy() - prediction
    low_residual, high_residual = (
        np.quantile(residual, [0.10, 0.90])
        if len(residual) >= 10 else (np.nan, np.nan)
    )
    close_series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if close_series.empty:
        raise ValueError("No valid closing prices are available.")
    spot = float(close_series.iloc[-1])

    importance = getattr(model, "feature_importances_", None)
    if importance is None and model_name == "Ridge Regression":
        try:
            importance = np.abs(model[-1].coef_)
        except Exception:
            importance = None

    return {
        "spot": spot,
        "estimate": spot * (1 + estimated_return),
        "return": estimated_return,
        "empirical_low": (
            spot * (1 + estimated_return + low_residual)
            if np.isfinite(low_residual) else np.nan
        ),
        "empirical_high": (
            spot * (1 + estimated_return + high_residual)
            if np.isfinite(high_residual) else np.nan
        ),
        "mae": float(mean_absolute_error(y_test, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "baseline_mae": float(
            mean_absolute_error(y_test, np.zeros(len(y_test)))
        ),
        "directional_accuracy": float(
            np.mean(np.sign(y_test) == np.sign(prediction))
        ),
        "test_index": y_test.index,
        "evaluation_start": str(y_test.index.min()),
        "evaluation_end": str(y_test.index.max()),
        "actual": y_test.to_numpy(),
        "predicted": prediction,
        "test_count": int(len(y_test)),
        "importance": importance,
        "features": features,
        "news_used": bool(include_news),
        "news_coverage_sessions": (
            int(len(clean)) if news_features is not None else 0
        ),
    }


def _holdout_start_position(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
) -> int:
    """Return the first original bar in a given final holdout sample."""
    _, _, clean = _prepare_forecast_data(
        frame, horizon, news_features, include_news
    )
    if len(clean) < max(200, horizon + 180):
        raise ValueError("Not enough observations to establish a final holdout.")

    split = int(len(clean) * 0.8)
    test_start_position = int(clean["_original_position"].iloc[split])
    train = clean.loc[
        clean["_original_position"] < (test_start_position - horizon)
    ]
    test = clean.iloc[split:]
    if len(train) < 120 or len(test) < 25:
        raise ValueError(
            "Not enough observations after the final holdout purge gap."
        )
    return test_start_position


def _selection_boundary(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
) -> int:
    """Find a conservative bar boundary before each possible final test sample."""
    boundaries: list[int] = []
    samples = [(None, False)]
    if news_features is not None and not news_features.empty:
        samples.extend([
            (news_features, False),
            (news_features, True),
        ])

    for aligned_news, include_news in samples:
        try:
            boundaries.append(
                _holdout_start_position(
                    frame, horizon, aligned_news, include_news
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    if not boundaries:
        raise ValueError(
            "Insufficient history to create separate model-selection and final-holdout periods."
        )
    # If a news-covered sample is available, reserve its earliest possible
    # holdout too, so model selection cannot consume those final test labels.
    return min(boundaries)

def intraday_signal_decision(
    forecast_result: Mapping[str, Any] | None,
    verdict: Mapping[str, Any] | None,
    entry_price: float,
    atr: float,
    neutral_band: float = 0.0015,
    atr_multiple: float = 1.5,
) -> dict[str, Any]:
    """Classify an intraday forecast without bypassing the holdout gate.

    A failed validation is reported as a directional WATCH when the forecast
    is directional and the projected move clears the risk-distance filter.
    It is never promoted to BUY/SELL. Neutral, conflicting or too-small moves
    remain NO TRADE, with a stock-specific reason.
    """
    result = forecast_result or {}
    view = verdict or {}
    entry = safe_num(entry_price)
    volatility = safe_num(atr)
    estimate = safe_num(result.get("estimate"))
    expected_return = safe_num(result.get("return"))

    if not all(np.isfinite(value) and value > 0 for value in (entry, volatility, estimate)):
        return {
            "action": "UNAVAILABLE",
            "direction": 0,
            "is_tradeable": False,
            "projected_move": np.nan,
            "minimum_move": np.nan,
            "reason": "Entry, forecast estimate or ATR is unavailable.",
            "validation_passed": False,
            "validation_detail": "Validation metrics unavailable.",
        }

    if not np.isfinite(expected_return):
        expected_return = estimate / entry - 1.0
    projected_move = estimate / entry - 1.0
    raw_tilt = str(view.get("raw_tilt", "UNAVAILABLE")).upper()
    direction = 1 if raw_tilt == "BULLISH" else -1 if raw_tilt == "BEARISH" else 0
    validation_passed = bool(view.get("validation_passed", False))
    risk_distance = atr_multiple * volatility
    minimum_move = max(neutral_band * entry, risk_distance)

    mae = safe_num(result.get("mae"))
    baseline_mae = safe_num(result.get("baseline_mae"))
    directional_accuracy = safe_num(result.get("directional_accuracy"))
    test_count = int(safe_num(result.get("test_count")) or 0)
    metric_parts: list[str] = []
    if np.isfinite(directional_accuracy):
        metric_parts.append(f"direction accuracy {directional_accuracy:.1%}")
    if np.isfinite(mae) and np.isfinite(baseline_mae):
        metric_parts.append(f"MAE {mae:.3%} vs zero-return baseline {baseline_mae:.3%}")
    if test_count > 0:
        metric_parts.append(f"{test_count} holdout bars")
    validation_detail = " · ".join(metric_parts) or str(
        view.get("validation_note") or "Validation metrics unavailable."
    )

    if direction == 0:
        action = "NO TRADE"
        reason = (
            f"Forecast is neutral ({expected_return:+.2%}); the directional band is "
            f"±{neutral_band:.2%}."
        )
    elif direction * (estimate - entry) <= 0:
        action = "NO TRADE"
        side = "bullish" if direction > 0 else "bearish"
        reason = f"The {side} model direction conflicts with the projected price relative to entry."
    elif abs(estimate - entry) < minimum_move:
        action = "NO TRADE"
        reason = (
            f"Projected move {abs(projected_move):.2%} is below the required "
            f"risk-distance threshold {minimum_move / entry:.2%}."
        )
    elif not validation_passed:
        action = "BULLISH WATCH" if direction > 0 else "BEARISH WATCH"
        validation_note = str(
            view.get("validation_note") or "The independent holdout checks were not passed."
        )
        reason = (
            f"Directional setup detected, but not validated: {validation_note} "
            "Watch only; no trade levels are issued."
        )
    else:
        action = "BUY" if direction > 0 else "SELL"
        reason = "Holdout validation passed and the projected move clears the risk-distance threshold."

    return {
        "action": action,
        "direction": direction,
        "is_tradeable": action in {"BUY", "SELL"},
        "projected_move": float(projected_move),
        "minimum_move": float(minimum_move),
        "reason": reason,
        "validation_passed": validation_passed,
        "validation_detail": validation_detail,
    }


def forecast_verdict(result: dict[str, Any], neutral_band: float) -> dict[str, Any]:
    """Turn a model return estimate into a cautious, validation-aware verdict."""
    expected_return = float(result.get("return", np.nan))
    mae = float(result.get("mae", np.nan))
    baseline_mae = float(result.get("baseline_mae", np.nan))
    directional_accuracy = float(result.get("directional_accuracy", np.nan))

    if not np.isfinite(expected_return):
        raw_tilt = "UNAVAILABLE"
    elif expected_return > neutral_band:
        raw_tilt = "BULLISH"
    elif expected_return < -neutral_band:
        raw_tilt = "BEARISH"
    else:
        raw_tilt = "NEUTRAL"

    beats_baseline = (
        np.isfinite(mae)
        and np.isfinite(baseline_mae)
        and mae < baseline_mae
    )
    directional_edge = np.isfinite(directional_accuracy) and directional_accuracy > 0.50
    validation_passed = beats_baseline and directional_edge
    verdict = raw_tilt if validation_passed else "INCONCLUSIVE"

    if validation_passed:
        validation_note = "Holdout MAE beat the zero-return baseline and directional accuracy exceeded 50%."
    elif not beats_baseline and not directional_edge:
        validation_note = "The model did not beat the zero-return baseline and directional accuracy did not exceed 50%."
    elif not beats_baseline:
        validation_note = "The model did not beat the zero-return baseline on holdout MAE."
    else:
        validation_note = "Directional accuracy did not exceed 50% on the holdout sample."

    return {
        "verdict": verdict,
        "raw_tilt": raw_tilt,
        "validation_passed": validation_passed,
        "validation_note": validation_note,
    }

def _choose_best_forecast_in_sample(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    target_end_before_position: int | None = None,
) -> dict[str, Any]:
    """Choose a model using only a pre-final-holdout development sample."""
    candidates = ["Random Forest", "Extra Trees", "Gradient Boosting", "Ridge Regression"]

    def select_candidate(
        aligned_news: pd.DataFrame | None = None,
        use_news: bool = False,
    ) -> dict[str, Any]:
        tested: list[dict[str, Any]] = []
        errors: list[str] = []
        for name in candidates:
            try:
                result = run_forecast(
                    frame, horizon, name,
                    news_features=aligned_news,
                    include_news=use_news,
                    target_end_before_position=target_end_before_position,
                )
                result["selected_model"] = name
                tested.append(result)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if not tested:
            raise ValueError("No forecasting model could be validated. " + "; ".join(errors[:2]))
        def candidate_rank(result: dict[str, Any]) -> tuple[float, ...]:
            mae = safe_num(result.get("mae"))
            baseline_mae = safe_num(result.get("baseline_mae"))
            directional = safe_num(result.get("directional_accuracy"))
            beats_baseline = np.isfinite(mae) and np.isfinite(baseline_mae) and mae < baseline_mae
            directional_edge = np.isfinite(directional) and directional > 0.50
            validated = beats_baseline and directional_edge
            relative_improvement = (
                (baseline_mae - mae) / max(abs(baseline_mae), 1e-12)
                if np.isfinite(mae) and np.isfinite(baseline_mae) else -np.inf
            )
            # A validated candidate always outranks an unvalidated one. When
            # none passes, retain the best-balanced model for diagnostics.
            return (0.0 if validated else 1.0, 0.0 if beats_baseline else 1.0,
                    -relative_improvement, -directional if np.isfinite(directional) else 1.0,
                    mae if np.isfinite(mae) else np.inf)

        return min(tested, key=candidate_rank)

    # Price/technical model remains the dependable fallback.
    baseline = select_candidate()
    baseline["news_used"] = False
    baseline["news_model_status"] = "News archive is not yet sufficient; this forecast uses price and technical features only."
    if news_features is None or news_features.empty:
        return baseline

    aligned = news_features.reindex(pd.DatetimeIndex(frame.index))
    coverage = pd.to_numeric(aligned.get("news_coverage"), errors="coerce").fillna(0).gt(0)
    covered_sessions = int(coverage.sum())
    active_sessions = int(
        (coverage & pd.to_numeric(aligned.get("news_volume_7d"), errors="coerce").fillna(0).gt(0)).sum()
    ) if "news_volume_7d" in aligned else 0
    latest_is_covered = bool(coverage.iloc[-1]) if len(coverage) else False
    minimum_sessions = max(
        200,
        int(horizon) + 180,
        int(math.ceil((120 + int(horizon)) / 0.8)),
    )
    minimum_active_sessions = 20
    if covered_sessions < minimum_sessions or active_sessions < minimum_active_sessions or not latest_is_covered:
        baseline["news_coverage_sessions"] = covered_sessions
        baseline["news_active_sessions"] = active_sessions
        baseline["news_model_status"] = (
            f"News model learning phase: {covered_sessions}/{minimum_sessions} timestamp-covered sessions "
            f"and {active_sessions}/{minimum_active_sessions} sessions with news. "
            "Forecast remains price/technical-only until sufficient point-in-time history is available."
        )
        return baseline

    # Compare price-only and price+news versions of the already-selected
    # estimator on the exact same chronological, news-covered sample. Keeping
    # the estimator fixed avoids selecting whichever of many models happens
    # to win on one holdout by chance.
    selected_name = baseline["selected_model"]
    try:
        matched_price = run_forecast(
            frame, horizon, selected_name,
            news_features=aligned, include_news=False,
            target_end_before_position=target_end_before_position,
        )
        news_candidate = run_forecast(
            frame, horizon, selected_name,
            news_features=aligned, include_news=True,
            target_end_before_position=target_end_before_position,
        )
    except Exception as exc:
        baseline["news_model_status"] = f"News features are archived, but the matched news comparison could not be completed: {exc}"
        return baseline

    mae_improved = news_candidate["mae"] < matched_price["mae"] * 0.995
    direction_not_worse = news_candidate["directional_accuracy"] >= matched_price["directional_accuracy"] - 0.01
    if mae_improved and direction_not_worse and news_candidate["mae"] < news_candidate["baseline_mae"]:
        news_candidate["selected_model"] = selected_name
        news_candidate["news_used"] = True
        news_candidate["news_coverage_sessions"] = covered_sessions
        news_candidate["news_active_sessions"] = active_sessions
        news_candidate["news_model_status"] = (
            "Timestamped news features improved matched holdout MAE by "
            f"{(matched_price['mae'] - news_candidate['mae']) / max(matched_price['mae'], 1e-12):.1%}; "
            "directional accuracy did not materially deteriorate."
        )
        return news_candidate

    baseline["news_coverage_sessions"] = covered_sessions
    baseline["news_active_sessions"] = active_sessions
    baseline["news_model_status"] = (
        "News history was sufficient to test, but it did not improve matched holdout performance. "
        "The price/technical model was retained."
    )
    return baseline

def choose_best_forecast(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Select on development history, then evaluate once on an untouched holdout."""
    boundary = _selection_boundary(frame, horizon, news_features)
    selected = _choose_best_forecast_in_sample(
        frame,
        horizon,
        news_features=news_features,
        target_end_before_position=boundary,
    )
    selected_model = str(selected["selected_model"])
    selected_news = bool(selected.get("news_used", False))

    try:
        evaluated = run_forecast(
            frame,
            horizon,
            selected_model,
            news_features=news_features if selected_news else None,
            include_news=selected_news,
        )
    except Exception as exc:
        if not selected_news:
            raise
        evaluated = run_forecast(frame, horizon, selected_model)
        selected_news = False
        evaluated["news_model_status"] = (
            "News was selected during development, but the final holdout did not "
            f"support the news sample ({exc}). The price-only model was evaluated instead."
        )

    evaluated["selected_model"] = selected_model
    evaluated["selection_test_count"] = int(selected.get("test_count", 0))
    evaluated["selection_validation_passed"] = bool(
        forecast_verdict(selected, 0.0).get("validation_passed", False)
    )
    evaluated["selection_period_end"] = str(frame.index[boundary - 1])
    evaluated["news_used"] = selected_news
    evaluated["evaluation_scheme"] = (
        "Nested chronological holdout: model selection used only labels ending "
        "before the final test window; the final holdout was evaluated once."
    )
    if selected_news and not evaluated.get("news_model_status"):
        evaluated["news_model_status"] = (
            "News features were selected on development history and evaluated "
            "on a separate final chronological holdout."
        )
    return evaluated


def recommendation_action_from_return(signed_target_return: float) -> tuple[str, str]:
    """Map forecast return to the user's requested ±3% neutral core.

    The transition bands from 3% to 6% are assigned to ADD/REDUCE so a
    +4% forecast is not incorrectly labelled HOLD. Stronger thresholds at
    ±12% retain BUY/SELL labels.
    """
    value = safe_num(signed_target_return)
    if not np.isfinite(value):
        return "UNAVAILABLE", "A reliable target return could not be calculated."
    if value >= 0.12:
        return "BUY", "The forecast implies at least 12% upside from the latest price."
    if value > 0.03:
        return "ADD", "The forecast implies more than 3% and less than 12% upside."
    if value <= -0.12:
        return "SELL", "The forecast implies at least 12% downside from the latest price."
    if value < -0.03:
        return "REDUCE", "The forecast implies more than 3% and less than 12% downside."
    return "HOLD", "The forecast is within the neutral range of -3% to +3%."

def select_best_recommendation_forecast(
    frame: pd.DataFrame,
    symbol: str = "",
    news_features: pd.DataFrame | None = None,
    cache: dict[str, Any] | None = None,
    risk_data: Mapping[str, Any] | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Select model/horizon on development history and test the selection once.

    The final chronological holdout is not used to choose among the 3–12 month
    horizons. Only after a horizon and estimator have been selected using
    pre-holdout data is the chosen combination evaluated on the final holdout.
    """
    if frame is None or frame.empty or len(frame) < 260:
        return None
    try:
        close_series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        close = float(close_series.iloc[-1])
        stamp = pd.Timestamp(frame.index[-1]).isoformat()
    except Exception:
        return None
    if not np.isfinite(close) or close <= 0:
        return None

    cache = cache if cache is not None else {}
    risk_signature = (
        json.dumps(dict(risk_data), sort_keys=True, default=str)
        if risk_data is not None else "no-risk-data"
    )
    benchmark_signature = "no-benchmark"
    if benchmark_frame is not None and not benchmark_frame.empty:
        try:
            benchmark_close = _extract_close_series(benchmark_frame)
            benchmark_hash = int(pd.util.hash_pandas_object(benchmark_close, index=True).sum())
            benchmark_signature = f"{len(benchmark_close)}:{benchmark_hash}"
        except (KeyError, TypeError, ValueError):
            benchmark_signature = f"invalid:{len(benchmark_frame)}"
    cache_key = (
        f"ml-rec-v{MODEL_VERSION}|{symbol}|{stamp}|{close:.4f}|"
        f"{len(frame)}|{bool(news_features is not None)}|"
        f"risk:{risk_signature}|benchmark:{benchmark_signature}"
    )
    if cache_key in cache:
        return cache[cache_key]

    candidates: list[dict[str, Any]] = []
    for horizon_months in range(
        RECOMMENDATION_MIN_MONTHS,
        RECOMMENDATION_MAX_MONTHS + 1,
    ):
        horizon_bars = horizon_months * 21
        try:
            boundary = _selection_boundary(frame, horizon_bars, news_features)
            selection_result = _choose_best_forecast_in_sample(
                frame,
                horizon_bars,
                news_features=news_features,
                target_end_before_position=boundary,
            )
            forecast_return = safe_num(selection_result.get("return"))
            mae = safe_num(selection_result.get("mae"))
            baseline_mae = safe_num(selection_result.get("baseline_mae"))
            directional = safe_num(selection_result.get("directional_accuracy"))
            if not all(
                np.isfinite(value)
                for value in (forecast_return, mae, baseline_mae, directional)
            ):
                continue
            if baseline_mae <= 0 or forecast_return <= -0.95:
                continue

            relative_mae_gain = (baseline_mae - mae) / baseline_mae
            directional_edge = directional - 0.50
            quality_score = (
                0.65 * relative_mae_gain
                + 0.35 * (2.0 * directional_edge)
            )
            selection_verdict = forecast_verdict(selection_result, 0.0)
            candidates.append({
                "horizon_bars": int(horizon_bars),
                "horizon_months": int(horizon_months),
                "selected_model": str(
                    selection_result.get("selected_model", "Selected model")
                ),
                "news_used": bool(selection_result.get("news_used", False)),
                "selection_forecast_return": float(forecast_return),
                "selection_mae": float(mae),
                "selection_baseline_mae": float(baseline_mae),
                "selection_directional_accuracy": float(directional),
                "selection_relative_mae_gain": float(relative_mae_gain),
                "selection_quality_score": float(quality_score),
                "selection_validation_passed": bool(
                    selection_verdict.get("validation_passed", False)
                ),
                "selection_validation_note": str(
                    selection_verdict.get("validation_note", "")
                ),
                "selection_test_count": int(
                    selection_result.get("test_count", 0)
                ),
                "selection_period_end": str(frame.index[boundary - 1]),
                "news_model_status": str(
                    selection_result.get("news_model_status", "")
                ),
            })
        except Exception:
            # Shorter histories may support shorter horizons only. A horizon
            # without enough pre-holdout data is excluded rather than guessed.
            continue

    if not candidates:
        cache[cache_key] = None
        return None

    selection_passed = [
        item for item in candidates if item["selection_validation_passed"]
    ]
    pool = selection_passed if selection_passed else candidates
    best_score = max(item["selection_quality_score"] for item in pool)
    tolerance = max(0.015, abs(best_score) * 0.12)
    near_best = [
        item for item in pool
        if item["selection_quality_score"] >= best_score - tolerance
    ]
    # Prefer the longer horizon only when its development score is close.
    selected = dict(
        max(
            near_best,
            key=lambda item: (
                item["horizon_months"],
                item["selection_quality_score"],
            ),
        )
    )

    selected_horizon = int(selected["horizon_bars"])
    selected_model = str(selected["selected_model"])
    selected_news = bool(selected["news_used"])
    try:
        final_result = run_forecast(
            frame,
            selected_horizon,
            selected_model,
            news_features=news_features if selected_news else None,
            include_news=selected_news,
        )
    except Exception as exc:
        if not selected_news:
            cache[cache_key] = None
            return None
        # The development sample may contain more historical news coverage than
        # the final test window. Fall back to an independently evaluated
        # price-only version of the same estimator, never reuse the dev metrics.
        try:
            final_result = run_forecast(frame, selected_horizon, selected_model)
            selected_news = False
            selected["news_model_status"] = (
                "News was selected on development history, but the final holdout "
                f"could not support it ({exc}). The price-only estimator was tested."
            )
        except Exception:
            cache[cache_key] = None
            return None

    final_return = safe_num(final_result.get("return"))
    final_mae = safe_num(final_result.get("mae"))
    final_baseline_mae = safe_num(final_result.get("baseline_mae"))
    final_directional = safe_num(final_result.get("directional_accuracy"))
    final_spot = safe_num(final_result.get("spot"))
    final_estimate = safe_num(final_result.get("estimate"))
    if not all(
        np.isfinite(value)
        for value in (
            final_return,
            final_mae,
            final_baseline_mae,
            final_directional,
            final_spot,
        )
    ):
        cache[cache_key] = None
        return None
    if final_baseline_mae <= 0:
        cache[cache_key] = None
        return None
    if not np.isfinite(final_estimate) or final_estimate <= 0:
        final_estimate = final_spot * (1.0 + final_return)

    final_relative_gain = (
        final_baseline_mae - final_mae
    ) / final_baseline_mae
    final_quality_score = (
        0.65 * final_relative_gain
        + 0.35 * (2.0 * (final_directional - 0.50))
    )
    final_verdict = forecast_verdict(final_result, 0.0)
    final_passed = bool(final_verdict.get("validation_passed", False))

    selected.update({
        "forecast_return": float(final_return),
        "forecast_price": float(final_estimate),
        "spot": float(final_spot),
        "selected_model": selected_model,
        "news_used": selected_news,
        "mae": float(final_mae),
        "baseline_mae": float(final_baseline_mae),
        "directional_accuracy": float(final_directional),
        "relative_mae_gain": float(final_relative_gain),
        "quality_score": float(final_quality_score),
        "validation_passed": final_passed,
        "validation_note": str(final_verdict.get("validation_note", "")),
        "evaluation_test_count": int(final_result.get("test_count", 0)),
        "evaluation_start": str(final_result.get("evaluation_start", "")),
        "evaluation_end": str(final_result.get("evaluation_end", "")),
        "evaluation_scheme": (
            "Nested chronological holdout: model and horizon were selected using "
            "pre-holdout history; this final holdout was evaluated once."
        ),
        "candidate_horizons_tested": len(candidates),
        "selection_passed_horizons": len(selection_passed),
        "validated_horizons": 1 if final_passed else 0,
        "news_model_status": str(
            selected.get("news_model_status")
            or final_result.get("news_model_status", "")
        ),
    })

    if final_passed:
        selected["status"] = (
            f"Independent holdout passed · {selected['horizon_months']}-month "
            f"forecast · {selected_model} · MAE improvement "
            f"{final_relative_gain:.1%} · directional accuracy "
            f"{final_directional:.1%}"
        )
    else:
        selected["status"] = (
            f"UNVALIDATED {selected['horizon_months']}-month model estimate · "
            f"{selected_model} · independent holdout: "
            f"{selected['validation_note']} · MAE improvement "
            f"{final_relative_gain:.1%} · directional accuracy "
            f"{final_directional:.1%}"
        )

    if risk_data is not None:
        selected["risk_assessment"] = calculate_stock_risk(
            risk_data,
            historical_prices=frame,
            benchmark_prices=benchmark_frame,
        )

    cache[cache_key] = selected
    if len(cache) > 120:
        for stale_key in list(cache.keys())[:-120]:
            cache.pop(stale_key, None)
    return selected


# ---------------------------------------------------------------------------
# Fundamental + market risk scoring
# ---------------------------------------------------------------------------
# All risk scores are oriented in the same direction: 0 = lower risk, 100 =
# higher risk. The 0-10 card displays one decimal; the companion 0-100 score
# is rounded to the nearest 10 points.
RISK_MODEL_VERSION = "1.1.0"
RISK_MIN_COVERAGE = 0.70

RISK_METRIC_WEIGHTS: dict[str, float] = {
    "debt_to_equity": 8.0,
    "interest_coverage": 7.0,
    "current_ratio": 5.0,
    "operating_cash_flow": 5.0,
    "free_cash_flow": 5.0,
    "revenue_growth": 6.0,
    "roe": 6.0,
    "roce": 6.0,
    "ebitda_margin": 6.0,
    "eps_growth": 6.0,
    "pe_ratio": 10.0,
    "beta": 7.5,
    "max_drawdown": 7.5,
    "promoter_pledging_pct": 10.0,
    "auditor_governance": 5.0,
}

RISK_METRIC_CATEGORIES: dict[str, str] = {
    "debt_to_equity": "Financial health",
    "interest_coverage": "Financial health",
    "current_ratio": "Financial health",
    "operating_cash_flow": "Financial health",
    "free_cash_flow": "Financial health",
    "revenue_growth": "Profitability and growth",
    "roe": "Profitability and growth",
    "roce": "Profitability and growth",
    "ebitda_margin": "Profitability and growth",
    "eps_growth": "Profitability and growth",
    "pe_ratio": "Valuation",
    "beta": "Market risk",
    "max_drawdown": "Market risk",
    "promoter_pledging_pct": "Ownership risk",
    "auditor_governance": "Governance",
}

RISK_METRIC_LABELS: dict[str, str] = {
    "debt_to_equity": "Debt-to-Equity",
    "interest_coverage": "Interest Coverage Ratio",
    "current_ratio": "Current Ratio",
    "operating_cash_flow": "Operating Cash Flow",
    "free_cash_flow": "Free Cash Flow",
    "revenue_growth": "Revenue Growth",
    "roe": "ROE",
    "roce": "ROCE",
    "ebitda_margin": "EBITDA Margin",
    "eps_growth": "EPS Growth",
    "pe_ratio": "P/E Ratio",
    "beta": "Beta",
    "max_drawdown": "Maximum Drawdown",
    "promoter_pledging_pct": "Promoter Pledging",
    "auditor_governance": "Auditor & Governance",
}

_FINANCIAL_SECTOR_TERMS = (
    "bank", "nbfc", "insurance", "lending", "microfinance",
    "credit institution", "financial institution",
)
_FINANCIAL_SECTOR_NOT_APPLICABLE = {
    "debt_to_equity", "interest_coverage", "current_ratio",
    "operating_cash_flow", "free_cash_flow",
}


def _normalise_key(value: Any) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _lookup_risk_value(data: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    """Look up common API/display aliases without mutating the supplied data."""
    normalised = {_normalise_key(key): value for key, value in data.items()}
    for name in names:
        key = _normalise_key(name)
        if key in normalised:
            return normalised[key]
    return None


def _as_fraction(value: Any) -> float:
    """Accept percentages as either 0.12 or 12; return a decimal fraction."""
    number = safe_num(value)
    if not np.isfinite(number):
        return np.nan
    return number / 100.0 if abs(number) > 1.0 else number


def _risk_interpolate(value: float, points: list[tuple[float, float]]) -> float:
    """Linearly interpolate a risk score between ordered (value, risk) points."""
    if not np.isfinite(value):
        return np.nan
    if value <= points[0][0]:
        return float(points[0][1])
    if value >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= value <= x1:
            ratio = (value - x0) / (x1 - x0)
            return float(y0 + ratio * (y1 - y0))
    return float(points[-1][1])


def _extract_close_series(prices: pd.DataFrame | pd.Series | None) -> pd.Series:
    if prices is None:
        return pd.Series(dtype=float)
    if isinstance(prices, pd.Series):
        series = prices.copy()
    elif isinstance(prices, pd.DataFrame):
        column = "Close" if "Close" in prices.columns else "close" if "close" in prices.columns else None
        if column is None:
            raise KeyError("Price history must contain a 'Close' column.")
        series = prices[column].copy()
    else:
        raise TypeError("Price history must be a pandas DataFrame or Series.")
    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[np.isfinite(series) & (series > 0)]
    return series.sort_index()


def _derive_max_drawdown(prices: pd.DataFrame | pd.Series | None) -> float:
    close = _extract_close_series(prices)
    if len(close) < 2:
        return np.nan
    drawdown = close / close.cummax() - 1.0
    return float(abs(drawdown.min()))


def _derive_beta(
    stock_prices: pd.DataFrame | pd.Series | None,
    benchmark_prices: pd.DataFrame | pd.Series | None,
    minimum_observations: int = 60,
) -> float:
    stock_close = _extract_close_series(stock_prices)
    benchmark_close = _extract_close_series(benchmark_prices)
    if stock_close.empty or benchmark_close.empty:
        return np.nan
    returns = pd.concat(
        [stock_close.pct_change().rename("stock"), benchmark_close.pct_change().rename("benchmark")],
        axis=1,
        join="inner",
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < minimum_observations:
        return np.nan
    market_variance = float(returns["benchmark"].var(ddof=1))
    if not np.isfinite(market_variance) or market_variance <= 0:
        return np.nan
    beta = float(returns["stock"].cov(returns["benchmark"]) / market_variance)
    return beta if np.isfinite(beta) else np.nan


def _governance_risk(data: Mapping[str, Any]) -> float:
    direct = _lookup_risk_value(
        data,
        ("auditor_governance_risk_0_100", "auditor_governance_risk", "governance_risk_0_100"),
    )
    if direct is not None:
        number = safe_num(direct)
        if np.isfinite(number) and 0 <= number <= 100:
            return float(number)
        return np.nan

    review_completed = _lookup_risk_value(
        data, ("governance_review_completed", "auditor_review_completed")
    )
    review_completed = str(review_completed).strip().lower() in {"true", "1", "yes", "y"}
    if not review_completed:
        return np.nan

    flags = [
        (("auditor_resigned", "auditor_resignation"), 30.0),
        (("qualified_audit_opinion", "auditor_qualified_opinion"), 35.0),
        (("internal_control_weakness", "material_weakness_in_controls"), 25.0),
        (("related_party_red_flags", "related_party_concerns"), 20.0),
        (("regulatory_or_fraud_action", "regulatory_action", "fraud_investigation"), 35.0),
    ]
    score = 5.0  # baseline review risk; absence of flags is not zero risk
    for aliases, penalty in flags:
        value = _lookup_risk_value(data, aliases)
        if str(value).strip().lower() in {"true", "1", "yes", "y"}:
            score += penalty
    count = safe_num(_lookup_risk_value(data, ("governance_red_flags_count",)))
    if np.isfinite(count) and count > 0:
        score += min(count, 5.0) * 10.0
    return float(min(100.0, score))


def _metric_risk_score(metric: str, value: Any, data: Mapping[str, Any]) -> float:
    number = safe_num(value)
    if not np.isfinite(number):
        return np.nan

    if metric == "debt_to_equity":
        if number < 0:  # commonly signals negative shareholder equity
            return 100.0
        return _risk_interpolate(number, [(0, 5), (0.25, 10), (0.5, 20), (1, 40), (2, 65), (3, 80), (5, 95)])

    if metric == "interest_coverage":
        if number < 0:
            return 100.0
        return _risk_interpolate(number, [(0, 100), (0.5, 95), (1, 85), (1.5, 75), (2, 60), (3, 40), (5, 20), (8, 10), (12, 5)])

    if metric == "current_ratio":
        if number < 0:
            return 100.0
        return _risk_interpolate(number, [(0, 100), (0.5, 90), (0.75, 75), (1, 60), (1.25, 45), (1.5, 30), (2, 18), (3, 10), (5, 10)])

    if metric in {"operating_cash_flow", "free_cash_flow"}:
        margin_key = "operating_cash_flow_margin" if metric == "operating_cash_flow" else "free_cash_flow_margin"
        margin = _lookup_risk_value(data, (margin_key,))
        if margin is not None and np.isfinite(safe_num(margin)):
            fraction = _as_fraction(margin)
            return _risk_interpolate(fraction, [(-0.3, 100), (-0.1, 90), (0, 65), (0.05, 40), (0.1, 25), (0.2, 10)])
        # Absolute cash amounts are not comparable across company sizes. In the
        # absence of revenue, use only the sign, not the size of the cash flow.
        if number < 0:
            return 90.0 if metric == "free_cash_flow" else 85.0
        if number == 0:
            return 65.0
        return 20.0 if metric == "free_cash_flow" else 25.0

    if metric in {"revenue_growth", "eps_growth"}:
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.5, 100), (-0.2, 95), (-0.1, 80), (0, 60), (0.05, 40), (0.1, 25), (0.2, 10), (0.4, 5)])

    if metric == "roe":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.1, 95), (0, 80), (0.05, 65), (0.1, 45), (0.15, 25), (0.2, 15), (0.3, 10), (0.4, 8)])

    if metric == "roce":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.1, 95), (0, 85), (0.05, 70), (0.1, 50), (0.15, 30), (0.2, 15), (0.3, 10), (0.4, 8)])

    if metric == "ebitda_margin":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.05, 95), (0, 85), (0.05, 70), (0.1, 50), (0.15, 35), (0.2, 20), (0.3, 10), (0.4, 5)])

    if metric == "pe_ratio":
        if number <= 0:
            return 95.0  # loss-making / unusable P/E is treated as a warning
        return _risk_interpolate(number, [(0, 95), (5, 10), (10, 15), (15, 25), (20, 35), (25, 45), (35, 60), (50, 75), (75, 90), (100, 95)])

    if metric == "beta":
        return _risk_interpolate(abs(number), [(0, 5), (0.5, 10), (0.8, 20), (1, 30), (1.2, 45), (1.5, 65), (2, 85), (3, 100)])

    if metric == "max_drawdown":
        fraction = abs(_as_fraction(number))
        return _risk_interpolate(fraction, [(0, 5), (0.05, 10), (0.1, 20), (0.15, 30), (0.2, 40), (0.3, 60), (0.4, 80), (0.5, 95), (0.7, 100)])

    if metric == "promoter_pledging_pct":
        fraction = _as_fraction(number)
        if fraction < 0:
            return np.nan
        return _risk_interpolate(fraction, [(0, 5), (0.01, 15), (0.05, 30), (0.1, 45), (0.2, 65), (0.3, 80), (0.5, 95), (0.75, 100), (1, 100)])

    if metric == "auditor_governance":
        return number if 0 <= number <= 100 else np.nan

    return np.nan


def _risk_level(score_100: float | None) -> str:
    if score_100 is None or not np.isfinite(score_100):
        return "INSUFFICIENT DATA"
    if score_100 <= 20:
        return "VERY LOW RISK"
    if score_100 <= 40:
        return "LOW RISK"
    if score_100 <= 60:
        return "MODERATE RISK"
    if score_100 <= 80:
        return "HIGH RISK"
    return "VERY HIGH RISK"


def calculate_stock_risk(
    fundamentals: Mapping[str, Any],
    historical_prices: pd.DataFrame | pd.Series | None = None,
    benchmark_prices: pd.DataFrame | pd.Series | None = None,
    sector: str | None = None,
    min_coverage: float = RISK_MIN_COVERAGE,
) -> dict[str, Any]:
    """Calculate an explainable fundamental + market risk score.

    Parameters
    ----------
    fundamentals:
        Mapping containing the 15 risk inputs. Growth, ROE, ROCE, EBITDA margin,
        drawdown and promoter pledge accept either decimal fractions (0.12 =
        12%) or percentage numbers (12 = 12%). Operating/free cash flow should
        be absolute amounts; optional *_margin values make those two scores
        more comparable across companies.
    historical_prices:
        Optional stock price history with a Close column (or a Close Series).
        Used to derive maximum drawdown when it is not explicitly supplied.
    benchmark_prices:
        Optional benchmark history. Beta is derived from aligned daily returns
        when at least 60 paired observations are available and beta is absent.
    sector:
        Optional sector override. Banks, NBFCs and insurers exclude the five
        conventional industrial leverage/liquidity/cash-flow metrics by default.
    min_coverage:
        Minimum weighted data coverage required for an official score.

    Returns
    -------
    A JSON-serialisable dictionary. The raw weighted score is retained to two
    decimals internally; the card displays it to one decimal on a 0-10 scale.
    The companion 0-100 headline score is rounded to a multiple of 10. Low
    coverage returns a
    provisional score but no official score or risk label.
    """
    if not isinstance(fundamentals, Mapping):
        raise TypeError("fundamentals must be a mapping of metric names to values.")
    if not 0 < float(min_coverage) <= 1:
        raise ValueError("min_coverage must be greater than 0 and at most 1.")

    data = dict(fundamentals)
    sector_value = sector if sector is not None else _lookup_risk_value(data, ("sector", "industry"))
    sector_text = str(sector_value or "").strip().lower()
    is_financial_sector = any(term in sector_text for term in _FINANCIAL_SECTOR_TERMS)
    exclude_financial_ratios = is_financial_sector and str(
        _lookup_risk_value(data, ("exclude_standard_financial_ratios",))
    ).strip().lower() not in {"false", "0", "no"}

    aliases: dict[str, tuple[str, ...]] = {
        "debt_to_equity": ("debt_to_equity", "debt_equity", "debt/equity", "debt to equity"),
        "interest_coverage": ("interest_coverage", "interest_coverage_ratio", "interest coverage ratio"),
        "current_ratio": ("current_ratio", "current ratio"),
        "operating_cash_flow": ("operating_cash_flow", "operating cash flow", "ocf"),
        "free_cash_flow": ("free_cash_flow", "free cash flow", "fcf"),
        "revenue_growth": ("revenue_growth", "revenue growth", "sales_growth"),
        "roe": ("roe", "return_on_equity", "return on equity"),
        "roce": ("roce", "return_on_capital_employed", "return on capital employed"),
        "ebitda_margin": ("ebitda_margin", "ebitda margin"),
        "eps_growth": ("eps_growth", "eps growth", "earnings_per_share_growth"),
        "pe_ratio": ("pe_ratio", "p/e", "pe", "price_earnings"),
        "beta": ("beta",),
        "max_drawdown": ("max_drawdown", "maximum_drawdown", "maximum drawdown"),
        "promoter_pledging_pct": ("promoter_pledging_pct", "promoter_pledging", "promoter pledging", "pledged_promoter_holding_pct"),
    }

    metric_values: dict[str, Any] = {
        metric: _lookup_risk_value(data, names)
        for metric, names in aliases.items()
    }
    # Provider payloads often include a key with NaN/None rather than omitting
    # the key. Derive from price history whenever the supplied value is not a
    # finite number; testing only `is None` silently blocked both fallbacks.
    if not np.isfinite(safe_num(metric_values["max_drawdown"])):
        derived_drawdown = _derive_max_drawdown(historical_prices)
        metric_values["max_drawdown"] = derived_drawdown if np.isfinite(derived_drawdown) else None
    # Prefer a beta computed from aligned stock/benchmark closes. A vendor beta
    # is only the fallback when there are not enough paired observations.
    derived_beta = _derive_beta(historical_prices, benchmark_prices)
    if np.isfinite(derived_beta):
        metric_values["beta"] = derived_beta
    elif not np.isfinite(safe_num(metric_values["beta"])):
        metric_values["beta"] = None
    governance_score = _governance_risk(data)
    metric_values["auditor_governance"] = governance_score if np.isfinite(governance_score) else None

    metric_scores: dict[str, dict[str, Any]] = {}
    available_weight = 0.0
    eligible_weight = 0.0
    weighted_risk_sum = 0.0
    category_numerators: dict[str, float] = {}
    category_denominators: dict[str, float] = {}

    for metric, weight in RISK_METRIC_WEIGHTS.items():
        value = metric_values.get(metric)
        if exclude_financial_ratios and metric in _FINANCIAL_SECTOR_NOT_APPLICABLE:
            metric_scores[metric] = {
                "label": RISK_METRIC_LABELS[metric], "value": None,
                "risk_score": None, "weight": weight,
                "status": "not_applicable_for_financial_sector",
            }
            continue

        eligible_weight += weight
        score = _metric_risk_score(metric, value, data) if value is not None else np.nan
        if np.isfinite(score):
            available_weight += weight
            weighted_risk_sum += float(score) * weight
            category = RISK_METRIC_CATEGORIES[metric]
            category_numerators[category] = category_numerators.get(category, 0.0) + float(score) * weight
            category_denominators[category] = category_denominators.get(category, 0.0) + weight
            status = "scored"
            score_value: float | None = round(float(score), 2)
        else:
            status = "missing_or_invalid"
            score_value = None

        metric_scores[metric] = {
            "label": RISK_METRIC_LABELS[metric],
            "value": None if value is None or not np.isfinite(safe_num(value)) else float(safe_num(value)),
            "risk_score": score_value,
            "weight": weight,
            "status": status,
        }

    coverage = available_weight / eligible_weight if eligible_weight > 0 else 0.0
    provisional_raw = weighted_risk_sum / available_weight if available_weight > 0 else np.nan
    enough_data = coverage >= float(min_coverage) and np.isfinite(provisional_raw)

    def round_to_ten(number: float) -> int:
        return int(min(100, max(0, math.floor(number / 10.0 + 0.5) * 10)))

    provisional_rounded = round_to_ten(provisional_raw) if np.isfinite(provisional_raw) else None
    official_rounded = provisional_rounded if enough_data else None
    # Preserve fine-grained differences on the 0-10 card. The separate 0-100
    # headline score remains rounded to the user's requested 10-point bands.
    provisional_score_10 = round(float(provisional_raw) / 10.0, 2) if np.isfinite(provisional_raw) else None
    official_score_10 = provisional_score_10 if enough_data else None
    official_risk_level = _risk_level(provisional_raw) if enough_data else _risk_level(None)
    category_scores = {
        category: round(numerator / category_denominators[category], 2)
        for category, numerator in category_numerators.items()
        if category_denominators.get(category, 0) > 0
    }

    contributors = []
    for metric, details in metric_scores.items():
        score = details.get("risk_score")
        if score is not None:
            contributors.append({
                "metric": metric,
                "label": details["label"],
                "risk_score": score,
                "weight": details["weight"],
                "weighted_risk_points": round(score * details["weight"] / max(available_weight, 1e-12), 2),
            })
    contributors.sort(key=lambda item: item["weighted_risk_points"], reverse=True)

    missing_metrics = [
        details["label"] for details in metric_scores.values()
        if details["status"] == "missing_or_invalid"
    ]
    excluded_metrics = [
        details["label"] for details in metric_scores.values()
        if details["status"] == "not_applicable_for_financial_sector"
    ]

    return {
        "model_version": RISK_MODEL_VERSION,
        "risk_score_raw_100": round(float(provisional_raw), 2) if np.isfinite(provisional_raw) else None,
        "risk_score_100": official_rounded,
        "risk_score_10": official_score_10,
        "risk_score_rounded_10": round(official_rounded / 10.0, 1) if official_rounded is not None else None,
        "provisional_score_100": provisional_rounded,
        "provisional_score_10": provisional_score_10,
        "provisional_score_rounded_10": round(provisional_rounded / 10.0, 1) if provisional_rounded is not None else None,
        "risk_level": official_risk_level,
        "assessment_status": "ASSESSED" if enough_data else "INSUFFICIENT_DATA",
        "coverage_pct": round(coverage * 100.0, 1),
        "minimum_coverage_pct": round(float(min_coverage) * 100.0, 1),
        "metrics_available": sum(1 for item in metric_scores.values() if item["status"] == "scored"),
        "metrics_expected": sum(1 for item in metric_scores.values() if item["status"] != "not_applicable_for_financial_sector"),
        "sector": str(sector_value or "Not specified"),
        "financial_sector_adjustment": bool(exclude_financial_ratios),
        "category_scores": category_scores,
        "metric_scores": metric_scores,
        "top_risk_contributors": contributors[:5],
        "missing_metrics": missing_metrics,
        "sector_excluded_metrics": excluded_metrics,
        "scoring_note": (
            "Higher scores indicate higher risk. The 0-10 card shows the weighted raw score to one decimal; "
            "the companion 0-100 score is rounded to the nearest 10. Missing data is excluded and "
            "remaining weights are renormalised; coverage is shown separately. "
            "A provisional score is not presented as an official score when coverage is below the threshold."
        ),
    }


def _risk_card_palette(score_100: float | None, assessed: bool) -> dict[str, str]:
    """Return a severity-matched colour palette for the complete risk card.

    The same score bands as ``_risk_level`` drive the accent, left border and
    background. This keeps the card's colour semantics consistent with its
    displayed risk classification.
    """
    if not assessed or score_100 is None or not np.isfinite(score_100):
        return {
            "accent": "#94A3B8",
            "border": "#94A3B8",
            "background_start": "#1B2A39",
            "background_end": "#172432",
        }

    score = min(100.0, max(0.0, float(score_100)))
    if score <= 20:
        return {
            "accent": "#34D399",
            "border": "#34D399",
            "background_start": "#10352E",
            "background_end": "#102D37",
        }
    if score <= 40:
        return {
            "accent": "#2DD4BF",
            "border": "#2DD4BF",
            "background_start": "#0F343A",
            "background_end": "#102C3B",
        }
    if score <= 60:
        return {
            "accent": "#FBBF24",
            "border": "#FBBF24",
            "background_start": "#382D16",
            "background_end": "#292B2B",
        }
    if score <= 80:
        return {
            "accent": "#FB923C",
            "border": "#FB923C",
            "background_start": "#3A261A",
            "background_end": "#2C2730",
        }
    return {
        "accent": "#FB7185",
        "border": "#FB7185",
        "background_start": "#3B1F2A",
        "background_end": "#292330",
    }


def _risk_card_display_fields(
    risk_result: Mapping[str, Any],
    stock_name: str,
    ticker: str,
) -> dict[str, str]:
    """Build escaped display fields and severity colours for the risk card."""
    status = str(risk_result.get("assessment_status", "INSUFFICIENT_DATA"))
    score = risk_result.get("risk_score_10")
    provisional = risk_result.get("provisional_score_10")
    coverage = safe_num(risk_result.get("coverage_pct", 0))
    coverage = coverage if np.isfinite(coverage) else 0.0
    label = str(risk_result.get("risk_level", "INSUFFICIENT DATA"))

    score_label = "RISK SCORE"
    if status == "ASSESSED" and score is not None:
        score_value = safe_num(score)
        score_text = f"{score_value:.1f}/10" if np.isfinite(score_value) else "--/10"
        raw_score = safe_num(risk_result.get("risk_score_raw_100"))
        if not np.isfinite(raw_score) and np.isfinite(score_value):
            raw_score = score_value * 10.0
        palette = _risk_card_palette(raw_score, assessed=True)
        headline = label
        subline = (
            f"{int(risk_result.get('metrics_available', 0))}/"
            f"{int(risk_result.get('metrics_expected', 0))} inputs scored · "
            f"{coverage:.0f}% weighted data coverage"
        )
    else:
        provisional_value = safe_num(provisional)
        has_provisional_score = np.isfinite(provisional_value)
        # Keep the provisional number visible, but label it explicitly. The
        # assessment remains incomplete and uses the neutral palette until the
        # minimum evidence threshold is met; this is not an official rating.
        score_label = "PROVISIONAL SCORE" if has_provisional_score else "RISK SCORE"
        score_text = f"{provisional_value:.1f}/10" if has_provisional_score else "--/10"
        palette = _risk_card_palette(None, assessed=False)
        headline = "ASSESSMENT INCOMPLETE"
        subline = (
            f"{int(risk_result.get('metrics_available', 0))}/"
            f"{int(risk_result.get('metrics_expected', 0))} inputs scored · "
            f"{coverage:.0f}% weighted data coverage"
        )

    return {
        "stock_name": html_escape(str(stock_name), quote=True),
        "ticker": html_escape(str(ticker), quote=True),
        "headline": html_escape(headline, quote=True),
        "subline": html_escape(subline, quote=True),
        "score_label": html_escape(score_label, quote=True),
        "score": html_escape(score_text, quote=True),
        **palette,
    }


def render_risk_card_markup(
    risk_result: Mapping[str, Any],
    stock_name: str = "Stock",
    ticker: str = "",
) -> str:
    """Return a compact in-page risk card fragment (no iframe/document wrapper)."""
    fields = _risk_card_display_fields(risk_result, stock_name, ticker)
    return f"""<div class=\"sv-risk-summary-shell\">
  <section class=\"sv-risk-summary-card\" aria-label=\"Stock risk score\" style=\"--sv-risk-summary-accent:{fields['accent']};--sv-risk-summary-border:{fields['border']};--sv-risk-summary-bg-start:{fields['background_start']};--sv-risk-summary-bg-end:{fields['background_end']}\">
    <div class=\"sv-risk-summary-left\">
      <div class=\"sv-risk-summary-eyebrow\">RISK VIEW</div>
      <div class=\"sv-risk-summary-headline\">{fields['headline']}</div>
      <div class=\"sv-risk-summary-subline\">{fields['stock_name']} · {fields['subline']}</div>
    </div>
    <div class=\"sv-risk-summary-right\">
      <div class=\"sv-risk-summary-label\">{fields['score_label']}</div>
      <div class=\"sv-risk-summary-score\">{fields['score']}</div>
      <div class=\"sv-risk-summary-ticker\">{fields['ticker']}</div>
    </div>
  </section>
</div>"""


def render_risk_card_html(
    risk_result: Mapping[str, Any],
    stock_name: str = "Stock",
    ticker: str = "",
) -> str:
    """Render the compact risk card as a standalone HTML document."""
    markup = render_risk_card_markup(risk_result, stock_name=stock_name, ticker=ticker)
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>{html_escape(str(stock_name), quote=True)} · Risk View</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ width: 100%; min-height: 0; margin: 0; padding: 0; background: transparent; overflow: hidden; }}
  body {{ font-family: Inter, Arial, sans-serif; color: #f6fbff; }}
  .sv-risk-summary-shell {{ width: 560px; max-width: 100%; margin: 0; }}
  .sv-risk-summary-card {{ width: 100%; min-height: 92px; padding: 12px 16px; display: flex; align-items: center; justify-content: space-between; gap: 14px; border-left: 4px solid var(--sv-risk-summary-border, #27b9e6); border-radius: 11px; background: linear-gradient(110deg, var(--sv-risk-summary-bg-start, #102e3d) 0%, var(--sv-risk-summary-bg-end, #102a39) 100%); box-shadow: 0 7px 18px rgba(0,0,0,.16); }}
  .sv-risk-summary-left {{ min-width: 0; }}
  .sv-risk-summary-eyebrow, .sv-risk-summary-label {{ color: #a9c0ce; font-size: 10px; letter-spacing: 1.3px; font-weight: 800; }}
  .sv-risk-summary-eyebrow {{ margin-bottom: 6px; }}
  .sv-risk-summary-headline {{ color: var(--sv-risk-summary-accent); font-size: 23px; line-height: 1.08; font-weight: 900; }}
  .sv-risk-summary-subline {{ color: #c0d1dc; font-size: 11px; line-height: 1.35; margin-top: 7px; }}
  .sv-risk-summary-right {{ text-align: right; flex: 0 0 auto; }}
  .sv-risk-summary-label {{ margin-bottom: 3px; }}
  .sv-risk-summary-score {{ color: #fff; font-size: 38px; line-height: 1.05; font-weight: 900; letter-spacing: -1.5px; white-space: nowrap; }}
  .sv-risk-summary-ticker {{ color: #91aebb; font-size: 9px; margin-top: 3px; }}
  @media (max-width: 560px) {{
    .sv-risk-summary-card {{ min-height: 86px; padding: 11px 12px; gap: 9px; }}
    .sv-risk-summary-eyebrow, .sv-risk-summary-label {{ font-size: 9px; }}
    .sv-risk-summary-headline {{ font-size: 18px; }}
    .sv-risk-summary-subline {{ font-size: 9px; line-height: 1.3; }}
    .sv-risk-summary-score {{ font-size: clamp(25px, 7vw, 32px); }}
  }}
</style>
</head>
<body>{markup}</body>
</html>"""


def assess_and_render_stock_risk(
    fundamentals: Mapping[str, Any],
    historical_prices: pd.DataFrame | pd.Series | None = None,
    benchmark_prices: pd.DataFrame | pd.Series | None = None,
    stock_name: str = "Stock",
    ticker: str = "",
    sector: str | None = None,
    min_coverage: float = RISK_MIN_COVERAGE,
) -> tuple[dict[str, Any], str]:
    """Convenience helper returning the risk JSON and its HTML display card."""
    result = calculate_stock_risk(
        fundamentals,
        historical_prices=historical_prices,
        benchmark_prices=benchmark_prices,
        sector=sector,
        min_coverage=min_coverage,
    )
    return result, render_risk_card_html(result, stock_name=stock_name, ticker=ticker)
