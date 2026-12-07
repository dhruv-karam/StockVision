"""STOCKVISION AI forecasting and recommendation engine.

Keep this module beside app.py in the repository. It contains the feature
engineering, time-ordered model training, holdout validation, model selection,
and return-to-action mapping. It intentionally has no Streamlit dependency.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "1.1.0"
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
    cache_key = (
        f"ml-rec-v{MODEL_VERSION}|{symbol}|{stamp}|{close:.4f}|"
        f"{len(frame)}|{bool(news_features is not None)}"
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

    cache[cache_key] = selected
    if len(cache) > 120:
        for stale_key in list(cache.keys())[:-120]:
            cache.pop(stale_key, None)
    return selected

