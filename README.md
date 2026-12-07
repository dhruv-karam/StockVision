# StockVision AI

StockVision AI is a Streamlit application for researching Indian equities. It combines market dashboards, company and index exploration, technical indicators, fundamental metrics, quantitative analysis, ML-based forecasts, valuation scenarios, risk tools, watchlists, alerts, and news context.

> **Research tool, not investment advice.** Market data may be delayed, incomplete, or unavailable. Forecasts are estimates, not guarantees. Verify prices and company filings with the relevant exchange and issuer before making decisions.

## Requirements

- Python 3.11.
- Network access to the configured market-data and news providers.
- A Google OAuth client for authenticated user workspaces.

## Run locally

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure Google sign-in before starting the application.

Follow [AUTH_SETUP.md](AUTH_SETUP.md), or copy the secrets template:

```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Add your own Google OAuth credentials to `.streamlit/secrets.toml`.

Launch the application:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally:

http://localhost:8501

Sign in with your configured Google account.

## Configuration

| Setting | Purpose |
| --- | --- |
| `[auth]` in `.streamlit/secrets.toml` | Google OpenID Connect configuration required by `st.login()`. |
| `MFAPIS_API_KEY` | Optional partner market-data API key. |
| `STOCKVISION_PARTNER_API_BASE` | Optional partner API base URL. |
| `STOCKVISION_DB` | SQLite path used by the authenticated application. Defaults to `stockvision.db` in the working directory. |
| `STOCKVISION_DATA_PROVIDER` | Market-data provider selection configured in `config.py`. |

Never commit `.streamlit/secrets.toml`, OAuth client secrets, API keys, or production database files.

For hosted deployments, mount a persistent writable volume for `STOCKVISION_DB`. Local container storage may be ephemeral.

## Market data

The application currently uses Yahoo Finance through `yfinance` as its public fallback.

This is an unofficial data source and may be delayed, rate-limited, incomplete, or changed without notice.

The application history paths and reusable market-data adapter use raw, unadjusted OHLCV bars consistently.

Always verify important prices and financial information against official exchange and company sources.

## Repository structure

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit application, page rendering, UI helpers, and data orchestration. |
| `market_data.py` | Symbol normalization, market-data retrieval, freshness metadata, and OHLCV quality checks. |
| `technical.py` | Technical indicators, chart patterns, trend states, and technical summaries. |
| `fundamentals.py` | Financial-statement normalization, ratios, growth, and financial-health summaries. |
| `quant_engine.py` | Risk metrics, forecast datasets, walk-forward evaluation, strategy, and position-sizing helpers. |
| `ml_model.py` | ML feature engineering, chronological validation, model selection, and forecast verdicts. |
| `valuation.py` | DCF, multiple-based valuation scenarios, sensitivity analysis, and trade calculations. |
| `intelligence.py` | News parsing, sentiment analysis, and multi-factor stock scanning. |
| `stockvision_database.py` | SQLite repository for authenticated user data. |
| `stockvision_watchlist_ui.py` | Watchlist picker UI helpers. |
| `ui_compat.py` | Streamlit compatibility helpers. |
| `config.py` | Shared application defaults and engine settings. |
| `.streamlit/config.toml` | Streamlit server and interface settings. |
| `tests/` | Automated tests. |

## Database and user data

`stockvision_database.py` is the application's persistence layer.

It manages authenticated user records, including:

- Watchlists and watchlist items.
- Price alerts.
- Research notes.
- Application preferences.
- User profile information.

Each user's personal records are associated with their authenticated Google subject.

Older unscoped personal tables are archived with the `legacy_unscoped_v1_` prefix rather than automatically assigned to the first authenticated user.

This protects account boundaries because the original ownership of older records may not be verifiable.

Review archived data carefully before performing any manual migration.

Keep the SQLite database and its backups private.

## Forecast validation

The ML workflow uses nested chronological evaluation.

Candidate estimators and the 3–12 month recommendation horizon are selected using development observations whose forward-return labels end before the final test window.

The selected estimator and horizon are then evaluated once on the untouched final holdout.

A horizon is skipped when there is insufficient history to form both periods.

A forecast is marked validated only when the final holdout MAE beats the zero-return baseline and directional accuracy exceeds 50%.

These are historical diagnostics, not guarantees of future performance.

## Running tests

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the test suite:

```bash
python -m pytest -q
```

Compile Python source:

```bash
python -m compileall -q .
```

The test suite uses synthetic OHLCV data for calculation checks. It does not fabricate market prices in the application or require live provider access.

GitHub Actions runs compilation and automated tests on pushes and pull requests.

## Security and deployment checklist

- Keep Streamlit XSRF protection enabled.
- Use HTTPS for hosted deployments.
- Register the exact `/oauth2callback` redirect URI with Google.
- Store OAuth and provider credentials in the deployment's secret manager.
- Never commit private credentials.
- Store SQLite data on persistent, writable storage.
- Back up the database regularly.
- Keep database files and backups private.
- Validate provider timestamps and market-data quality.
- Treat model metrics as historical diagnostics, not proof of future trading performance.

## Development principles

- Keep SQL and transaction logic in `stockvision_database.py`.
- Keep market-data retrieval in the market-data layer.
- Keep quantitative calculations in focused engine modules.
- Keep UI rendering separate from business logic where possible.
- Add tests when changing forecasting, financial calculations, or database behavior.
- Prefer incremental refactoring with regression tests over rewriting the entire application.
