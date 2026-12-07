# StockVision AI

StockVision AI is a Streamlit application for researching Indian equities. It combines market dashboards, company and index exploration, technical indicators, fundamental metrics, quantitative analysis, ML-based forecasts, valuation scenarios, risk tools, watchlists, alerts, and news context.

> **Research tool, not investment advice.** Market data may be delayed, incomplete, or unavailable. Forecasts are estimates, not guarantees. Verify prices and company filings with the relevant exchange and issuer before making decisions.

## Requirements

- Python 3.11 (the checked-in dev container uses Python 3.11).
- Network access to the configured market-data/news providers.
- A Google OAuth client for the authenticated Streamlit workspace.

## Run locally

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure Google sign-in before starting the application. Follow [AUTH_SETUP.md](AUTH_SETUP.md), or copy the tracked template and fill in your own credentials:

```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then launch:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501) and sign in with the configured Google account.

## Configuration

| Setting | Purpose |
| --- | --- |
| `[auth]` in `.streamlit/secrets.toml` | Google OpenID Connect settings required by `st.login()`. |
| `MFAPIS_API_KEY` | Optional partner market-data API key. It can be set as an environment variable or Streamlit secret. |
| `STOCKVISION_PARTNER_API_BASE` | Optional partner API base URL; defaults to the provider configured in `app.py`. |
| `STOCKVISION_DB` | SQLite path used by the authenticated app database; defaults to `stockvision.db` in the working directory. |

Do not commit `.streamlit/secrets.toml`, OAuth client secrets, API keys, or production database files. For hosted deployments, mount a persistent writable volume for `STOCKVISION_DB`; local container storage may be ephemeral.

The application currently uses Yahoo Finance through `yfinance` as its public fallback. This is an unofficial source and can be delayed, rate-limited, or changed without notice. The primary app history paths and reusable market-data adapter use raw (unadjusted) OHLCV bars consistently. Optional partner data may be available when configured.

## Repository map

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit app shell, page rendering, UI helpers, and some data-provider orchestration. |
| `market_data.py` | Reusable symbol normalization, market-data retrieval, freshness metadata, and OHLCV quality checks. |
| `technical.py` | Technical indicators, patterns, trend states, and technical summaries. |
| `fundamentals.py` | Financial-statement normalization, ratios, growth, and financial-health summaries. |
| `quant_engine.py` | Risk metrics, supervised forecast datasets, walk-forward evaluation, strategy and position-sizing helpers. |
| `ml_model.py` | ML feature engineering, chronological holdout training, model selection, and forecast verdicts. |
| `valuation.py` | DCF, multiple-based scenarios, valuation sensitivity, and trade-level calculations. |
| `intelligence.py` | News parsing/sentiment and multi-factor stock scanning. |
| `stockvision_database.py` | The authenticated app's SQLite repository and owner-scoped user records. |
| `stockvision_watchlist_ui.py` | Watchlist picker UI helpers. |
| `config.py` | Shared defaults and application settings for the modular engines. |

**Persistence note:** `storage.py` is a separate, older storage implementation with its own schema and default database path. The current Streamlit app imports `stockvision_database.py`, not `storage.py`. Do not mix the two APIs or assume their database files contain the same records; consolidate or explicitly migrate before building new features on `storage.py`. On the first authenticated-schema migration, the app now renames older unscoped personal tables to `legacy_unscoped_v1_*` rather than dropping them. Those rows are not automatically assigned to a Google account because their original ownership cannot be verified.

**Architecture note:** `app.py` is still a large module and contains some legacy calculations/provider code that overlaps with the reusable engine modules. New business logic should be added to the focused modules and called by thin UI renderers. A future refactor should migrate existing logic incrementally, with parity tests, rather than rewriting the whole app in one change.

## Forecast validation

The ML workflow uses a nested chronological evaluation. Candidate estimators and the 3–12 month recommendation horizon are selected using development observations whose forward-return labels end before the final test window. The chosen estimator/horizon is then evaluated once on the untouched final holdout. A horizon is skipped when there is insufficient history to form both periods. A forecast is marked validated only when the final holdout MAE beats the zero-return baseline and directional accuracy exceeds 50%; these are historical diagnostics, not guarantees of future performance.

## Tests

Install the development dependencies and run the deterministic engine checks:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The test suite uses synthetic OHLCV only for calculation checks; it does not fabricate market prices in the application or require live provider access. GitHub Actions runs the same test command on pushes and pull requests.

## Security and deployment checklist

- Keep Streamlit XSRF protection enabled. The checked-in dev-container command relies on Streamlit's secure defaults.
- Configure an HTTPS deployment URL and register its exact `/oauth2callback` redirect URI with Google.
- Store OAuth and provider credentials in the deployment's secret manager, not source control.
- Persist the SQLite file on durable storage and back it up.
- Keep the database private; do not publish it as a static artifact.
- Validate provider timestamps and data quality before relying on derived metrics.
- Treat model metrics as historical diagnostics, not proof of future trading performance.
