# Google sign-in setup

The Streamlit app uses Streamlit's native OpenID Connect flow (`st.login()` and `st.user`) and requires the `[auth]` settings below. Personal watchlists, alerts, notes, and preferences are keyed by the authenticated Google subject.

## 1. Create a Google OAuth client

1. Create or select a Google Cloud project.
2. Configure the OAuth consent screen for the intended audience.
3. Create an OAuth client ID with application type **Web application**.
4. Add the exact Streamlit callback URL to **Authorized redirect URIs**:
   - Local development: `http://localhost:8501/oauth2callback`
   - Hosted deployment: `https://YOUR_PUBLIC_HOST/oauth2callback`
5. Save the client ID and client secret securely.

The redirect URI must match the URL used by the browser, including scheme, hostname, port, and path. Do not use the local callback for a hosted deployment.

## 2. Add Streamlit secrets

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace every placeholder:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "REPLACE_WITH_A_LONG_RANDOM_SECRET"
client_id = "YOUR_GOOGLE_OAUTH_CLIENT_ID"
client_secret = "YOUR_GOOGLE_OAUTH_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

Generate a strong cookie secret locally, for example:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Keep `.streamlit/secrets.toml` out of Git. The repository's `.gitignore` already excludes it. For Streamlit Community Cloud or another hosted platform, enter the same TOML values in that platform's secrets/settings interface instead of uploading a local secrets file.

## 3. Run and verify

Install the packages and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app should show a Google sign-in screen before loading personal workspace data. After signing in, verify that the user-specific watchlist and settings load.

## 4. Production deployment

- Use HTTPS and set `redirect_uri` to the public deployment callback URL.
- Add that exact callback URL to the Google OAuth client's authorized redirect URIs.
- Configure secrets through the hosting platform's secret manager.
- Set `STOCKVISION_DB` to a file on persistent writable storage. SQLite data stored only in an ephemeral container filesystem can be lost during a redeploy.
- Restrict access to the database and its backups; they contain user-owned research data.
- Do not disable Streamlit's XSRF protection to work around proxy or iframe issues. Correct the proxy/host configuration instead.

The app currently requires these five auth keys: `redirect_uri`, `cookie_secret`, `client_id`, `client_secret`, and `server_metadata_url`.
