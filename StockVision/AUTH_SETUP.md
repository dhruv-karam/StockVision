# Google sign-in setup

The Streamlit app uses Streamlit's native OpenID Connect flow
(`st.login()` and `st.user`) and requires the `[auth]` settings below.

Personal watchlists, alerts, notes, and preferences are keyed by
the authenticated Google subject.

## 1. Create a Google OAuth client

1. Create or select a Google Cloud project.
2. Configure the OAuth consent screen for the intended audience.
3. Create an OAuth client ID with application type **Web application**.
4. Add the exact Streamlit callback URL to **Authorized redirect URIs**:
   - Local development: `http://localhost:8501/oauth2callback`
   - Hosted deployment: `https://YOUR_PUBLIC_HOST/oauth2callback`
5. Save the client ID and client secret securely.

The redirect URI must match the URL used by the browser, including
scheme, hostname, port, and path.

Do not use the local callback for a hosted deployment.

## 2. Add Streamlit secrets

Copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and replace every placeholder:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "REPLACE_WITH_A_LONG_RANDOM_SECRET"
client_id = "YOUR_GOOGLE_OAUTH_CLIENT_ID"
client_secret = "YOUR_GOOGLE_OAUTH_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
