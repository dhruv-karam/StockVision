"""Private STOCKVISION gateway for normalized MCX feed messages.

Run on an approved server with the static source IP mapped by MCX. This service
is the authenticated bridge between a separately implemented MCX protocol
reader/decoder and the Streamlit application. It does NOT guess MCX packet
framing or field offsets; the decoder must follow the exact specification that
MCX supplies after onboarding.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

import mcx_datafeed as store


class MCXGatewayHandler(BaseHTTPRequestHandler):
    server_version = "STOCKVISION-MCX-Gateway/0.1"

    def _authorized(self) -> bool:
        required = str(os.getenv("STOCKVISION_MCX_GATEWAY_TOKEN", "")).strip()
        supplied = str(self.headers.get("Authorization", ""))
        if not required:
            return False
        expected = f"Bearer {required}"
        return hmac.compare_digest(supplied, expected)

    def _send(self, code: int, payload: dict):
        body = json.dumps(payload, default=str, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        query = parse_qs(parsed.query)
        if path == "/v1/health":
            status = store.feed_status()
            self._send(200, {"provider": "MCX Direct Exchange Data Feed", **status})
            return
        if path == "/v1/contracts":
            items = store.search_contracts(
                str(query.get("q", [""])[0]),
                int(query.get("limit", [100])[0]),
                str(query.get("active", ["true"])[0]).lower() != "false",
            )
            self._send(200, {"items": items})
            return
        if path.startswith("/v1/quotes/"):
            instrument_id = unquote(path.split("/", 3)[3])
            quote = store.latest_quote(instrument_id)
            self._send(200, {"quote": quote} if quote else {"quote": None})
            return
        if path.startswith("/v1/history/"):
            instrument_id = unquote(path.split("/", 3)[3])
            frame = store.history(
                instrument_id,
                str(query.get("period", ["1y"])[0]),
                str(query.get("interval", ["1d"])[0]),
            )
            items = []
            if not frame.empty:
                out = frame.reset_index()
                timestamp_col = out.columns[0]
                out = out.rename(columns={timestamp_col: "timestamp"})
                items = out.where(pd.notna(out), None).to_dict(orient="records")
            self._send(200, {"items": items, "data_source": frame.attrs.get("data_source", "MCX Direct Feed")})
            return
        self._send(404, {"error": "not_found"})

    def do_POST(self):
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                self._send(413, {"error": "invalid_payload_size"})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
            if path == "/v1/contracts/import":
                items = payload.get("items")
                if not isinstance(items, list):
                    raise ValueError("items must be a list of normalized contract records")
                imported = store.upsert_contract_records(items)
                self._send(200, {"ok": True, "imported": imported})
                return
            if path == "/v1/ingest/quote":
                store.ingest_quote(payload)
                self._send(200, {"ok": True})
                return
            if path == "/v1/ingest/candle":
                store.ingest_candle(payload)
                self._send(200, {"ok": True, "imported": 1})
                return
            if path == "/v1/ingest/candles":
                items = payload.get("items")
                if not isinstance(items, list):
                    raise ValueError("items must be a list of normalized candle records")
                imported = store.ingest_candles(items)
                self._send(200, {"ok": True, "imported": imported})
                return
            if path == "/v1/ingest/heartbeat":
                store.set_feed_state(
                    bool(payload.get("connected", True)),
                    feed_type=str(payload.get("feed_type") or "L1"),
                    message=str(payload.get("message") or "heartbeat"),
                    error=payload.get("error"),
                    heartbeat=payload.get("timestamp"),
                )
                self._send(200, {"ok": True})
                return
            self._send(404, {"error": "not_found"})
        except Exception as exc:
            self._send(400, {"error": "invalid_payload", "detail": str(exc)[:300]})

    def log_message(self, fmt, *args):
        # Avoid logging query credentials or full market payloads.
        print(f"[MCX-GATEWAY] {self.address_string()} {fmt % args}")


def main():
    parser = argparse.ArgumentParser(description="STOCKVISION private MCX data gateway")
    parser.add_argument("--host", default=os.getenv("STOCKVISION_MCX_GATEWAY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("STOCKVISION_MCX_GATEWAY_PORT", "8765")))
    args = parser.parse_args()
    if not os.getenv("STOCKVISION_MCX_GATEWAY_TOKEN", "").strip():
        raise SystemExit("Set STOCKVISION_MCX_GATEWAY_TOKEN to a long random secret before starting the gateway.")
    # The gateway is the local storage/ingest service; it must not call itself
    # through the optional app-side remote gateway client configuration.
    store.GATEWAY_URL = ""
    store.GATEWAY_TOKEN = ""
    server = ThreadingHTTPServer((args.host, args.port), MCXGatewayHandler)
    print(f"STOCKVISION MCX gateway listening on {args.host}:{args.port}")
    print("Only expose this service through a private network / TLS reverse proxy.")
    server.serve_forever()


if __name__ == "__main__":
    main()
