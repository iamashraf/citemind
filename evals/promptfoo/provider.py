"""promptfoo provider: POST /v1/ground on a running citemind provider.

Env: CITEMIND_URL (default http://127.0.0.1:8443), CITEMIND_TOKEN (required). The prompt is the
query. Returns the reply as a JSON string, with the HTTP status under "http".
"""

import json
import os
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlparse

LABELS = ["public", "verified"]  # what Synapse sends


def call_api(prompt, options, context):
    token = os.environ.get("CITEMIND_TOKEN")
    if not token:
        return {"error": "CITEMIND_TOKEN is not set"}
    url = urlparse(os.environ.get("CITEMIND_URL", "http://127.0.0.1:8443"))
    conn_class = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = conn_class(url.hostname, url.port, timeout=10)
    body = json.dumps({"query": prompt, "labels": LABELS, "deadline_ms": 2000})
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    try:
        conn.request("POST", "/v1/ground", body, headers)
        resp = conn.getresponse()
        reply = json.loads(resp.read())
    except (OSError, ValueError) as err:
        return {"error": f"provider unreachable or not JSON: {type(err).__name__}"}
    finally:
        conn.close()
    return {"output": json.dumps({**reply, "http": resp.status})}
