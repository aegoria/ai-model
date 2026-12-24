"""
gate.py
-------
who may use the ai service, decided before anything they send is read.

with AEGORIA_SERVICE_TOKEN set, whoever sends it. without one, programs on this machine. a web page
open in this machine's browser is not one of them: browsers name the page in origin when it sends
something, and a page that points its own name at 127.0.0.1 gives itself away in host.
"""

from __future__ import annotations

import hmac
import ipaddress

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

MIN_TOKEN = 16
MAX_BODY = 32 * 1024 * 1024     # what the dashboard accepts too. a full report takes about 20 mb

ADVICE = "set AEGORIA_SERVICE_TOKEN to one long random value for the engine, the ai service and the dashboard"


def check_token(token: str) -> str:
    if token and len(token) < MIN_TOKEN:
        raise SystemExit(f"AEGORIA_SERVICE_TOKEN is too short, it needs at least {MIN_TOKEN} characters")
    return token


class Gate:
    def __init__(self, app, token: str = ""):
        self.app = app
        self.expected = f"Bearer {token}".encode() if token else None

    async def __call__(self, scope, receive, send):
        # /health says nothing about the logs, and health checks have no way to send a token
        if scope["type"] != "http" or scope["path"] == "/health":
            return await self.app(scope, receive, send)
        if refusal := self._refusal(Headers(scope=scope), scope.get("client")):
            status, why = refusal
            return await JSONResponse({"detail": f"{why}. {ADVICE}"}, status)(scope, receive, send)

        size = 0

        async def limited():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_BODY:
                raise HTTPException(413, f"at most {MAX_BODY // 1024 // 1024} mb are accepted")
            return message

        await self.app(scope, limited, send)

    def _refusal(self, headers: Headers, client) -> tuple[int, str] | None:
        if self.expected:
            if hmac.compare_digest(headers.get("authorization", "").encode("latin-1"), self.expected):
                return None
            return 401, "the ai service only answers requests that carry its service token"
        if _is_here(client[0] if client else "127.0.0.1") and "origin" not in headers and _is_here(_host(headers)):
            return None
        return 403, "without a service token the ai service only answers programs on this machine"


def _host(headers: Headers) -> str:
    """the name in the host header, without the port."""
    host = headers.get("host", "localhost")
    return host[1:].split("]")[0] if host.startswith("[") else host.split(":")[0]


def _is_here(name: str) -> bool:
    if name.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback
