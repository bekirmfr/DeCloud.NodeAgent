"""
api/client.py — Base async HTTP client.

Security posture:
  • HTTPS strongly preferred — emits a one-shot warning on plain HTTP
    for non-localhost endpoints. Never errors-out; allows lab use.
  • JWT only in the Authorization header. Never in URLs or logs.
  • Bounded timeouts on connect/read/write/pool to avoid hanging the TUI.
  • Bounded retries (transient connection/timeouts only — never 4xx/5xx).
  • Token value never appears in any logged or rendered string.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0)
_MAX_RETRIES = 2

# Set of URLs we've already warned about — avoid log spam.
_warned_plain_http: set[str] = set()


class ApiError(Exception):
    """Wraps an HTTP error or transport failure."""
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message
        super().__init__(f"HTTP {status}: {message}" if status else message)


class BaseClient:
    """Thin async wrapper around httpx with auth, retry, and HTTPS guard."""

    def __init__(self, base_url: str, headers: dict[str, str] | None = None,
                 uds: str | None = None) -> None:
        if base_url.startswith("http://") and not _is_localhost(base_url):
            if base_url not in _warned_plain_http:
                log.warning(
                    "Connecting to %s over plain HTTP — use HTTPS in production",
                    base_url,
                )
                _warned_plain_http.add(base_url)

        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers or {},
            timeout=_TIMEOUT,
            follow_redirects=True,
            # A Unix socket instead of a TCP connection, when given.
            transport=httpx.AsyncHTTPTransport(uds=uds) if uds else None,
        )

    async def get(self, path: str, **kwargs: Any) -> Any:
        return await self._request("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> Any:
        return await self._request("POST", path, **kwargs)

    async def delete(self, path: str, **kwargs: Any) -> Any:
        return await self._request("DELETE", path, **kwargs)

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(1 + _MAX_RETRIES):
            try:
                resp = await self._client.request(method, path, **kwargs)
                if resp.status_code >= 400:
                    _raise(resp)
                # Some endpoints (e.g. 204 No Content) return empty bodies.
                if not resp.content:
                    return None
                return resp.json()
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES:
                    log.debug("Retry %d for %s %s", attempt + 1, method, path)
        raise ApiError(0, f"Connection failed: {last_exc}")

    async def close(self) -> None:
        await self._client.aclose()


def _raise(resp: httpx.Response) -> None:
    try:
        body = resp.json()
        msg = (
            body.get("message")
            or body.get("error")
            or body.get("title")
            or str(body)
        )
    except Exception:
        msg = resp.text[:200]
    raise ApiError(resp.status_code, msg)


def is_localhost(url: str) -> bool:
    return _is_localhost(url)


def _is_localhost(url: str) -> bool:
    return any(h in url for h in ("localhost", "127.0.0.1", "::1"))
