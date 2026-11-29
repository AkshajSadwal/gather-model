"""Admission and body limits for the private scoring endpoint."""
from __future__ import annotations

import asyncio
import hmac
import os
from threading import BoundedSemaphore

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_BODY_BYTES = 2 * 1024 * 1024
BODY_TIMEOUT_SECONDS = 5


def valid_service_token(value: str | None) -> bool:
    expected = os.getenv("REELS_RECOMMENDER_TOKEN", "")
    return bool(expected and value and hmac.compare_digest(
        value.encode("utf-8"), f"Bearer {expected}".encode("utf-8")
    ))


def overload_detail() -> dict[str, str]:
    return {"code": "MODEL_BUSY", "message": "Recommendation service is busy."}


class RecommendationLimits:
    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_BODY_BYTES):
        self.app = app
        self.max_body_bytes = max_body_bytes
        # At most two requests can hold a body or wait for FastAPI dispatch.
        self.requests = BoundedSemaphore(2)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        root = scope.get("root_path", "")
        if root and path.startswith(root + "/"):
            path = path[len(root):]
        if (scope["type"], scope.get("method"), path) != ("http", "POST", "/v1/recommendations"):
            return await self.app(scope, receive, send)

        async def reject(status, detail):
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)

        tokens = [value.decode("latin-1") for name, value in scope["headers"] if name == b"authorization"]
        if len(tokens) != 1 or not valid_service_token(tokens[0]):
            return await reject(401, {"code": "SERVICE_AUTH_REQUIRED", "message": "Service authentication failed."})
        if not self.requests.acquire(blocking=False):
            return await reject(503, overload_detail())

        try:
            body = bytearray()
            try:
                async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(chunk) > self.max_body_bytes - len(body):
                            return await reject(413, {"code": "BODY_TOO_LARGE", "message": "Request body exceeds the scoring limit."})
                        body.extend(chunk)
                        if not message.get("more_body"):
                            break
            except TimeoutError:
                return await reject(408, {"code": "BODY_TIMEOUT", "message": "Request body did not arrive in time."})

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                complete = bytes(body)
                body = None
                return {"type": "http.request", "body": complete, "more_body": False}

            await self.app(scope, replay, send)
        finally:
            self.requests.release()
