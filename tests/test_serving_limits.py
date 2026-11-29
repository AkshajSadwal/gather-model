import asyncio
import json
from threading import Event

import pytest

from serving.app import app, runtime
from serving.gather_kuairand_adapter import SOURCE_SCHEMA_FINGERPRINT
from serving.request_limits import RecommendationLimits


async def post(asgi, chunks, *, token=b"Bearer fixture-token"):
    sent = []
    bodies = iter(chunks)

    async def receive():
        return next(bodies)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "method": "POST", "path": "/v1/recommendations", "root_path": "",
        "headers": [(b"authorization", token), (b"content-type", b"application/json")],
        "query_string": b"",
    }
    await asgi(scope, receive, send)
    return sent[0]["status"], json.loads(sent[1]["body"])


def body(payload):
    return [{"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False}]


def sample():
    return {
        "requestId": "request", "sessionId": "session", "userKey": "opaque",
        "featureSchemaVersion": "gather-reco-v1", "featureSchemaFingerprint": SOURCE_SCHEMA_FINGERPRINT,
        "userFeatures": {"numeric": {"hour_cos_utc": -0.5, "log1p_user_friend_count": None}},
        "candidates": [],
    }


def test_auth_precedes_body_and_streamed_budget_ignores_missing_content_length(monkeypatch):
    monkeypatch.setenv("REELS_RECOMMENDER_TOKEN", "fixture-token")
    wrapped = RecommendationLimits(app, max_body_bytes=8)
    assert asyncio.run(post(wrapped, [], token=b"Bearer incorrect"))[0] == 401
    chunks = [
        {"type": "http.request", "body": b"12345", "more_body": True},
        {"type": "http.request", "body": b"6789", "more_body": True},
    ]
    status, result = asyncio.run(post(wrapped, chunks))
    assert status == 413 and result["detail"]["code"] == "BODY_TOO_LARGE"


@pytest.mark.parametrize("snapshot", [
    {"categorical": {"video:topic": ["nested"]}},
    {"categorical": {"video:topic": "x" * 513}},
    {"numeric": {"hour_sin_utc": float("nan")}},
    {"numeric": {"hour_sin_utc": True}},
    {"numeric": {"hour_sin_utc": 1.1}},
    {"numeric": {"unknown_field": 1}},
])
def test_invalid_snapshot_fails_without_echoing_payload(monkeypatch, snapshot):
    monkeypatch.setenv("REELS_RECOMMENDER_TOKEN", "fixture-token")
    payload = sample()
    payload["userFeatures"] = snapshot
    status, response = asyncio.run(post(app, body(payload)))
    assert status in (400, 422)
    assert "nested" not in str(response) and "unknown_field" not in str(response)


def test_valid_payload_and_worker_permit_survives_request_cancellation(monkeypatch):
    monkeypatch.setenv("REELS_RECOMMENDER_TOKEN", "fixture-token")
    monkeypatch.setattr(runtime, "load", lambda: None)
    monkeypatch.setattr(runtime, "ready", True)
    entered, release = Event(), Event()

    def recommend(request):
        assert request.userFeatures["numeric"]["hour_cos_utc"] == -0.5
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("Test did not release the worker")
        return {"status": "READY", "items": []}

    monkeypatch.setattr(runtime, "recommend", recommend)

    async def exercise():
        pending = asyncio.create_task(post(app, body(sample())))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            overload = await post(app, body(sample()))
            assert overload[0] == 503 and overload[1]["detail"]["code"] == "MODEL_BUSY"
        finally:
            release.set()
        for _ in range(40):
            result = await post(app, body(sample()))
            if result[0] == 200:
                assert result[1] == {"status": "READY", "items": []}
                return
            await asyncio.sleep(0.01)
        pytest.fail("Completed work did not release the inference permit")

    asyncio.run(exercise())


def test_body_timeout_returns_slot(monkeypatch):
    monkeypatch.setenv("REELS_RECOMMENDER_TOKEN", "fixture-token")
    monkeypatch.setattr("serving.request_limits.BODY_TIMEOUT_SECONDS", 0.01)

    async def echo(scope, receive, send):
        assert (await receive())["body"] == b"{}"
        from starlette.responses import JSONResponse

        await JSONResponse({"ok": True})(scope, receive, send)

    wrapped = RecommendationLimits(echo)

    async def trigger_timeout():
        async def receive():
            await asyncio.sleep(1)

        sent = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "method": "POST", "path": "/v1/recommendations",
            "headers": [(b"authorization", b"Bearer fixture-token")],
        }
        await wrapped(scope, receive, send)
        assert sent[0]["status"] == 408
        assert await post(wrapped, body({})) == (200, {"ok": True})

    asyncio.run(trigger_timeout())
