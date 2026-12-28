"""Exercise the vLLM proxy on loopback without a GPU or a running model."""

import asyncio

import disagg_proxy as proxy
import httpx
import pytest
from aiohttp import test_utils, web

CHAT = "/v1/chat/completions"
KV = {"remote_block_ids": [42]}


async def chat(monkeypatch, *, stream, prefill_error=None, decode_response=None):
    decode_requests = []

    async def prefill(request):
        if prefill_error is not None:
            return prefill_error
        return web.json_response({"kv_transfer_params": KV})

    async def decode(request):
        decode_requests.append(await request.json())
        return decode_response

    app = web.Application()
    app.router.add_post("/prefill" + CHAT, prefill)
    app.router.add_post("/decode" + CHAT, decode)
    async with test_utils.TestServer(app) as server:
        monkeypatch.setattr(proxy, "PREFILL_URL", str(server.make_url("/prefill")))
        monkeypatch.setattr(proxy, "DECODE_URL", str(server.make_url("/decode")))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy"
        ) as client:
            response = await client.post(CHAT, json={"stream": stream})
    return response, decode_requests


@pytest.mark.parametrize("stream", [False, True])
def test_prefill_error_stops_before_decode(monkeypatch, stream):
    error = {"error": {"message": "unknown model"}}
    response, requests = asyncio.run(
        chat(
            monkeypatch,
            stream=stream,
            prefill_error=web.json_response(error, status=404),
        )
    )
    assert requests == []
    assert response.status_code == 404
    assert response.json() == error


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "status,content_type,body",
    [
        (429, "application/json", b'{"error":"rate limited"}'),
        (503, "text/plain", b"busy"),
    ],
)
def test_decode_error_is_not_a_successful_completion(
    monkeypatch, stream, status, content_type, body
):
    error = web.Response(
        status=status,
        body=body,
        content_type=content_type,
        headers={"Retry-After": "3"},
    )
    response, _ = asyncio.run(chat(monkeypatch, stream=stream, decode_response=error))
    assert response.status_code == status
    assert response.headers["content-type"] == content_type
    assert response.headers["retry-after"] == "3"
    assert response.content == body


def test_successful_completion_keeps_kv_transfer(monkeypatch):
    payload = {"choices": [{"message": {"content": "hello"}}]}
    response, requests = asyncio.run(
        chat(monkeypatch, stream=False, decode_response=web.json_response(payload))
    )
    assert requests == [{"stream": False, "kv_transfer_params": KV}]
    assert response.status_code == 200
    assert response.json() == payload


def test_successful_stream_keeps_kv_transfer_and_events(monkeypatch):
    events = b"data: hello\n\ndata: [DONE]\n\n"
    stream = web.Response(body=events, content_type="text/event-stream")
    response, requests = asyncio.run(
        chat(monkeypatch, stream=True, decode_response=stream)
    )
    assert requests == [{"stream": True, "kv_transfer_params": KV}]
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == events
