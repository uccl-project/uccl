"""Exercise the vLLM proxy on loopback without a GPU or a running model."""

import asyncio
import socket

import disagg_proxy as proxy
import httpx
import pytest
import uvicorn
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


async def _disconnect_on_uvicorn(monkeypatch, mode):
    decode_ready = asyncio.Event()
    decode_closed = asyncio.Event()
    proxy_done = asyncio.Event()
    entered_error_read = asyncio.Event()
    started_responses = []
    decode_tasks = []

    orig_upstream_error = proxy._upstream_error

    async def tracked_upstream_error(resp):
        entered_error_read.set()
        return await orig_upstream_error(resp)

    monkeypatch.setattr(proxy, "_upstream_error", tracked_upstream_error)

    async def handle_decode(reader, writer):
        decode_tasks.append(asyncio.current_task())
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            content_length = 0
            for line in headers.decode("latin-1").split("\r\n"):
                if line.lower().startswith("content-length:"):
                    content_length = int(line.split(":", 1)[1].strip())
            if content_length:
                await reader.readexactly(content_length)

            if mode == "waiting_for_decode_headers":
                decode_ready.set()
            elif mode == "partial_503_body":
                writer.write(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: text/plain\r\n"
                    b"Content-Length: 100\r\n\r\n"
                    b"busy"
                )
                await writer.drain()
                decode_ready.set()
            elif mode == "after_first_sse_event":
                chunk = b"data: hello\n\n"
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{len(chunk):x}\r\n".encode()
                    + chunk
                    + b"\r\n"
                )
                await writer.drain()
                decode_ready.set()

            try:
                if await reader.read(1) == b"":
                    decode_closed.set()
            except ConnectionResetError:
                decode_closed.set()
        finally:
            writer.close()
            await writer.wait_closed()

    async def prefill(request):
        return web.json_response({"kv_transfer_params": KV})

    prefill_app = web.Application()
    prefill_app.router.add_post(CHAT, prefill)

    async def tracked_app(scope, receive, send):
        async def tracked_send(message):
            if message["type"] == "http.response.start":
                started_responses.append(message)
            await send(message)

        try:
            await proxy.app(scope, receive, tracked_send)
        finally:
            if scope["type"] == "http" and scope["path"] == CHAT:
                proxy_done.set()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    proxy_port = sock.getsockname()[1]

    decode_server = await asyncio.start_server(handle_decode, "127.0.0.1", 0)
    decode_port = decode_server.sockets[0].getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            tracked_app,
            host="127.0.0.1",
            port=proxy_port,
            lifespan="off",
            log_level="error",
        )
    )

    try:
        async with test_utils.TestServer(prefill_app) as prefill_server:
            monkeypatch.setattr(proxy, "PREFILL_URL", str(prefill_server.make_url("")))
            monkeypatch.setattr(proxy, "DECODE_URL", f"http://127.0.0.1:{decode_port}")
            serve_task = asyncio.create_task(server.serve(sockets=[sock]))
            writer = None
            try:
                while not server.started:
                    if serve_task.done():
                        serve_task.result()
                    await asyncio.sleep(0.01)

                reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
                body = b'{"stream": true}'
                writer.write(
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()

                await asyncio.wait_for(decode_ready.wait(), timeout=2.0)
                if mode == "partial_503_body":
                    await asyncio.wait_for(entered_error_read.wait(), timeout=2.0)
                elif mode == "after_first_sse_event":
                    await asyncio.wait_for(
                        reader.readuntil(b"data: hello\n\n"), timeout=2.0
                    )

                writer.close()
                await writer.wait_closed()
                writer = None

                await asyncio.wait_for(
                    asyncio.gather(proxy_done.wait(), decode_closed.wait()),
                    timeout=1.0,
                )
            finally:
                if writer is not None:
                    writer.close()
                    await writer.wait_closed()
                server.should_exit = True
                for task in decode_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*decode_tasks, return_exceptions=True)
                await asyncio.wait_for(serve_task, timeout=2.0)
    finally:
        decode_server.close()
        await decode_server.wait_closed()
        sock.close()

    return proxy_done.is_set(), decode_closed.is_set(), started_responses


@pytest.mark.parametrize(
    "mode",
    [
        "waiting_for_decode_headers",
        "partial_503_body",
        "after_first_sse_event",
    ],
)
def test_streaming_client_disconnect_closes_proxy_and_decode(monkeypatch, mode):
    proxy_done, decode_closed, started_responses = asyncio.run(
        _disconnect_on_uvicorn(monkeypatch, mode)
    )
    assert proxy_done
    assert decode_closed
    if mode == "after_first_sse_event":
        assert len(started_responses) == 1
        assert started_responses[0]["status"] == 200
    else:
        assert started_responses == []
