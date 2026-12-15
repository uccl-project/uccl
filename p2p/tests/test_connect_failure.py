"""Regressions for connect() to a peer that cannot complete the handshake."""

import subprocess
import sys

_ENDPOINT = (
    "import socket, time\n"
    "from uccl import p2p\n"
    "ep = p2p.Endpoint(0)\n"
    "ip, _, bdf = ep.parse_metadata(ep.get_metadata())\n"
    "s = socket.socket()\n"
    "s.bind(('', 0))\n"
    "port = s.getsockname()[1]\n"
)


def _run(script):
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


def test_connect_to_closed_port_fails():
    _run(_ENDPOINT + "s.close()\nassert not ep.connect(ip, bdf, port)[0]\n")


def test_connect_to_silent_peer_fails():
    # The peer completes the TCP handshake and never answers the metadata.
    _run(_ENDPOINT + "s.listen()\nassert not ep.connect(ip, bdf, port)[0]\n")


def test_connect_to_peer_that_closes_mid_handshake_fails():
    # A relay passes the control handshake on to a real receiver and closes the
    # connection instead of answering the data channel requests.
    _run(
        "import socket, struct, threading, time\n"
        "from uccl import p2p\n"
        "receiver = p2p.Endpoint(0)\n"
        "sender = p2p.Endpoint(0)\n"
        "ip, port, bdf = receiver.parse_metadata(receiver.get_metadata())\n"
        "front = socket.create_server(('', 0))\n"
        "def forward(src, dst):\n"
        "    header = src.recv(4, socket.MSG_WAITALL)\n"
        "    size, = struct.unpack('!I', header)\n"
        "    dst.sendall(header + src.recv(size, socket.MSG_WAITALL))\n"
        "def relay():\n"
        "    client = front.accept()[0]\n"
        "    server = socket.create_connection((ip, port))\n"
        "    forward(client, server)\n"
        "    forward(server, client)\n"
        # Let the sender issue every data channel request first.
        "    time.sleep(1)\n"
        "    client.close()\n"
        "threading.Thread(target=relay, daemon=True).start()\n"
        "assert not sender.connect(ip, bdf, front.getsockname()[1])[0]\n"
    )


def test_connect_returns_when_handshake_completes():
    _run(
        "import time\n"
        "from uccl import p2p\n"
        "receiver = p2p.Endpoint(0)\n"
        "sender = p2p.Endpoint(0)\n"
        "receiver.start_passive_accept()\n"
        "ip, port, bdf = receiver.parse_metadata(receiver.get_metadata())\n"
        "start = time.monotonic()\n"
        "assert sender.connect(ip, bdf, port)[0]\n"
        "assert time.monotonic() - start < 1\n"
    )
