"""Regressions for releasing a removed endpoint's RDMA connection."""

import shutil
import subprocess
import sys

import pytest

_SETUP = r"""
import ctypes, glob, os, re, subprocess, threading, time
from uccl import p2p


def rdma(*args):
    command = ["rdma", "resource", "show", *args]
    return subprocess.run(command, capture_output=True, text=True).stdout


def qps():
    # QPs in the protection domains this process owns.
    count = 0
    for port in glob.glob("/sys/class/infiniband/*/ports/*"):
        dev, num = port.split("/")[4::2]
        pds = re.findall(rf"pdn (\d+) .*pid {os.getpid()} ", rdma("pd", "dev", dev))
        used = re.findall(r"pdn (\d+)", rdma("qp", "link", f"{dev}/{num}"))
        count += sum(pd in pds for pd in used)
    return count


def connect():
    ok, conn_id = sender.connect(ip, bdf, port)
    assert ok
    return conn_id


receiver = p2p.Endpoint(0)
sender = p2p.Endpoint(0)
receiver.start_passive_accept()
ip, port, bdf = receiver.parse_metadata(receiver.get_metadata())
idle = qps()
first = connect()
connected = qps()
assert connected > idle
# Each side holds half of a connection's QPs.
half = (connected - idle) // 2
"""

_REMOVE_BOTH_SIDES = r"""
assert sender.remove_remote_endpoint(first)
assert qps() == idle + half
# Let the passive worker publish the peer before claiming it.
time.sleep(1.1)
ok, _, _, conn_id = receiver.accept()
assert ok and receiver.remove_remote_endpoint(conn_id)
assert qps() == idle
"""

_REMOVE_DURING_TRANSFERS = r"""
COUNT, IOV = 256, 256 << 10
data = b"\x01" + os.urandom(IOV - 1)


def register(endpoint, content):
    buf = ctypes.create_string_buffer(content, len(content))
    ok, mr = endpoint.reg(ctypes.addressof(buf), len(content))
    assert ok
    return buf, mr, ctypes.addressof(buf)


def split(ptr):
    return [ptr + i * IOV for i in range(COUNT)], [IOV] * COUNT


source, source_mr, source_ptr = register(receiver, data * COUNT)
ok, items = receiver.advertisev([source_mr] * COUNT, *split(source_ptr), COUNT)
assert ok
items = [bytes(item) for item in items]
vector, vector_mr, vector_ptr = register(sender, bytes(COUNT * IOV))
single, single_mr, single_ptr = register(sender, bytes(IOV))

# Keep reading on the first connection while others are removed.
stop = threading.Event()
failures = []


def read_on_first():
    buf, mr, ptr = register(sender, bytes(4096))
    while not stop.is_set():
        ctypes.memset(ptr, 0, 4096)
        if not sender.read(first, mr, ptr, 4096, items[0]) or buf.raw != data[:4096]:
            failures.append("read on the remaining connection")
            return


reader = threading.Thread(target=read_on_first, daemon=True)
reader.start()
for _ in range(3):
    conn_id = connect()
    connected = qps()
    ctypes.memset(vector_ptr, 0, COUNT * IOV)
    ctypes.memset(single_ptr, 0, IOV)
    ok, queued = sender.readv_async(
        conn_id, [vector_mr] * COUNT, *split(vector_ptr), items, COUNT
    )
    assert ok
    # The proxy thread has posted the vector once its first bytes land.
    while ctypes.string_at(vector_ptr, 1) != data[:1]:
        pass
    ok, direct = sender.read_async(conn_id, single_mr, single_ptr, IOV, items[0])
    assert ok and sender.remove_remote_endpoint(conn_id)
    for transfer in (queued, direct):
        done = False
        while not done:
            ok, done = sender.poll_async(transfer)
            assert ok
    assert vector.raw == data * COUNT and single.raw == data
    assert qps() == connected - half
stop.set()
reader.join()
assert not failures, failures
"""


def _run(script):
    subprocess.run([sys.executable, "-c", _SETUP + script], check=True, timeout=60)


pytestmark = pytest.mark.skipif(
    shutil.which("rdma") is None, reason="needs iproute2's rdma"
)


def test_remove_remote_endpoint_closes_its_qps():
    _run(_REMOVE_BOTH_SIDES)


def test_remove_remote_endpoint_during_transfers():
    _run(_REMOVE_DURING_TRANSFERS)
