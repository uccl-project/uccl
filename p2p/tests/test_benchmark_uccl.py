"""Exercise both network benchmark roles without a GPU or native P2P extension."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_uccl.py"


@pytest.mark.parametrize("role", ["_run_client", "_run_server"])
def test_registrations_live_until_the_barrier_for_each_size(monkeypatch, role):
    torch = Mock()
    torch.zeros.return_value.tolist.return_value = [0] * 64
    p2p = Mock()
    p2p.Endpoint.parse_metadata.return_value = ("127.0.0.1", 1234, "00:01.0")
    monkeypatch.setitem(sys.modules, "uccl", SimpleNamespace(p2p=p2p))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", torch.distributed)
    benchmark = runpy.run_path(str(BENCHMARK))

    args = SimpleNamespace(
        sizes=[64, 128],
        num_iovs=2,
        iters=1,
        mode="write",
        async_api=False,
        device="cpu",
        pinned=False,
        local_gpu_idx=0,
        float_type="none",
    )
    ep = Mock()
    ep.connect.return_value = (True, 1)
    ep.accept.return_value = (True, "127.0.0.1", 0, 1)
    ep.advertisev.return_value = (True, [bytes(64)] * args.num_iovs)
    ep.reg.side_effect = [(True, mr) for mr in (11, 12, 21, 22)]
    at_barrier = []

    def barrier():
        at_barrier.append((ep.reg.call_count, ep.dereg.call_count))

    torch.distributed.barrier.side_effect = barrier
    benchmark[role](args, ep, b"metadata")

    assert at_barrier == [(2, 0), (4, 2)]
    assert ep.dereg.call_args_list == [call(11), call(12), call(21), call(22)]
