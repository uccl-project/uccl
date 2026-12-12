"""CPU-only config selection tests"""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch


class Config:
    def __init__(self, num_sms, *args):
        self.num_sms = num_sms
        self.values = (num_sms, *args)


# Stands in for torch in the config methods. The default is a host without a GPU.
torch_stub = SimpleNamespace(
    version=SimpleNamespace(cuda=None),
    cuda=SimpleNamespace(is_available=lambda: False),
)


def fake_gpu(major, num_sms=156):
    properties = SimpleNamespace(major=major, multi_processor_count=num_sms)
    return SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda device: properties,
    )


def load_buffer_config_methods():
    # Execute the real config methods without importing CUDA-dependent Buffer.
    source = Path(__file__).parents[1] / "bench" / "buffer.py"
    tree = ast.parse(source.read_text())
    buffer = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Buffer"
    )
    methods = {
        "_config_from_env",
        "_default_rdma_recv_tokens",
        "_sm120_default_config",
        "_validated_env_configs",
        "get_dispatch_config",
        "get_combine_config",
        "set_num_sms",
    }
    buffer.body = [
        node
        for node in buffer.body
        if isinstance(node, ast.FunctionDef) and node.name in methods
    ]
    namespace = {
        "os": os,
        "Config": Config,
        "Optional": Optional,
        "Tuple": tuple,
        "torch": torch_stub,
    }
    exec(  # noqa: S102 -- execute only trusted methods from this repository
        compile(ast.Module(body=[buffer], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    result = namespace["Buffer"]
    result.num_sms = 20
    result._num_sms_explicit = False
    return result


Buffer = load_buffer_config_methods()


class RuntimeConfigTest(unittest.TestCase):
    def test_defaults_and_matching_overrides(self):
        cases = [
            (8, {}, (20, 6, 256, 6, 128), (20, 4, 256, 6, 128)),
            (
                16,
                {"EFA_HOME": str(Path(__file__).parent)},
                (20, 36, 288, 20, 512),
                (20, 4, 288, 12, 512),
            ),
            (32, {"EFA_HOME": ""}, (20, 32, 288, 32, 128), (20, 1, 288, 8, 128)),
            (
                8,
                {"UCCL_EP_DISPATCH_CONFIG": "20,8,256,6,128"},
                (20, 8, 256, 6, 128),
                (20, 4, 256, 6, 128),
            ),
            (
                8,
                {"UCCL_EP_COMBINE_CONFIG": "20,9,256,6,128"},
                (20, 6, 256, 6, 128),
                (20, 9, 256, 6, 128),
            ),
            (
                8,
                {
                    "UCCL_EP_DISPATCH_CONFIG": "24,8,256,6,128",
                    "UCCL_EP_COMBINE_CONFIG": "24,9,256,6,128",
                },
                (24, 8, 256, 6, 128),
                (24, 9, 256, 6, 128),
            ),
        ]
        for ranks, env, dispatch, combine in cases:
            with (
                self.subTest(ranks=ranks, env=env),
                patch.dict(os.environ, env, clear=True),
            ):
                self.assertEqual(Buffer.get_dispatch_config(ranks).values, dispatch)
                self.assertEqual(Buffer.get_combine_config(ranks).values, combine)

    def test_mismatched_overrides_rejected_by_both_getters(self):
        cases = [
            {"UCCL_EP_DISPATCH_CONFIG": "24,6,256,6,128"},
            {"UCCL_EP_COMBINE_CONFIG": "24,4,256,6,128"},
            {
                "UCCL_EP_DISPATCH_CONFIG": "24,6,256,6,128",
                "UCCL_EP_COMBINE_CONFIG": "22,4,256,6,128",
            },
        ]
        for env in cases:
            for getter in (Buffer.get_dispatch_config, Buffer.get_combine_config):
                with (
                    self.subTest(env=env, getter=getter.__name__),
                    patch.dict(os.environ, env, clear=True),
                    self.assertRaisesRegex(ValueError, "same SM count"),
                ):
                    getter(8)

    def test_sm120_four_rank_default(self):
        tuned = (24, 16, 512, 6, 128)
        generic = ((20, 24, 256, 6, 128), (20, 9, 256, 6, 128))
        override = {"UCCL_EP_COMBINE_CONFIG": "20,8,256,6,128"}
        # (name, torch.version.cuda, GPU, argument of set_num_sms or None, env, want)
        cases = [
            ("sm120", "13.0", fake_gpu(12), None, {}, (tuned, tuned)),
            ("sm90", "13.0", fake_gpu(9), None, {}, generic),
            ("rocm", None, fake_gpu(12), None, {}, generic),
            ("too few SMs", "13.0", fake_gpu(12, 20), None, {}, generic),
            (
                "set_num_sms(32)",
                "13.0",
                fake_gpu(12),
                32,
                {},
                ((32, 24, 256, 6, 128), (32, 9, 256, 6, 128)),
            ),
            # An explicit 20 is the same number as the default, but not the same choice.
            ("set_num_sms(20)", "13.0", fake_gpu(12), 20, {}, generic),
            (
                "env override",
                "13.0",
                fake_gpu(12),
                None,
                override,
                (generic[0], (20, 8, 256, 6, 128)),
            ),
        ]
        for name, cuda_version, gpu, set_sms, env, expected in cases:
            with (
                self.subTest(name),
                patch.dict(os.environ, env, clear=True),
                patch.object(torch_stub.version, "cuda", cuda_version),
                patch.object(torch_stub, "cuda", gpu),
                patch.object(Buffer, "num_sms", 20),
                patch.object(Buffer, "_num_sms_explicit", False),
            ):
                if set_sms is not None:
                    Buffer.set_num_sms(set_sms)
                values = (
                    Buffer.get_dispatch_config(4).values,
                    Buffer.get_combine_config(4).values,
                )
                self.assertEqual(values, expected)


if __name__ == "__main__":
    unittest.main()
