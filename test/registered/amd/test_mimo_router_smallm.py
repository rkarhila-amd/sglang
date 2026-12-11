import os
import types
import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.router_bf16_fp32_gfx950 import try_router_bf16_fp32
from sglang.srt.models.mimo_v2 import MoEGate
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=45, suite="stage-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_gfx95_supported(), "gfx950 only")
class TestMiMoRouterSmallM(CustomTestCase):
    def setUp(self):
        os.environ["SGLANG_MIMO_ROUTER_SMALLM"] = "1"
        torch.manual_seed(0)

    def test_matches_reference_and_deterministic(self):
        N, K = 384, 6144
        w = torch.randn(N, K, device="cuda", dtype=torch.float32)
        for m in (1, 8, 16, 32):
            with self.subTest(m=m):
                x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
                ref = F.linear(x.float(), w)
                out1 = try_router_bf16_fp32(x, w)
                out2 = try_router_bf16_fp32(x, w)
                self.assertIsNotNone(out1)
                self.assertEqual(out1.dtype, torch.float32)
                self.assertEqual(out1.shape, (m, N))
                self.assertTrue(torch.equal(out1, out2))
                max_rel = (
                    (out1 - ref).abs() / ref.abs().clamp_min(1e-6)
                ).max().item()
                self.assertLessEqual(max_rel, 1e-5)

    def test_moegate_wiring(self):
        cfg = types.SimpleNamespace(
            moe_router_dtype="float32",
            n_routed_experts=384,
            hidden_size=6144,
            topk_method="greedy",
        )
        gate = MoEGate(cfg, quant_config=None).cuda()
        with torch.no_grad():
            gate.weight.normal_()
        x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
        ref = F.linear(x.float(), gate.weight)
        out = gate(x)
        self.assertEqual(out.dtype, torch.float32)
        max_rel = ((out - ref).abs() / ref.abs().clamp_min(1e-6)).max().item()
        self.assertLessEqual(max_rel, 1e-5)


if __name__ == "__main__":
    unittest.main()
