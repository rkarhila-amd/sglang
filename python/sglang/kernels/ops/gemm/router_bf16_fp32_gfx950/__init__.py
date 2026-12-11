"""gfx950 small-M bf16 x fp32 router GEMV (deterministic, fp32 output)."""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    check_hip,
    hip_lib,
)

_SRC = os.path.join(os.path.dirname(__file__), "router_bf16_fp32_gemv.hip")
_NT = 2
_WAVES = 12
_K_ALIGN = _WAVES * 64 * 4  # 3072; divides MiMo-V2.6-Pro K=6144 into 2 steps

_mod = None
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "K", "lda")
    ]


def try_router_bf16_fp32(x: torch.Tensor, w: torch.Tensor):
    """Run the gfx950 small-M bf16 x fp32 router GEMV, or return None for fallback."""
    global _mod
    if not (
        _mod is not False
        and x.is_cuda
        and w.is_cuda
        and x.device == w.device
        and x.dtype == torch.bfloat16
        and w.dtype == torch.float32
        and x.ndim == 2
        and w.ndim == 2
        and x.shape[1] == w.shape[1]
        and 1 <= x.shape[0] <= 32
        and w.shape[0] % _NT == 0
        and w.shape[1] % _K_ALIGN == 0
        and x.stride(1) == 1
        and x.stride(0) % 4 == 0
        and x.data_ptr() % 8 == 0
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and not torch.compiler.is_compiling()
    ):
        return None
    if _mod is None:
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx950":
            _mod = False
            return None
        try:
            _mod = build_gfx950_module(_SRC, "sglang_router_bf16_fp32_")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            _mod = False
            logger.warning("router_bf16_fp32_gfx950 disabled: %s", e)
            return None
    M, K = x.shape
    N = w.shape[0]
    m_tile = 8 if M <= 8 else (16 if M <= 16 else 32)
    key = (m_tile, _NT, _WAVES)
    hip, fn = hip_lib(), _fns.get(key)
    if fn is None:
        fn = _fns[key] = HipKernel(
            _mod, "router_bf16_fp32_m{}_n{}_w{}".format(*key)
        ).fn
    out = torch.empty(M, N, dtype=torch.float32, device=x.device)
    args = Args(x.data_ptr(), w.data_ptr(), out.data_ptr(), M, N, K, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream().cuda_stream
    grid, block = N // _NT, 64 * _WAVES
    rc = hip.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None)
    check_hip(rc, "launch")
    return out
