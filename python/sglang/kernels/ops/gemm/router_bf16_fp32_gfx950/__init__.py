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
_K_ALIGN = 64 * 4  # 256; each wave consumes 256 elements per step

_INSTANCES = frozenset(
    [(8, nt, w) for nt in (2, 4, 8) for w in (8, 12, 16)]
    + [(16, 2, 12), (32, 2, 12)]
)

# Default (NT, WAVES) per M_TILE. Only M <= 8 is dispatched by default;
# M_TILE 16 and 32 are kept for SGLANG_MIMO_ROUTER_CFG benchmarking.
_DEFAULT_CFG = {
    8: (2, 12),
}

_mod = None
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "K", "lda")
    ]


def _select_cfg(M: int, N: int):
    cfg_env = os.environ.get("SGLANG_MIMO_ROUTER_CFG", "").strip()
    if cfg_env:
        parts = cfg_env.split(",")
        if len(parts) != 2:
            return None
        try:
            nt, waves = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        m_tile = 8 if M <= 8 else (16 if M <= 16 else 32)
    else:
        if M > 8:
            return None
        m_tile = 8
        nt, waves = _DEFAULT_CFG[m_tile]
    key = (m_tile, nt, waves)
    if key not in _INSTANCES or N % nt != 0:
        return None
    return key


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
        and w.shape[1] % _K_ALIGN == 0
        and x.stride(1) == 1
        and x.stride(0) % 4 == 0
        and x.data_ptr() % 8 == 0
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and not torch.compiler.is_compiling()
    ):
        return None
    M, K = x.shape
    N = w.shape[0]
    key = _select_cfg(M, N)
    if key is None:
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
    _, nt, waves = key
    hip, fn = hip_lib(), _fns.get(key)
    if fn is None:
        fn = _fns[key] = HipKernel(
            _mod, "router_bf16_fp32_m{}_n{}_w{}".format(*key)
        ).fn
    out = torch.empty(M, N, dtype=torch.float32, device=x.device)
    args = Args(x.data_ptr(), w.data_ptr(), out.data_ptr(), M, N, K, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream().cuda_stream
    grid, block = N // nt, 64 * waves
    rc = hip.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None)
    check_hip(rc, "launch")
    return out
