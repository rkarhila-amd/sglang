"""All-reduces on a dedicated communication stream, for overlapping one micro-batch's all-reduce with another's
compute (MiMo-V2 stream-parallel prefill, SGLANG_MIMO_PREFILL_STREAM_SPLIT).

Inside ``comm_stream_region()`` a large all-reduce (>= SGLANG_PREFILL_AR_ASYNC_MIN_BYTES) is issued on the
communication stream: it waits for the caller's stream, runs there, and the caller's stream waits for it. The
caller sees the usual synchronous semantics on its own stream; a micro-batch on another stream keeps computing
meanwhile. On ROCm the stream is restricted to SGLANG_PREFILL_AR_COMM_CUS CUs (hipExtStreamCreateWithCUMask, spread
evenly over the CU index space) so it always has CUs; 0 means no mask and a high-priority stream instead.

All ranks issue their all-reduces in the same order (the caller's host order), which RCCL requires; a single
communication stream per device keeps them in that order on the GPU as well.
"""

import contextlib
import ctypes
import logging
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_streams = {}
_active = 0


@contextlib.contextmanager
def comm_stream_region():
    global _active
    _active += 1
    try:
        yield
    finally:
        _active -= 1


def in_comm_stream_region() -> bool:
    return _active > 0


def _hip_lib():
    with open("/proc/self/maps") as f:
        for line in f:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def get_comm_stream(device: torch.device) -> torch.cuda.Stream:
    key = (device.index if device.index is not None else torch.cuda.current_device())
    s = _streams.get(key)
    if s is not None:
        return s
    ncu_req = int(envs.SGLANG_PREFILL_AR_COMM_CUS.get())
    if ncu_req > 0 and torch.version.hip is not None:
        ncu = torch.cuda.get_device_properties(key).multi_processor_count
        k = min(ncu_req, ncu)
        cus = sorted({int(i * ncu / k) for i in range(k)})
        words = (ncu + 31) // 32
        mask = (ctypes.c_uint32 * words)()
        for c in cus:
            mask[c // 32] |= 1 << (c % 32)
        hip = _hip_lib()
        hip.hipExtStreamCreateWithCUMask.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        handle = ctypes.c_void_p()
        with torch.cuda.device(key):
            rc = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), words, mask)
        if rc != 0:
            raise RuntimeError(f"hipExtStreamCreateWithCUMask failed: {rc}")
        s = torch.cuda.ExternalStream(handle.value, device=torch.device("cuda", key))
        logger.info("prefill all-reduce communication stream: %d of %d CUs", len(cus), ncu)
    else:
        s = torch.cuda.Stream(device=torch.device("cuda", key), priority=-1)
        logger.info("prefill all-reduce communication stream: high priority, no CU mask")
    _streams[key] = s
    return s


def should_use_comm_stream(input_: torch.Tensor) -> bool:
    return (
        _active > 0
        and input_.is_cuda
        and input_.numel() * input_.element_size() >= int(envs.SGLANG_PREFILL_AR_ASYNC_MIN_BYTES.get())
        and not torch.cuda.is_current_stream_capturing()
    )


_fly = {}


def fly_fp16_allreduce(group, input_: torch.Tensor) -> Optional[torch.Tensor]:
    """aiter FlyQuickAllReduce, mesh, fp16 wire format, grid SGLANG_PREFILL_AR_FLY_FP16_GRID (built on first use on
    every rank alike). None if not configured or not available."""
    grid = int(envs.SGLANG_PREFILL_AR_FLY_FP16_GRID.get())
    if grid <= 0 or input_.dtype not in (torch.bfloat16, torch.float16):
        return None
    key = (group.unique_name, input_.device.index)
    eng = _fly.get(key)
    if eng is None:
        try:
            from aiter.ops.flydsl.allreduce_policy import TwoShotRung
            from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduce

            eng = FlyQuickAllReduce(
                group=group.cpu_group,
                device=input_.device,
                rank=group.rank_in_group,
                world_size=group.world_size,
                algorithm="mesh",
                min_bytes=0,
                rs_codec="fp16",
                ladder=(TwoShotRung(min_bytes=0, super_tile=8, grid_cap=grid, block=256),),
            )
            logger.info("prefill all-reduce: FlyDSL mesh fp16, grid %d", grid)
        except Exception as e:  # noqa: BLE001
            logger.warning("FlyDSL fp16 all-reduce unavailable (%s); using the group's backend", e)
            eng = False
        _fly[key] = eng
    if eng is False:
        return None
    out = torch.empty_like(input_)
    eng.allreduce(input_, out, stream=torch.cuda.current_stream(input_.device))
    return out


def run_on_comm_stream(fn: Callable[[torch.Tensor], Optional[torch.Tensor]], input_: torch.Tensor):
    """``fn(input_)`` on the communication stream, ordered after the caller's stream and before its next work.
    Returns fn's result (or input_ for an in-place fn that returns None)."""
    caller = torch.cuda.current_stream(input_.device)
    comm = get_comm_stream(input_.device)
    comm.wait_stream(caller)
    with torch.cuda.stream(comm):
        out = fn(input_)
    result = input_ if out is None else out
    caller.wait_stream(comm)
    input_.record_stream(comm)
    if result is not input_:
        result.record_stream(caller)
    return result
