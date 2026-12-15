"""All-reduces on a dedicated communication stream, for overlapping one micro-batch's all-reduce with another's
compute (MiMo-V2 stream-parallel prefill, SGLANG_MIMO_PREFILL_STREAM_SPLIT).

On MI355X (256 CUs = 32 Shader Engines x 8 CUs/SE), 32 comm CUs = 1 CU per SE and 224 compute CUs = 7 CUs per SE
is the minimum symmetric partition that keeps compute GEMMs at full speed (0% slowdown).
"""

import contextlib
import ctypes
import logging
import os
from typing import Callable, Optional

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_comm_streams = {}
_comp_streams = {}
_comm_events = {}
_rccl_state = {}
_COMM_EV_RING = 512  # > 4 * 70 layers = 280 ARs/chunk; prevents ROCm hipEvent reuse while in flight
_active = 0
_fly = {}
_custom = {}


@contextlib.contextmanager
def comm_stream_region():
    global _active
    _active += 1
    try:
        yield
    finally:
        _active -= 1
        if _active == 0:
            for st in _rccl_state.values():
                st[2] = None
                st[3] = None


def in_comm_stream_region() -> bool:
    return _active > 0


@contextlib.contextmanager
def rccl_ordered(device: torch.device):
    """Serialize all non-custom collectives (RCCL/pynccl/ca_comm) across sA, sB, and comm_stream during
    ``comm_stream_region()`` so two streams never submit collectives to the same communicator out of order
    across ranks (which deadlocks ROCm/RCCL at 100% GPU use / 0% mem BW)."""
    if _active <= 0:
        yield
        return
    key = device.index if device.index is not None else torch.cuda.current_device()
    st = _rccl_state.get(key)
    if st is None:
        with torch.cuda.device(key):
            st = _rccl_state[key] = [[torch.cuda.Event() for _ in range(_COMM_EV_RING)], 0, None, None]
    cur = torch.cuda.current_stream(device)
    if st[2] is not None and st[3] != cur.cuda_stream:
        cur.wait_event(st[2])
    try:
        yield
    finally:
        ev = st[0][st[1]]
        st[1] = (st[1] + 1) % _COMM_EV_RING
        ev.record(cur)
        st[2] = ev
        st[3] = cur.cuda_stream


def _hip_lib():
    with open("/proc/self/maps") as f:
        for line in f:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def _make_masked_stream(dev_idx: int, cus: list[int], ncu: int) -> torch.cuda.Stream:
    words = (ncu + 31) // 32
    mask = (ctypes.c_uint32 * words)()
    for c in cus:
        mask[c // 32] |= 1 << (c % 32)
    hip = _hip_lib()
    hip.hipExtStreamCreateWithCUMask.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    handle = ctypes.c_void_p()
    with torch.cuda.device(dev_idx):
        rc = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), words, mask)
    if rc != 0:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask failed: {rc}")
    return torch.cuda.ExternalStream(handle.value, device=torch.device("cuda", dev_idx))


def _comm_cus_for(ncu: int, req: int) -> list[int]:
    k = min(req, ncu)
    return sorted({int(i * ncu / k) for i in range(k)})


def get_comm_stream(device: torch.device) -> torch.cuda.Stream:
    key = (device.index if device.index is not None else torch.cuda.current_device())
    s = _comm_streams.get(key)
    if s is not None:
        return s
    ncu_req = int(envs.SGLANG_PREFILL_AR_COMM_CUS.get())
    if ncu_req > 0 and torch.version.hip is not None:
        ncu = torch.cuda.get_device_properties(key).multi_processor_count
        cus = _comm_cus_for(ncu, ncu_req)
        s = _make_masked_stream(key, cus, ncu)
        logger.info("prefill all-reduce communication stream: %d of %d CUs", len(cus), ncu)
    else:
        s = torch.cuda.Stream(device=torch.device("cuda", key), priority=-1)
        logger.info("prefill all-reduce communication stream: high priority, no CU mask")
    _comm_streams[key] = s
    return s


def get_compute_streams(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """Two compute streams complementary to the comm stream (e.g. 224 CUs = 7/SE on MI355X when comm is 32 CUs)."""
    key = (device.index if device.index is not None else torch.cuda.current_device())
    pair = _comp_streams.get(key)
    if pair is not None:
        return pair
    ncu_req = int(envs.SGLANG_PREFILL_AR_COMM_CUS.get())
    if ncu_req > 0 and torch.version.hip is not None:
        ncu = torch.cuda.get_device_properties(key).multi_processor_count
        comm_set = set(_comm_cus_for(ncu, ncu_req))
        comp_cus = [c for c in range(ncu) if c not in comm_set]
        pair = (_make_masked_stream(key, comp_cus, ncu), _make_masked_stream(key, comp_cus, ncu))
        logger.info("prefill compute streams (2x): %d of %d CUs", len(comp_cus), ncu)
    else:
        dev = torch.device("cuda", key)
        pair = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
    _comp_streams[key] = pair
    return pair


def should_use_comm_stream(input_: torch.Tensor) -> bool:
    return (
        _active > 0
        and input_.is_cuda
        and input_.numel() * input_.element_size() >= int(envs.SGLANG_PREFILL_AR_ASYNC_MIN_BYTES.get())
        and not torch.cuda.is_current_stream_capturing()
    )


class _MeshAR32Args(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("out", ctypes.c_void_p * 8),
        ("rs_inbox", ctypes.c_void_p * 8),
        ("rs_flags", ctypes.c_void_p * 8),
        ("ag_flags", ctypes.c_void_p * 8),
        ("rank", ctypes.c_int32),
        ("elems", ctypes.c_int32),
        ("seq", ctypes.c_uint32),
    ]


class _HipIpcMemHandle(ctypes.Structure):
    # hipIpcMemHandle_t is a 64-byte struct passed BY VALUE to hipIpcOpenMemHandle.
    # Use c_ubyte (not c_char, which truncates at the first NUL byte in Python ctypes!).
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _CudaRawView:
    """Zero-copy __cuda_array_interface__ view of a raw hipMalloc pointer as uint16 (then .view(bfloat16))."""

    def __init__(self, ptr: int, shape: tuple[int, ...]):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u2",
            "data": (ptr, False),
            "version": 3,
        }


class _CustomMeshAR32:
    """Multi-process 8-GPU IPC wrapper for tile_ar_bf16_gfx950.hip (32 WGs x 512 threads, exact fp32 sum)."""

    SLOTS = 4
    MAX_ELEMS = 16384 * 6144  # one 16K half of a 32K chunk

    def __init__(self, group, device: torch.device):
        from sglang.kernels.jit.utils.hipcc import HipKernel, build_gfx950_module, check_hip, hip_lib

        assert group.world_size == 8, f"custom 32-CU AR requires TP8, got {group.world_size}"
        self.rank = group.rank_in_group
        self.device = device
        self.hip = hip_lib()
        self.check_hip = check_hip
        self.hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.hip.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_HipIpcMemHandle), ctypes.c_void_p]
        self.hip.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _HipIpcMemHandle, ctypes.c_uint]
        self.hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3

        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tile_ar_bf16_gfx950.hip")
        self.mod = build_gfx950_module(src, "sglang_mesh_ar32_")
        self.fn = HipKernel(self.mod, "mesh_ar_bf16_32wg_512").fn
        self.fn_inplace = HipKernel(self.mod, "mesh_ar_bf16_32wg_512_inplace").fn
        self.inplace = os.environ.get("SGLANG_PREFILL_AR_CUSTOM_INPLACE", "0") == "1"

        # Single contiguous hipMalloc block per rank (raw hipMalloc base pointer, guaranteed IPC-exportable):
        #   [0, out_bytes):                        out_buf  (SLOTS x MAX_ELEMS bf16)
        #   [out_bytes, out_bytes + inbox_bytes):  rs_inbox (MAX_ELEMS bf16)
        #   [flags_off, flags_off + 1024):         rs_flags (32 x 8 int32)
        #   [flags_off + 1024, flags_off + 2048):  ag_flags (32 x 8 int32)
        out_bytes = self.SLOTS * self.MAX_ELEMS * 2
        inbox_bytes = self.MAX_ELEMS * 2
        flag_bytes = 32 * 8 * 4
        total_bytes = out_bytes + inbox_bytes + 2 * flag_bytes

        base = ctypes.c_void_p()
        with torch.cuda.device(device):
            self.check_hip(self.hip.hipMalloc(ctypes.byref(base), total_bytes), "hipMalloc")
            self.check_hip(self.hip.hipMemset(base, 0, total_bytes), "hipMemset")
            torch.cuda.synchronize(device)
        self._base_ptr = base.value
        self._out_view = _CudaRawView(self._base_ptr, (self.SLOTS, self.MAX_ELEMS))
        self.out_buf = torch.as_tensor(self._out_view, device=device).view(torch.bfloat16)

        base_ptrs = self._exchange_ipc(group, self._base_ptr)
        self.out_ptrs = base_ptrs
        self.inbox_ptrs = [p + out_bytes for p in base_ptrs]
        self.rs_flag_ptrs = [p + out_bytes + inbox_bytes for p in base_ptrs]
        self.ag_flag_ptrs = [p + out_bytes + inbox_bytes + flag_bytes for p in base_ptrs]
        self.seq = 1
        logger.info("prefill all-reduce: custom 32-CU bf16 mesh (fp32 sum), max %d elems x %d slots",
                    self.MAX_ELEMS, self.SLOTS)

    def _exchange_ipc(self, group, base_ptr: int) -> list[int]:
        raw = _HipIpcMemHandle()
        self.check_hip(self.hip.hipIpcGetMemHandle(ctypes.byref(raw), ctypes.c_void_p(base_ptr)), "hipIpcGetMemHandle")
        handles = [None] * 8
        dist.all_gather_object(handles, bytes(raw.reserved), group=group.cpu_group)
        ptrs = []
        for p, hb in enumerate(handles):
            if p == self.rank:
                ptrs.append(base_ptr)
            else:
                h = _HipIpcMemHandle()
                ctypes.memmove(ctypes.byref(h), hb, 64)
                ptr = ctypes.c_void_p()
                # hipIpcMemLazyEnablePeerAccess = 1
                self.check_hip(self.hip.hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1), f"hipIpcOpenMemHandle peer {p}")
                ptrs.append(ptr.value)
        return ptrs

    def run(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        if inp.dtype != torch.bfloat16 or not inp.is_contiguous():
            return None
        elems = inp.numel()
        if elems > self.MAX_ELEMS or elems % 64 != 0:
            return None
        slot = self.seq % self.SLOTS
        seq = self.seq
        self.seq += 1
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        if self.inplace:
            # In-place pull all-gather directly into caller's normal L2-cached `inp` tensor (zero IPC on output)
            args = _MeshAR32Args(
                src=inp.data_ptr(),
                out=(ctypes.c_void_p * 8)(*self.out_ptrs),  # used as 2-slot ag_inbox (1 shard/slot)
                rs_inbox=(ctypes.c_void_p * 8)(*self.inbox_ptrs),
                rs_flags=(ctypes.c_void_p * 8)(*self.rs_flag_ptrs),
                ag_flags=(ctypes.c_void_p * 8)(*self.ag_flag_ptrs),
                rank=self.rank,
                elems=elems,
                seq=seq,
            )
            params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
            rc = self.hip.hipModuleLaunchKernel(self.fn_inplace, 32, 1, 1, 512, 1, 1, 0, stream, params, None)
            self.check_hip(rc, "mesh_ar_bf16_32wg_512_inplace")
            return inp
        byte_off = slot * self.MAX_ELEMS * 2
        args = _MeshAR32Args(
            src=inp.data_ptr(),
            out=(ctypes.c_void_p * 8)(*(p + byte_off for p in self.out_ptrs)),
            rs_inbox=(ctypes.c_void_p * 8)(*self.inbox_ptrs),
            rs_flags=(ctypes.c_void_p * 8)(*self.rs_flag_ptrs),
            ag_flags=(ctypes.c_void_p * 8)(*self.ag_flag_ptrs),
            rank=self.rank,
            elems=elems,
            seq=seq,
        )
        params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
        rc = self.hip.hipModuleLaunchKernel(self.fn, 32, 1, 1, 512, 1, 1, 0, stream, params, None)
        self.check_hip(rc, "mesh_ar_bf16_32wg_512")
        return self.out_buf[slot, :elems].view(inp.shape)


def custom_bf16_allreduce(group, input_: torch.Tensor) -> Optional[torch.Tensor]:
    if not envs.SGLANG_PREFILL_AR_CUSTOM_BF16.get() or group.world_size != 8:
        return None
    key = (group.unique_name, input_.device.index)
    eng = _custom.get(key)
    if eng is None:
        try:
            eng = _CustomMeshAR32(group, input_.device)
        except Exception as e:  # noqa: BLE001
            logger.warning("custom 32-CU bf16 AR unavailable (%s); falling back", e)
            eng = False
        _custom[key] = eng
    if eng is False:
        return None
    return eng.run(input_)


def fly_fp16_allreduce(group, input_: torch.Tensor) -> Optional[torch.Tensor]:
    """aiter FlyQuickAllReduce, mesh, fp16 wire format, grid SGLANG_PREFILL_AR_FLY_FP16_GRID."""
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
    Uses a fixed ring of preallocated CUDA/HIP events per device: avoids both HSA-signal exhaustion (from
    allocating a new event per call) and ROCm hipEvent reuse deadlocks (recording an event while a prior
    hipStreamWaitEvent on the same event is still in flight on the GPU)."""
    dev = input_.device
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    ring = _comm_events.get(key)
    if ring is None:
        with torch.cuda.device(key):
            ring = _comm_events[key] = [
                [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(_COMM_EV_RING)],
                0,
            ]
    pairs, idx = ring
    ev_in, ev_out = pairs[idx]
    ring[1] = (idx + 1) % _COMM_EV_RING
    caller = torch.cuda.current_stream(dev)
    comm = get_comm_stream(dev)
    ev_in.record(caller)
    comm.wait_event(ev_in)
    with torch.cuda.stream(comm):
        out = fn(input_)
    result = input_ if out is None else out
    ev_out.record(comm)
    caller.wait_event(ev_out)
    input_.record_stream(comm)
    if result is not input_:
        result.record_stream(caller)
    return result
