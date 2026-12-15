// Custom 32-CU (1 WG/CU, 1 CU per Shader Engine on MI355X) bf16 two-shot mesh all-reduce (8 GPUs, xGMI IPC).
// Exact fp32 accumulation (single bf16 rounding, ~0.17% rel L2 — half RCCL bf16's error), ~298 GB/s bus BW.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

struct MeshAR32Args {
    const uint16_t* src;       // local input [elems] bf16
    uint16_t* out[8];          // IPC peer output pointers [elems] bf16
    uint16_t* rs_inbox[8];     // IPC peer rs_inbox pointers [8 * max_shard_elems] bf16
    uint32_t* rs_flags[8];     // IPC peer flags [32 * 8]
    uint32_t* ag_flags[8];     // IPC peer flags [32 * 8]
    int32_t rank;
    int32_t elems;             // divisible by 64 (8 ranks * 8 bf16 per u32x4)
    uint32_t seq;
};

__device__ __forceinline__ uint32_t ld_sys(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_sys(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float bf2f(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

extern "C" __global__ void __launch_bounds__(512, 1) mesh_ar_bf16_32wg_512(MeshAR32Args a) {
    constexpr int NWG = 32;
    constexpr int TPB = 512;
    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int rank = a.rank;
    const int shard_v4 = (a.elems >> 3) >> 3;  // u32x4 per rank shard
    const int base_v4 = (int)(((int64_t)wg * shard_v4) / NWG);
    const int end_v4  = (int)(((int64_t)(wg + 1) * shard_v4) / NWG);
    const int wg_v4   = end_v4 - base_v4;

    const u32x4* src_v4 = (const u32x4*)a.src;
    const uint32_t tag = a.seq;

    // 1. Reduce-scatter: push all 7 peers interleaved
    for (int i = tid; i < wg_v4; i += TPB) {
        #pragma unroll
        for (int step = 1; step < 8; ++step) {
            const int p = (rank + step) & 7;
            u32x4 v = __builtin_nontemporal_load(src_v4 + (size_t)p * shard_v4 + base_v4 + i);
            __builtin_nontemporal_store(v, (u32x4*)a.rs_inbox[p] + (size_t)rank * shard_v4 + base_v4 + i);
        }
    }
    __syncthreads();
    if (tid < 7) {
        const int p = (rank + 1 + tid) & 7;
        st_sys(a.rs_flags[p] + (wg * 8 + rank), tag);
    }

    // 2. Wait for all 7 peers' reduce-scatter slices
    if (tid < 7) {
        const int src_p = (rank + 1 + tid) & 7;
        const uint32_t* fp = a.rs_flags[rank] + (wg * 8 + src_p);
        while (ld_sys(fp) != tag) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();

    // 3. Local fp32 sum -> local out + push to all 7 peers' out (all-gather)
    const u32x4* own_s = src_v4 + (size_t)rank * shard_v4 + base_v4;
    const u32x4* inbox = (const u32x4*)a.rs_inbox[rank];
    const size_t out_off_v4 = (size_t)rank * shard_v4 + base_v4;
    u32x4* own_out = (u32x4*)a.out[rank] + out_off_v4;

    for (int i = tid; i < wg_v4; i += TPB) {
        float acc[8];
        u32x4 v = __builtin_nontemporal_load(own_s + i);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[2 * k]     = bf2f((uint16_t)(v[k] & 0xffffu));
            acc[2 * k + 1] = bf2f((uint16_t)(v[k] >> 16));
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p == rank) continue;
            u32x4 pv = __builtin_nontemporal_load(inbox + (size_t)p * shard_v4 + base_v4 + i);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[2 * k]     += bf2f((uint16_t)(pv[k] & 0xffffu));
                acc[2 * k + 1] += bf2f((uint16_t)(pv[k] >> 16));
            }
        }
        u32x4 res;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            res[k] = (uint32_t)f2bf(acc[2 * k]) | ((uint32_t)f2bf(acc[2 * k + 1]) << 16);
        }
        __builtin_nontemporal_store(res, own_out + i);
        #pragma unroll
        for (int step = 1; step < 8; ++step) {
            const int p = (rank + step) & 7;
            __builtin_nontemporal_store(res, (u32x4*)a.out[p] + out_off_v4 + i);
        }
    }
    __syncthreads();
    if (tid < 7) {
        const int p = (rank + 1 + tid) & 7;
        st_sys(a.ag_flags[p] + (wg * 8 + rank), tag);
    }

    // 4. Wait for all 7 peers' all-gather slices (also guarantees rs_inbox is safe for next call)
    if (tid < 7) {
        const int src_p = (rank + 1 + tid) & 7;
        const uint32_t* fp = a.ag_flags[rank] + (wg * 8 + src_p);
        while (ld_sys(fp) != tag) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();
}

// In-place variant: pull all-gather directly into caller's normal L2-cached `src` tensor (never IPC-exported!),
// so downstream add_rmsnorm_quant reads L2-cached memory instead of uncached IPC memory.
// Uses `out[p]` as peer p's 2-slot ag_inbox (only 1 shard per slot = 25 MB/slot; slot = seq & 1).
extern "C" __global__ void __launch_bounds__(512, 1) mesh_ar_bf16_32wg_512_inplace(MeshAR32Args a) {
    constexpr int NWG = 32;
    constexpr int TPB = 512;
    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int rank = a.rank;
    const int shard_v4 = (a.elems >> 3) >> 3;
    const int base_v4 = (int)(((int64_t)wg * shard_v4) / NWG);
    const int end_v4  = (int)(((int64_t)(wg + 1) * shard_v4) / NWG);
    const int wg_v4   = end_v4 - base_v4;

    u32x4* io_v4 = (u32x4*)a.src;
    const uint32_t tag = a.seq;
    const int slot = tag & 1;

    // 1. Reduce-scatter: push all 7 peers interleaved into peer[p].rs_inbox[rank]
    for (int i = tid; i < wg_v4; i += TPB) {
        #pragma unroll
        for (int step = 1; step < 8; ++step) {
            const int p = (rank + step) & 7;
            u32x4 v = __builtin_nontemporal_load(io_v4 + (size_t)p * shard_v4 + base_v4 + i);
            __builtin_nontemporal_store(v, (u32x4*)a.rs_inbox[p] + (size_t)rank * shard_v4 + base_v4 + i);
        }
    }
    __syncthreads();
    if (tid < 7) {
        const int p = (rank + 1 + tid) & 7;
        st_sys(a.rs_flags[p] + (wg * 8 + rank), tag);
    }

    // 2. Wait for all 7 peers' reduce-scatter slices (also guarantees every peer has finished reading own io_v4)
    if (tid < 7) {
        const int src_p = (rank + 1 + tid) & 7;
        const uint32_t* fp = a.rs_flags[rank] + (wg * 8 + src_p);
        while (ld_sys(fp) != tag) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();

    // 3. Local fp32 sum -> write own shard to own cached io_v4 AND to own ag_inbox[slot] (a.out[rank] + slot*shard)
    u32x4* own_io = io_v4 + (size_t)rank * shard_v4 + base_v4;
    const u32x4* inbox = (const u32x4*)a.rs_inbox[rank];
    const size_t ag_slot_v4 = (size_t)slot * shard_v4;
    u32x4* own_ag = (u32x4*)a.out[rank] + ag_slot_v4 + base_v4;

    for (int i = tid; i < wg_v4; i += TPB) {
        float acc[8];
        u32x4 v = own_io[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[2 * k]     = bf2f((uint16_t)(v[k] & 0xffffu));
            acc[2 * k + 1] = bf2f((uint16_t)(v[k] >> 16));
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p == rank) continue;
            u32x4 pv = __builtin_nontemporal_load(inbox + (size_t)p * shard_v4 + base_v4 + i);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[2 * k]     += bf2f((uint16_t)(pv[k] & 0xffffu));
                acc[2 * k + 1] += bf2f((uint16_t)(pv[k] >> 16));
            }
        }
        u32x4 res;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            res[k] = (uint32_t)f2bf(acc[2 * k]) | ((uint32_t)f2bf(acc[2 * k + 1]) << 16);
        }
        own_io[i] = res;  // normal cached store into caller's PyTorch tensor
        __builtin_nontemporal_store(res, own_ag + i);
    }
    __syncthreads();
    if (tid < 7) {
        const int p = (rank + 1 + tid) & 7;
        st_sys(a.ag_flags[p] + (wg * 8 + rank), tag);
    }

    // 4. Wait for all 7 peers' reduced shards to land in peer[p].ag_inbox[slot]
    if (tid < 7) {
        const int src_p = (rank + 1 + tid) & 7;
        const uint32_t* fp = a.ag_flags[rank] + (wg * 8 + src_p);
        while (ld_sys(fp) != tag) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();

    // 5. Pull all-gather: read 7 peers' reduced shards from peer[p].ag_inbox[slot] -> write to own cached io_v4
    for (int i = tid; i < wg_v4; i += TPB) {
        #pragma unroll
        for (int step = 1; step < 8; ++step) {
            const int p = (rank + step) & 7;
            u32x4 v = __builtin_nontemporal_load((const u32x4*)a.out[p] + ag_slot_v4 + base_v4 + i);
            io_v4[(size_t)p * shard_v4 + base_v4 + i] = v;  // normal cached store!
        }
    }
    __syncthreads();
    // 6. Signal rs_flags with tag | 0x80000000u (reuse rs_flags!) so peers know ag_inbox[slot] is safe to overwrite
    const uint32_t done_tag = tag | 0x80000000u;
    if (tid < 7) {
        const int p = (rank + 1 + tid) & 7;
        st_sys(a.rs_flags[p] + (wg * 8 + rank), done_tag);
    }
    if (tid < 7) {
        const int src_p = (rank + 1 + tid) & 7;
        const uint32_t* fp = a.rs_flags[rank] + (wg * 8 + src_p);
        while (ld_sys(fp) != done_tag) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();
}
