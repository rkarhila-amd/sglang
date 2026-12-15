// gfx950 small-M bf16 x fp32 router GEMV, M <= 32, N % NT == 0, K % 256 == 0:
//   out[m, n] = sum_k float(x[m, k]) * w[n, k]
// A workgroup owns NT expert rows of w and all K, split across WAVES waves (WAVES * 64 threads).
// Each lane loads 4 fp32 weights (16 bytes, nontemporal) and 4 bf16 activations (8 bytes) per step,
// accumulating M_TILE x NT fp32 partials. Reduction is deterministic: fixed-order __shfl_down
// across the 64 lanes of each wave, then fixed-order summation across WAVES in LDS (no atomics).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

struct Args {
    const uint16_t* x;
    const float* w;
    float* out;
    int32_t M, N, K, lda;
};

__device__ __forceinline__ float bf2f(uint32_t h) {
    return __uint_as_float(h << 16);
}

template <int M_TILE, int NT, int WAVES>
__device__ __forceinline__ void router_gemv_body(const Args& a) {
    constexpr int BLOCK = WAVES * 64;
    constexpr int K_STEP = BLOCK * 4;
    __shared__ float s_red[WAVES][M_TILE * NT];

    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int nb = blockIdx.x * NT;
    const int k_start = wave * 256 + lane * 4;

    float acc[M_TILE][NT];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[m][t] = 0.0f;
        }
    }

    for (int k = k_start; k < a.K; k += K_STEP) {
        f32x4 wv[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            wv[t] = __builtin_nontemporal_load(
                (const f32x4*)(a.w + (size_t)(nb + t) * a.K + k));
        }

        // Process x in chunks of 8 rows to keep VGPR pressure low for M_TILE = 32.
        #pragma unroll
        for (int m0 = 0; m0 < M_TILE; m0 += 8) {
            u32x2 xv[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + r;
                if (m < a.M) {
                    xv[r] = *(const u32x2*)(a.x + (size_t)m * a.lda + k);
                } else {
                    xv[r] = u32x2{0, 0};
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + r;
                const float x0 = bf2f(xv[r][0] & 0xffffu);
                const float x1 = bf2f(xv[r][0] >> 16);
                const float x2 = bf2f(xv[r][1] & 0xffffu);
                const float x3 = bf2f(xv[r][1] >> 16);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[m][t] += x0 * wv[t][0];
                    acc[m][t] += x1 * wv[t][1];
                    acc[m][t] += x2 * wv[t][2];
                    acc[m][t] += x3 * wv[t][3];
                }
            }
        }
    }

    // Intra-wave deterministic tree reduction across 64 lanes -> lane 0.
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[m][t];
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                v += __shfl_down(v, off);
            }
            if (lane == 0) {
                s_red[wave][m * NT + t] = v;
            }
        }
    }
    __syncthreads();

    // Inter-wave fixed-order reduction in LDS -> fp32 output.
    for (int e = threadIdx.x; e < M_TILE * NT; e += BLOCK) {
        const int m = e / NT;
        const int t = e % NT;
        if (m >= a.M) continue;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            sum += s_red[w][e];
        }
        a.out[(size_t)m * a.N + (nb + t)] = sum;
    }
}

#define ROUTER_BF16_FP32(M_TILE, NT, WAVES)                                                      \
    extern "C" __global__ void __launch_bounds__(WAVES * 64)                                     \
        router_bf16_fp32_m##M_TILE##_n##NT##_w##WAVES(Args a) {                                  \
        router_gemv_body<M_TILE, NT, WAVES>(a);                                                  \
    }

ROUTER_BF16_FP32(8, 2, 8)
ROUTER_BF16_FP32(8, 2, 12)
ROUTER_BF16_FP32(8, 2, 16)
ROUTER_BF16_FP32(8, 4, 8)
ROUTER_BF16_FP32(8, 4, 12)
ROUTER_BF16_FP32(8, 4, 16)
ROUTER_BF16_FP32(8, 8, 8)
ROUTER_BF16_FP32(8, 8, 12)
ROUTER_BF16_FP32(8, 8, 16)
ROUTER_BF16_FP32(16, 2, 12)
ROUTER_BF16_FP32(32, 2, 12)
