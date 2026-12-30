// kernel.cu: GPU kernels, one thread per electron
#include <curand_kernel.h>
#include "physics.h"

struct GpuRng {
    curandStatePhilox4_32_10_t* st;
    __device__ double u() { return curand_uniform_double(st); }   // (0, 1]
};

// Thermal initial state, random valley axis, first flight time, and one independent Philox subsequence per electron.
__global__ void init_kernel(int n, double* x, double* y, double* z, int* ax, double* tau,
                            curandStatePhilox4_32_10_t* st, double sigma, double Gam,
                            unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    curand_init(seed, i, 0, &st[i]);
    x[i] = sigma * curand_normal_double(&st[i]);
    y[i] = sigma * curand_normal_double(&st[i]);
    z[i] = sigma * curand_normal_double(&st[i]);
    int a = (int)(curand_uniform_double(&st[i]) * 3.0);
    ax[i] = a > 2 ? 2 : a;
    tau[i] = -log(curand_uniform_double(&st[i])) / Gam;
}

// WP4: block reduction of the NSUM per-thread samples.
//   default:          warp shuffle within each warp, then the first warp reduces the per-warp partial sums.
//                     Static shared memory NSUM * 32 doubles (1.8 KB) whatever the block size, so 1024 threads/block works.
//   -DREDUCE_TREE:    v0's shared-memory tree (NSUM * blockDim.x doubles of dynamic shared memory), kept for the A/B measurement.
// Both need every thread of the block to reach the reduction, so threads with i >= n contribute zeros instead of returning.
#ifndef REDUCE_TREE
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ double warp_sum(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL_MASK, v, off);
    return v;                                     // complete only in lane 0
}
#endif

// Register cap: __launch_bounds__(1024) limits step_kernel to 64 registers per thread, so a 1024-thread block fits in
// the SM's 65536 registers and occupancy at 256 threads/block rises from 2 blocks/SM (92 registers, uncapped
// shuffle) to 4. Costs 32 bytes of spills. -DSTEP_UNBOUNDED builds without the cap, for the comparison.
#ifdef STEP_UNBOUNDED
#define STEP_BOUNDS
#else
#define STEP_BOUNDS __launch_bounds__(1024)
#endif

// Advance every electron by nsteps sampling steps, then reduce the samples within the block, one atomicAdd per block and sum.
// Shuffle version: blockDim.x must be a multiple of 32 (checked on the host).
__global__ void STEP_BOUNDS step_kernel(int n, double* x, double* y, double* z, int* ax, double* tau,
                            curandStatePhilox4_32_10_t* st, const double* __restrict__ cum,
                            Params P, int nsteps, double* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = threadIdx.x, B = blockDim.x;
    double p[NSUM] = {0};
    if (i < n) {
        // state into registers: one global read and one write per electron per launch
        double xi = x[i], yi = y[i], zi = z[i], ti = tau[i];
        int ai = ax[i];
        curandStatePhilox4_32_10_t s = st[i];
        GpuRng rng{&s};
        advance(xi, yi, zi, ai, ti, rng, P, cum, nsteps, p);
        x[i] = xi; y[i] = yi; z[i] = zi; tau[i] = ti; ax[i] = ai; st[i] = s;
    }
#ifdef REDUCE_TREE
    extern __shared__ double sh[];                // NSUM * blockDim.x doubles
    for (int k = 0; k < NSUM; ++k) sh[k * B + t] = p[k];
    __syncthreads();
    for (int stride = B / 2; stride > 0; stride >>= 1) {
        if (t < stride) for (int k = 0; k < NSUM; ++k) sh[k * B + t] += sh[k * B + t + stride];
        __syncthreads();
    }
    if (t == 0) for (int k = 0; k < NSUM; ++k) atomicAdd(&sums[k], sh[k * B]);
#else
    __shared__ double wsum[NSUM][32];             // one partial sum per warp and quantity (at most 32 warps per block)
    const int lane = t & 31, warp = t >> 5, nwarps = B >> 5;
    for (int k = 0; k < NSUM; ++k) {
        double v = warp_sum(p[k]);
        if (lane == 0) wsum[k][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        for (int k = 0; k < NSUM; ++k) {
            double v = warp_sum(lane < nwarps ? wsum[k][lane] : 0.0);
            if (lane == 0) atomicAdd(&sums[k], v);
        }
    }
#endif
}
