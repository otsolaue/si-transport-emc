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

// Advance every electron by nsteps sampling steps, then reduce the samples: shared-memory tree reduction within the block, one atomicAdd per block.
__global__ void step_kernel(int n, double* x, double* y, double* z, int* ax, double* tau,
                            curandStatePhilox4_32_10_t* st, const double* __restrict__ cum,
                            Params P, int nsteps, double* sums) {
    extern __shared__ double sh[];                // NSUM * blockDim.x doubles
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
    for (int k = 0; k < NSUM; ++k) sh[k * B + t] = p[k];
    __syncthreads();
    for (int stride = B / 2; stride > 0; stride >>= 1) {
        if (t < stride) for (int k = 0; k < NSUM; ++k) sh[k * B + t] += sh[k * B + t + stride];
        __syncthreads();
    }
    if (t == 0) for (int k = 0; k < NSUM; ++k) atomicAdd(&sums[k], sh[k * B]);
}
