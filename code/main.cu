// main.cu: host program for si-transport-emc.
//
// Ensemble Monte Carlo for electrons in bulk Si at 300 K, field along <111>. For each field: set up tables, allocate device memory, launch the kernels, collect ensemble averages, compare with measurement and the CPU reference.
#include "support.h"

#ifndef CPU_ONLY
#include "kernel.cu"

static Result run_gpu(double field_vcm, const Opts& o) {
    const int n = o.n, tpb = o.tpb, blocks = (n + tpb - 1) / tpb;
    Params P; std::vector<double> cum;
    build_tables(cum, P, field_vcm, o);

    // ---- allocate and copy ----
    double *x, *y, *z, *tau, *d_cum, *d_sums; int* ax; curandStatePhilox4_32_10_t* st;
    CUDA_CHECK(cudaMalloc(&x, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&y, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&z, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&tau, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ax, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st, n * sizeof(*st)));
    CUDA_CHECK(cudaMalloc(&d_cum, cum.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sums, NSUM * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_cum, cum.data(), cum.size() * sizeof(double), cudaMemcpyHostToDevice));

    // ---- initialize electrons ----
    init_kernel<<<blocks, tpb>>>(n, x, y, z, ax, tau, st, sqrt(P.MD * KT) / HBAR, P.Gam, o.seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- time stepping ----
    int launches = o.launches(), skip = o.skip_launches();
    std::vector<double> tot(NSUM, 0.0), vs, Es; double last[NSUM] = {0};
#ifdef REDUCE_TREE
    size_t shmem = (size_t)NSUM * tpb * sizeof(double);   // v0 tree reduction: > 48 KB at 1024 threads/block, so the launch fails
#else
    size_t shmem = 0;                                      // warp shuffle: static shared memory only (kernel.cu)
#endif
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int L = 0; L < launches; ++L) {
        CUDA_CHECK(cudaMemset(d_sums, 0, NSUM * sizeof(double)));
        step_kernel<<<blocks, tpb, shmem>>>(n, x, y, z, ax, tau, st, d_cum, P, o.spl, d_sums);
        CUDA_CHECK(cudaMemcpy(last, d_sums, NSUM * sizeof(double), cudaMemcpyDeviceToHost));  // also syncs
        for (int k = 0; k < NSUM; ++k) tot[k] += last[k];
        if (L >= skip) { vs.push_back(last[S_V] / n); Es.push_back(last[S_E] / n); }
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    CUDA_CHECK(cudaGetLastError());
    float ms; cudaEventElapsedTime(&ms, e0, e1);

    Result r; r.wall = ms * 1e-3;
    long long steps = (long long)launches * o.spl;
    finish_result(r, tot, vs, Es, last, n, steps);
    r.rate = (double)n * steps / r.wall;

    // ---- free ----
    cudaFree(x); cudaFree(y); cudaFree(z); cudaFree(tau); cudaFree(ax); cudaFree(st);
    cudaFree(d_cum); cudaFree(d_sums);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return r;
}
#endif

int main(int argc, char** argv) {
    Opts o;
    parse_args(argc, argv, o);
    printf("si-transport-emc | Si 300 K, F || <111> | %.1f ps per field (first %.1f ps discarded), "
           "dt %.1f fs, %d steps/launch\n", o.time_ps, o.skip_ps, o.dt_fs, o.spl);

#ifndef CPU_ONLY
#ifdef REDUCE_TREE
    const char* reduction = "shared-memory tree";
#else
    const char* reduction = "warp shuffle";
    if (o.tpb % 32 != 0 || o.tpb < 32 || o.tpb > 1024) {   // full warps only, at most 32 warps per block
        fprintf(stderr, "error: --tpb must be a multiple of 32 between 32 and 1024 (got %d)\n", o.tpb);
        return 1;
    }
#endif
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (cc %d.%d, %d SMs) | %d electrons, %d threads/block, %s reduction\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, o.n, o.tpb, reduction);
    std::vector<Result> g;
    print_header("GPU");
    for (double F : o.fields) { g.push_back(run_gpu(F, o)); print_row(F, g.back()); write_csv(o, "gpu", o.n, F, g.back()); }
#endif

    if (o.ncpu > 0) {
        std::vector<Result> c;
        char title[96]; snprintf(title, sizeof title, "CPU reference (1 core, %d electrons)", o.ncpu);
        print_header(title);
        for (double F : o.fields) { c.push_back(run_cpu(o.ncpu, F, o)); print_row(F, c.back()); write_csv(o, "cpu", o.ncpu, F, c.back()); }
#ifndef CPU_ONLY
        printf("\nSpeedup (GPU e-steps/s over 1 CPU core):");
        for (size_t k = 0; k < c.size(); ++k) printf("  %.0f kV/cm: %.0fx", o.fields[k] / 1e3, g[k].rate / c[k].rate);
        printf("\n");
#endif
    }
    printf("\nref = Canali et al. (1975) fit. Expect |diff| <~ 10%%, pops ~0.33 each, no OVERFLOW.\n");
    return 0;
}
