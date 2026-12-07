// support.h: everything that is not the GPU itself: options, rate tables, timers, the serial CPU reference, error checks and output
#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "physics.h"

#ifndef CPU_ONLY
#include <cuda_runtime.h>
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#endif

struct Opts {
    int n = 1000000, ncpu = 20000, tpb = 256, spl = 10;
    double time_ps = 5.0, skip_ps = 2.0, dt_fs = 5.0, gamma_factor = 1.1;
    unsigned long long seed = 1;
    const char* csv = nullptr;                              // append results here if set
    std::vector<double> fields{1e3, 3e3, 1e4, 3e4, 1e5};   // V/cm
    int launches() const;
    int skip_launches() const;
};

struct Result {
    double v, E, pops[3], self_frac, ev_per_step, wall, rate;
    long long overflow;
};

// Timer (wall clock)
struct Timer { double t0, t1; };
void startTime(Timer* t);
void stopTime(Timer* t);
double elapsedTime(const Timer& t);   // seconds

void parse_args(int argc, char** argv, Opts& o);

// Rate tables (cumulative, NE x NMECH) and per-field parameters
void build_tables(std::vector<double>& cum, Params& P, double field_vcm, const Opts& o);

// Turn per-launch sums into a Result
void finish_result(Result& r, const std::vector<double>& tot, const std::vector<double>& vs,
                   const std::vector<double>& Es, const double* last, int n, long long steps);

// Serial CPU reference running the same physics (verification and speedup baseline)
Result run_cpu(int n, double field_vcm, const Opts& o);

// Canali et al. (1975) fit to measured drift velocity, 300 K, cm/s
double canali(double field_vcm);

void print_header(const char* title);
void print_row(double field_vcm, const Result& r);

// Append one result row to o.csv (header written if the file is new)
void write_csv(const Opts& o, const char* device, int n, double field_vcm, const Result& r);
