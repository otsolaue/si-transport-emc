// physics.h: the EMC physics model, shared by the GPU kernel and the CPU reference
//
// Si at 300 K, Jacoboni-Reggiani model: six X valleys stored as 3 axes, nonparabolic band, Herring-Vogt transformed momentum k*, acoustic + six intervalley phonons, constant-Gamma self-scattering. See docs/emc_physics_explained.md.
#pragma once
#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#define __restrict__
#endif

// ---------------- constants (SI) ----------------
constexpr double Q = 1.602176634e-19, HBAR = 1.054571817e-34, KB = 1.380649e-23, M0 = 9.1093837015e-31;
constexpr double TL = 300.0, KT = KB * TL;
constexpr double ML = 0.916 * M0, MT = 0.19 * M0;          // longitudinal / transverse mass
constexpr double ALPHA = 0.5 / Q;                          // nonparabolicity, 1/J
constexpr double RHO = 2329.0, UL = 9.0e3, XI = 9.0 * Q;   // density, sound velocity, acoustic DP
constexpr double PI = 3.14159265358979323846;
constexpr int NMECH = 13;                                  // acoustic + 6 phonons x (abs, em)
constexpr double DE = 1e-3 * Q;                            // energy grid step
constexpr int NE = 2001;                                   // grid 0 ... 2 eV

// Everything a thread needs, passed by value to the kernel
struct Params {
    double MD, Gam, dt;
    double acc[3][3];   // dk*/dt for an electron on axis a, component i
    double vf[3][3];    // v_i = vf[a][i] * k*_i / (1 + 2 alpha E)
    double Fhat[3];     // field direction
    double dEm[NMECH];  // energy change of each mechanism
    int isf[NMECH];     // 1 = f-type (changes valley axis)
};

// Quantities summed over electrons in each launch
enum { S_V, S_E, S_EV, S_REAL, S_OVER, S_AX0, S_AX1, NSUM };

// Energy from transformed momentum (nonparabolic, cancellation-free form)
HD inline double energy(double x, double y, double z, double MD) {
    double g = HBAR * HBAR * (x * x + y * y + z * z) / (2.0 * MD);
    return 2.0 * g / (1.0 + sqrt(1.0 + 4.0 * ALPHA * g));
}

// Advance one electron by nsteps sampling steps of length P.dt, then add its sample
// to sums[]. Rng must provide u(): uniform in (0, 1].
template <class Rng>
HD inline void advance(double& x, double& y, double& z, int& ax, double& tau,
                       Rng& rng, const Params& P, const double* __restrict__ cum,
                       int nsteps, double* sums) {
    for (int s = 0; s < nsteps; ++s) {
        double remaining = P.dt;
        while (tau < remaining) {                      // scatters again within this step
            x += P.acc[ax][0] * tau; y += P.acc[ax][1] * tau; z += P.acc[ax][2] * tau;
            remaining -= tau;

            // ---- scattering event ----
            sums[S_EV] += 1.0;
            double E = energy(x, y, z, P.MD);
            int ie = (int)(E / DE);
            if (ie >= NE) { ie = NE - 1; sums[S_OVER] += 1.0; }
            double r = rng.u() * P.Gam;
            const double* row = cum + (size_t)ie * NMECH;
            int j = -1;
            for (int m = 0; m < NMECH; ++m) if (r < row[m]) { j = m; break; }
            if (j >= 0) {                              // else: self-scattering, nothing changes
                double Ef = E + P.dEm[j];
                if (Ef > 0.0) {                        // grid-rounding guard
                    sums[S_REAL] += 1.0;
                    if (P.isf[j]) ax = (ax + (rng.u() < 0.5 ? 1 : 2)) % 3;
                    double k = sqrt(2.0 * P.MD * Ef * (1.0 + ALPHA * Ef)) / HBAR;
                    double c = 1.0 - 2.0 * rng.u();
                    double sn = sqrt(fmax(0.0, 1.0 - c * c));
                    double ph = 2.0 * PI * rng.u();
                    x = k * sn * cos(ph); y = k * sn * sin(ph); z = k * c;
                }
            }
            tau = -log(rng.u()) / P.Gam;               // next flight time
        }
        x += P.acc[ax][0] * remaining; y += P.acc[ax][1] * remaining; z += P.acc[ax][2] * remaining;
        tau -= remaining;
    }
    double E = energy(x, y, z, P.MD);
    double v = (P.vf[ax][0] * x * P.Fhat[0] + P.vf[ax][1] * y * P.Fhat[1] + P.vf[ax][2] * z * P.Fhat[2])
               / (1.0 + 2.0 * ALPHA * E);
    sums[S_V] += -v;                                   // electrons move against the field
    sums[S_E] += E;
    if (ax == 0) sums[S_AX0] += 1.0;
    else if (ax == 1) sums[S_AX1] += 1.0;
}
