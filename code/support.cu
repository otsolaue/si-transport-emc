// support.cu: options, rate tables, timers, CPU reference and output
#include <chrono>
#include <cstdint>
#include <cstring>
#include "support.h"

// ---------------- timer ----------------
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void startTime(Timer* t) { t->t0 = now(); }
void stopTime(Timer* t) { t->t1 = now(); }
double elapsedTime(const Timer& t) { return t.t1 - t.t0; }

// ---------------- options ----------------
int Opts::launches() const { return (int)lround(time_ps * 1e3 / dt_fs / spl); }
int Opts::skip_launches() const { return (int)lround(skip_ps * 1e3 / dt_fs / spl); }

static void usage() {
    printf("usage: emc [--n GPU_ELECTRONS] [--cpu CPU_ELECTRONS (0 = skip)] [--fields kV/cm,kV/cm,...]\n"
           "           [--time PS] [--skip PS] [--dt FS] [--spl STEPS_PER_LAUNCH] [--tpb THREADS_PER_BLOCK]\n"
           "           [--gamma-factor F] [--seed S] [--csv FILE]\n");
}

void parse_args(int argc, char** argv, Opts& o) {
    for (int a = 1; a < argc; ++a) {
        auto need = [&]() -> char* { if (a + 1 >= argc) { usage(); exit(1); } return argv[++a]; };
        if (!strcmp(argv[a], "--n")) o.n = atoi(need());
        else if (!strcmp(argv[a], "--cpu")) o.ncpu = atoi(need());
        else if (!strcmp(argv[a], "--time")) o.time_ps = atof(need());
        else if (!strcmp(argv[a], "--skip")) o.skip_ps = atof(need());
        else if (!strcmp(argv[a], "--dt")) o.dt_fs = atof(need());
        else if (!strcmp(argv[a], "--spl")) o.spl = atoi(need());
        else if (!strcmp(argv[a], "--tpb")) o.tpb = atoi(need());
        else if (!strcmp(argv[a], "--gamma-factor")) o.gamma_factor = atof(need());
        else if (!strcmp(argv[a], "--seed")) o.seed = strtoull(need(), nullptr, 10);
        else if (!strcmp(argv[a], "--csv")) o.csv = need();
        else if (!strcmp(argv[a], "--fields")) {
            o.fields.clear();
            for (char* tok = strtok(need(), ","); tok; tok = strtok(nullptr, ",")) o.fields.push_back(atof(tok) * 1e3);
        } else { usage(); exit(strcmp(argv[a], "--help") ? 1 : 0); }
    }
    if (o.tpb & (o.tpb - 1)) { fprintf(stderr, "--tpb must be a power of 2\n"); exit(1); }
}

// ---------------- rate tables ----------------
struct Phonon { double Tph, D; int Z, f; };     // T_phonon (K), D (1e8 eV/cm), Z_f, f-type?
static const Phonon PH[6] = {{140, 0.5, 1, 0}, {215, 0.8, 1, 0}, {720, 11.0, 1, 0},
                             {220, 0.3, 4, 1}, {550, 2.0, 4, 1}, {685, 2.0, 4, 1}};

void build_tables(std::vector<double>& cum, Params& P, double field_vcm, const Opts& o) {
    P.MD = cbrt(ML * MT * MT);
    const double MD = P.MD;
    std::vector<double> rates((size_t)NE * NMECH, 0.0);

    double c_ac = sqrt(2.0) * pow(MD, 1.5) * KT * XI * XI / (PI * pow(HBAR, 4) * RHO * UL * UL);
    for (int i = 0; i < NE; ++i) {
        double E = i * DE;
        rates[(size_t)i * NMECH] = c_ac * sqrt(E * (1 + ALPHA * E)) * (1 + 2 * ALPHA * E);
    }
    P.dEm[0] = 0.0; P.isf[0] = 0;
    for (int p = 0; p < 6; ++p) {
        double hw = KB * PH[p].Tph, w = hw / HBAR, Dsi = PH[p].D * 1e8 * 100.0 * Q;
        double Nq = 1.0 / expm1(hw / KT);
        double c = PH[p].Z * pow(MD, 1.5) * Dsi * Dsi / (sqrt(2.0) * PI * pow(HBAR, 3) * RHO * w);
        for (int s = 0; s < 2; ++s) {                  // 0 = absorption, 1 = emission
            int m = 1 + 2 * p + s;
            double sign = s == 0 ? 1.0 : -1.0, occ = s == 0 ? Nq : Nq + 1.0;
            P.dEm[m] = sign * hw; P.isf[m] = PH[p].f;
            for (int i = 0; i < NE; ++i) {
                double Ef = i * DE + sign * hw;
                rates[(size_t)i * NMECH + m] = Ef > 0 ? c * occ * sqrt(Ef * (1 + ALPHA * Ef)) * (1 + 2 * ALPHA * Ef) : 0.0;
            }
        }
    }
    cum.assign((size_t)NE * NMECH, 0.0);
    double maxtot = 0.0;
    for (int i = 0; i < NE; ++i) {
        double s = 0.0;
        for (int m = 0; m < NMECH; ++m) { s += rates[(size_t)i * NMECH + m]; cum[(size_t)i * NMECH + m] = s; }
        maxtot = fmax(maxtot, s);
    }
    P.Gam = o.gamma_factor * maxtot;
    P.dt = o.dt_fs * 1e-15;

    double F = field_vcm * 100.0, inv3 = 1.0 / sqrt(3.0);   // V/m, along <111>
    for (int i = 0; i < 3; ++i) P.Fhat[i] = inv3;
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < 3; ++i) {
            double m = (a == i) ? ML : MT;
            P.acc[a][i] = -Q * F * P.Fhat[i] / HBAR * sqrt(MD / m);
            P.vf[a][i] = HBAR / sqrt(m * MD);
        }
}

void finish_result(Result& r, const std::vector<double>& tot, const std::vector<double>& vs,
                   const std::vector<double>& Es, const double* last, int n, long long steps) {
    double sv = 0, se = 0;
    for (double v : vs) sv += v;
    for (double e : Es) se += e;
    r.v = sv / vs.size() * 100.0;                 // cm/s
    r.E = se / Es.size() / Q * 1e3;               // meV
    r.pops[0] = last[S_AX0] / n; r.pops[1] = last[S_AX1] / n; r.pops[2] = 1 - r.pops[0] - r.pops[1];
    r.self_frac = 1.0 - tot[S_REAL] / fmax(tot[S_EV], 1.0);
    r.ev_per_step = tot[S_EV] / ((double)n * steps);
    r.overflow = (long long)tot[S_OVER];
}

// ---------------- CPU reference ----------------
struct CpuRng {                                   // splitmix64
    uint64_t s;
    HD double u() {                               // uniform in (0, 1]; HD only to keep nvcc quiet
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return ((z >> 11) + 1) * (1.0 / 9007199254740992.0);
    }
    HD double normal() { double a = u(), b = u(); return sqrt(-2.0 * log(a)) * cos(2.0 * PI * b); }
};

Result run_cpu(int n, double field_vcm, const Opts& o) {
    Params P; std::vector<double> cum;
    build_tables(cum, P, field_vcm, o);
    std::vector<double> x(n), y(n), z(n), tau(n); std::vector<int> ax(n);
    std::vector<CpuRng> rng(n);
    double sigma = sqrt(P.MD * KT) / HBAR;
    for (int i = 0; i < n; ++i) {
        rng[i].s = o.seed * 0x100000001B3ull + i;
        x[i] = sigma * rng[i].normal(); y[i] = sigma * rng[i].normal(); z[i] = sigma * rng[i].normal();
        ax[i] = (int)(rng[i].u() * 3.0); if (ax[i] > 2) ax[i] = 2;
        tau[i] = -log(rng[i].u()) / P.Gam;
    }
    int launches = o.launches(), skip = o.skip_launches();
    std::vector<double> tot(NSUM, 0.0), vs, Es; double last[NSUM] = {0};
    Timer t; startTime(&t);
    for (int L = 0; L < launches; ++L) {
        double s[NSUM] = {0};
        for (int i = 0; i < n; ++i) advance(x[i], y[i], z[i], ax[i], tau[i], rng[i], P, cum.data(), o.spl, s);
        for (int k = 0; k < NSUM; ++k) { tot[k] += s[k]; last[k] = s[k]; }
        if (L >= skip) { vs.push_back(s[S_V] / n); Es.push_back(s[S_E] / n); }
    }
    stopTime(&t);
    Result r; r.wall = elapsedTime(t);
    long long steps = (long long)launches * o.spl;
    finish_result(r, tot, vs, Es, last, n, steps);
    r.rate = (double)n * steps / r.wall;
    return r;
}

// ---------------- reference data and output ----------------
double canali(double F) {
    double vm = 1.53e9 * pow(TL, -0.87), Ec = 1.01 * pow(TL, 1.55), b = 2.57e-2 * pow(TL, 0.66);
    return (vm / Ec) * F / pow(1 + pow(F / Ec, b), 1 / b);
}

void print_header(const char* title) {
    printf("\n%s\n%10s %11s %11s %6s %10s %8s %7s %8s %10s %15s\n", title, "F (kV/cm)", "v_d (cm/s)", "ref (cm/s)",
           "diff", "<E> (meV)", "self-sc.", "ev/step", "wall (s)", "e-steps/s", "pops x/y/z");
}

void print_row(double F, const Result& r) {
    double ref = canali(F);
    printf("%10.1f %11.3e %11.3e %+5.0f%% %10.1f %8.3f %7.2f %8.3f %10.2e  %4.2f/%4.2f/%4.2f%s\n",
           F / 1e3, r.v, ref, 100 * (r.v - ref) / ref, r.E, r.self_frac, r.ev_per_step, r.wall, r.rate,
           r.pops[0], r.pops[1], r.pops[2], r.overflow ? "  OVERFLOW" : "");
}

void write_csv(const Opts& o, const char* device, int n, double F, const Result& r) {
    if (!o.csv) return;
    FILE* f = fopen(o.csv, "a");
    if (!f) { perror(o.csv); return; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "device,n,tpb,spl,dt_fs,time_ps,gamma_factor,seed,field_kVcm,v_cms,ref_cms,E_meV,"
                   "self_frac,ev_per_step,wall_s,esteps_per_s,pop_x,pop_y,pop_z,overflow\n");
    fprintf(f, "%s,%d,%d,%d,%g,%g,%g,%llu,%g,%.6e,%.6e,%.4f,%.5f,%.4f,%.6e,%.6e,%.4f,%.4f,%.4f,%lld\n",
            device, n, o.tpb, o.spl, o.dt_fs, o.time_ps, o.gamma_factor, o.seed, F / 1e3, r.v, canali(F), r.E,
            r.self_frac, r.ev_per_step, r.wall, r.rate, r.pops[0], r.pops[1], r.pops[2], r.overflow);
    fclose(f);
}
