# Project plan

**Agreed division: Ismo = optimisation, Otso = physics.**

Deliverables (Moodle):
1. The link to this GitHub repository.
2. A 10-minute video presentation, with cameras on and both names on the slides.

## Starting point: v0 (commit 13b7d00, run `results/emc_3746545.out`)

| What v0 already does | What that means for the plan |
|---|---|
| One thread per electron; state as **separate arrays** (`x, y, z, tau, ax`), i.e. already SoA | WP2 measures an AoS variant *against* v0 rather than converting to SoA |
| Rate table `cum` (2001 energies × 13 mechanisms, **double, 208 KB**) in global memory, read via `__restrict__` | Too big for constant memory (64 KB). In float (104 KB) it fits in shared memory (up to 227 KB per block on GH200) |
| **Constant Γ** self-scattering; self-scattering fraction **0.87–0.98** | About 90% of scattering events do nothing, so energy-dependent rate ceilings are likely the biggest single gain |
| Block reduction: shared-memory tree over NSUM = 7 doubles, then one `atomicAdd` per block | 1024 threads/block **fails** (`invalid argument`, main.cu:47): 7 × 1024 × 8 B = 57 KB exceeds the 48 KB default for dynamic shared memory. 512 is already slower. A warp-shuffle reduction fixes both |
| Everything in double, including `curand_uniform_double`, `log`, `sin` and `cos` | WP5 float vs double |
| `spl` steps per launch; a `cudaMemcpy` of the sums after every launch | Kernel fusion is already measured (`fusion.csv`) |
| Philox, one subsequence per electron | Reproducible. Keep the state with the electron when sorting |
| CPU reference: **1 core**, Canali (1975) fit, prints the diff | No OpenMP baseline yet; validation is a printout, not a check |
| Throughput **≈ 1.08 × 10¹⁰** e-steps/s at 1 kV/cm, falling to 8.2 × 10⁹ at 100 kV/cm; ~420× one Grace core | The v0 numbers to beat |
| Drift velocity vs Canali: −5% to **+10%** (worst at 20–30 kV/cm) | Right at the proposal's 10% tolerance. Otso should look at this first |
| One GPU only; no energy histogram; first 2 ps discarded, so no transients | WP6, WP4 histograms and WP7 are new code |

## Work division

### Ismo: optimisation
| WP | Task |
|---|---|
| WP2 | **Memory:** AoS variant vs v0's SoA. Rate table in shared memory (float) or in texture or read-only cache, vs global |
| WP3 | **Wasted work and divergence:** energy-dependent rate ceilings (piecewise Γ) to cut the 87–98% self-scattering. Sorting or binning electrons by valley and energy |
| WP4 | **Reductions and histograms:** warp-shuffle and block reduction instead of the shared-memory tree (fixes the 1024-threads failure); shared-memory privatised energy histogram (needed for Otso's WP7) |
| WP5 | **Float vs double: speed** (Otso measures the accuracy side) |
| WP6 | **Multi-GPU:** split the ensemble across 4 GH200s (one process or MPI rank per GPU, sums combined on the host); strong and weak scaling |
| WP8 | *Stretch:* wavefront design (separate kernels for flight, mechanism selection and final state, connected by queues) |
| — | Nsight Compute and Systems profiles; the optimisation results table; the waterfall figure |

### Otso: physics
| WP | Task |
|---|---|
| WP1 | **Validation harness:** turn the Canali comparison into an automatic pass/fail check over several seeds with error bars; add Jacoboni & Reggiani (1983) MC data, including mean energy. Investigate the +9–10% at 20–30 kV/cm |
| CPU | **OpenMP baseline** on 72 Grace cores, using the same `physics.h` (v0 has only 1 core) |
| WP5 | **Float vs double: accuracy:** how much the velocity, energy and tail change |
| WP7 | **Physics results:** transient velocity overshoot after a field step (needs a mode that records from t = 0); steady-state energy distribution and high-energy tail (uses Ismo's histogram) |
| — | Physics review of Ismo's changes, e.g. whether the rate ceilings are still correct; `docs/emc_physics_explained.md` (referenced in `physics.h` but missing) |

### Together
- WP0: agree the benchmark configuration and the git workflow (below), done this week.
- WP9: README, figures, slides, the 10-minute video.

## How the two tracks connect
- **Otso → Ismo:** the validation check should be ready by the end of week 2. Every optimisation PR must pass it.
- **Ismo → Otso:** the energy histogram (WP4) is needed for the tail in WP7, and multi-GPU (WP6) for the largest ensembles.
- **Shared code:** `physics.h` is owned by Otso and `kernel.cu` and `main.cu` by Ismo. Changes to the other person's file go through a PR they review.

## Timeline

| Week | Ismo | Otso | Milestone |
|---|---|---|---|
| 1 | Benchmark config, Nsight profile of v0, warp-shuffle reduction | Validation harness design, look into the 20–30 kV/cm deviation | v0 baseline numbers frozen |
| 2 | Rate table in shared/texture memory, AoS comparison | Validation harness + J&R data; start OpenMP | **Harness ready** |
| 3 | Rate ceilings; float vs double speed | OpenMP baseline; float vs double accuracy | |
| 4 | Sorting/binning by valley and energy; energy histogram | Transient mode (field step), overshoot runs | |
| 5 | Multi-GPU and scaling; wavefront if time allows | Energy distribution and tail with large ensembles | **Feature freeze** |
| 6 | Optimisation figures, own part of the video | Physics figures, own part of the video | **Submission** |

## Measurement method
- **Metric:** electron time steps per second (`e-steps/s`, already printed by v0).
- **Benchmark configuration** (to confirm): `--n 1000000` and `--n 16000000`, fields 1, 10 and 100 kV/cm, `--tpb 256 --spl 10`, default 5 ps / dt 5 fs, `--cpu 0`, seed 1.
- **Each optimisation measured separately:** both added on top of the previous version and removed one at a time from the final version.
- **Results:** CSV rows via `--csv`, kept in `results/` with the commit hash and job id.
- **Random numbers:** keep Philox per electron and move the state with the electron when sorting, so runs stay reproducible.
- **Averages** accumulated in double precision, even when the kernel runs in float.

## Git workflow
- `master` always builds and passes validation.
- One branch per work package (`wp4-shuffle`, `wp3-ceilings`, …), merged through a pull request reviewed by the other person.
- The repository is **public**: commit no credentials, `.env`, or personal data.

## Video (10 min)
1. **Otso, ~4 min:** the problem and EMC, validation against measurements, overshoot and the energy tail.
2. **Ismo, ~5 min:** the optimisations step by step (waterfall chart), CPU (1 core and 72 cores) vs GPU, 1–4 GPU scaling.
3. **Together, ~1 min:** conclusions.

## Open
- [ ] Final deadline and the proposal's go/no-go
- [ ] Benchmark configuration confirmed
- [ ] Roihu GPU-hour budget for the scaling runs (`project_2021566`)
- [ ] Weekly check-in time
