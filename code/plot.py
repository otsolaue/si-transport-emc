#!/usr/bin/env python3
"""
Plot si-transport-emc results from the CSV files written by `emc --csv FILE`.

    python3 plot.py                      # reads curve.csv, scaling_n.csv, fusion.csv, tpb.csv if present
    python3 plot.py --dir results/ --out figs/

Figures (PNG, 200 dpi, report-ready):
    velocity_field.png   drift velocity vs field, GPU + CPU vs the measured (Canali) curve, with % difference
    mean_energy.png      mean electron energy vs field
    scaling_n.png        GPU throughput vs number of electrons
    fusion.png           GPU throughput vs sampling steps per kernel launch
    tpb.png              GPU throughput vs threads per block
Needs: numpy, matplotlib. On Roihu: `module load python-data` (or copy the CSVs to your laptop).
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"     # GPU, CPU, reference
GRID = "#e1e0d9"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#2c2c2a", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def canali(F_vcm, T=300.0):
    vm, Ec, b = 1.53e9 * T**-0.87, 1.01 * T**1.55, 2.57e-2 * T**0.66
    return (vm / Ec) * F_vcm / (1 + (F_vcm / Ec) ** b) ** (1 / b)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "device":
                r[k] = float(v)
    return rows


def col(rows, key, device=None):
    return np.array([r[key] for r in rows if device is None or r["device"] == device])


def velocity_field(rows, out):
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(6, 5.2), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
    F = np.logspace(np.log10(0.3), np.log10(150), 300)
    ax.plot(F, canali(F * 1e3), color=GRAY, label="Measured (Canali et al. 1975 fit)")
    # CPU as open squares underneath, GPU as filled circles on top: both stay visible where they agree
    styles = (("cpu", ORANGE, "s", "CPU reference", dict(ms=9, mfc="none", mew=1.5)),
              ("gpu", BLUE, "o", "GPU", dict(ms=5.5, mec="white", mew=1)))
    for dev, c, m, lab, kw in styles:
        x = col(rows, "field_kVcm", dev)
        if not len(x):
            continue
        n = int(col(rows, "n", dev)[0])
        v, ref = col(rows, "v_cms", dev), col(rows, "ref_cms", dev)
        o = np.argsort(x)
        ax.plot(x[o], v[o], m, color=c, label=f"{lab} ({n:,} electrons)", **kw)
        axd.plot(x[o], 100 * (v[o] - ref[o]) / ref[o], m + "-", color=c, lw=1.2, **kw)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel("Drift velocity (cm/s)")
    ax.set_title("Electron drift velocity in Si, 300 K, F ∥ ⟨111⟩", loc="left", fontsize=11)
    ax.legend(loc="lower right")
    axd.axhline(0, color=GRAY, lw=1)
    axd.axhspan(-10, 10, color=GRID, alpha=0.5, lw=0)
    axd.set_ylabel("Diff. (%)")
    axd.set_xlabel("Electric field (kV/cm)")
    axd.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    fig.savefig(out); plt.close(fig)


def mean_energy(rows, out):
    from matplotlib.ticker import ScalarFormatter
    fig, ax = plt.subplots(figsize=(6, 3.6))
    styles = (("cpu", ORANGE, "s", "CPU reference", dict(ms=9, mfc="none", mew=1.5)),
              ("gpu", BLUE, "o", "GPU", dict(ms=5.5, mec="white", mew=1)))
    for dev, c, m, lab, kw in styles:
        x = col(rows, "field_kVcm", dev)
        if not len(x):
            continue
        o = np.argsort(x)
        ax.plot(x[o], col(rows, "E_meV", dev)[o], m + "-", color=c, lw=1.2, label=lab, **kw)
    ax.axhline(40.0, color=GRAY, lw=1, ls="--")
    ax.text(30, 36, "thermal equilibrium, 40 meV", color="#52514e", fontsize=9, ha="center", va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(30, None)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([30, 50, 100, 200, 400])
    ax.set_xlabel("Electric field (kV/cm)"); ax.set_ylabel("Mean electron energy (meV)")
    ax.set_title("Electron heating", loc="left", fontsize=11)
    ax.legend(loc="upper left")
    fig.savefig(out); plt.close(fig)


def throughput(rows, xkey, xlabel, title, out, logx=True, note=None):
    rows = [r for r in rows if r["device"] == "gpu"]
    if not rows:
        return False
    x, y = col(rows, xkey), col(rows, "esteps_per_s") / 1e9
    o = np.argsort(x)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(x[o], y[o], "o-", color=BLUE, ms=7, mec="white", mew=1.5, zorder=3)
    for xi, yi in zip(x[o], y[o]):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#52514e")
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(0, y.max() * 1.2)
    ax.set_xlabel(xlabel); ax.set_ylabel("Electron-steps per second (×10⁹)")
    ax.set_title(title, loc="left", fontsize=11)
    if note:
        ax.axvline(note[0], color=GRAY, lw=1, ls="--")
        ax.text(note[0] * 1.1, y.max() * 0.08, note[1], color="#52514e", fontsize=9)
    fig.savefig(out); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="where the CSV files are")
    ap.add_argument("--out", default=".", help="where to write the PNGs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = lambda name: os.path.join(a.dir, name)
    q = lambda name: os.path.join(a.out, name)
    made = []

    curve = load(p("curve.csv"))
    if curve:
        velocity_field(curve, q("velocity_field.png")); made.append("velocity_field.png")
        mean_energy(curve, q("mean_energy.png")); made.append("mean_energy.png")
    if throughput(load(p("scaling_n.csv")), "n", "Electrons (= GPU threads)",
                  "GPU throughput vs ensemble size", q("scaling_n.png"),
                  note=(132 * 2048, "GPU full: 132 SMs × 2048 threads")):
        made.append("scaling_n.png")
    if throughput(load(p("fusion.csv")), "spl", "Sampling steps per kernel launch",
                  "Kernel fusion (100,000 electrons)", q("fusion.png")):
        made.append("fusion.png")
    if throughput(load(p("tpb.csv")), "tpb", "Threads per block",
                  "Block size (1,000,000 electrons)", q("tpb.png")):
        made.append("tpb.png")
    print("wrote:", ", ".join(made) if made else "nothing (no CSV files found)")


if __name__ == "__main__":
    main()
