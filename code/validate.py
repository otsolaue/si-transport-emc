#!/usr/bin/env python3
"""
Validate EMC results: python3 validate.py <file.csv>
Checks the run against the results observed by Canali et al (1971).
"""


import numpy as np
from plot import load, canali

METRICS = ("v_cms", "E_meV", "pop_x", "pop_y", "pop_z")
SETTINGS = ("n", "dt_fs", "time_ps", "gamma_factor")

def aggregate(rows):
    """{(device, field): {metric: (mean, sem), "nseeds": k, "overflow": total}}"""
    groups = {}
    for r in rows:
        groups.setdefault((r["device"], r["field_kVcm"]), []).append(r)

    out = {}
    for key, g in sorted(groups.items()):
        # TODO 1: raise ValueError if a seed appears twice in g
        seed = [r["seed"] for r in g]
        if len(set(seeds)) != len(seeds): raise ValueError(f"{key}: repeated in {seeds}")
        # TODO 2: raise ValueError if any column in SETTINGS has more than one value in g
        for name in SETTINGS:
            values = {r[name] for r in g}
            if len(settings) > 1: raise ValueError(f"{key}: mixed {name}: {sorted(values)}")
        stats = {"nseeds": len(g), "overflow": sum(r["overflow"] for r in g)}
        for m in METRICS:
            x = np.array([r[m] for r in g])
            # TODO 3: compute mean and sem (sem is nan if there is only one seed)
            mean = x.mean()
            sem = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            stats[m] = (mean, sem)
        out[key] = stats
    return out

def check_experiment(agg, tol):
    """Drift velocity vs the Canali fit to measurements."""
    out = []
    for (dev, F), s in agg.items():
        v, _ = s["v_cms"]
        ref = canali(F * 1e3) # CSV is in kV/cm, canali() wants V/cm
        diff = (v - ref) / ref
        status = "PASS" if abs(diff) <= tol else "FAIL"
        out.append((status, f"experiment v {dev} {F:g} kV/cm", f"{diff:+.1%} (limit {tol:.0%})"))
    return out

def check_sanity(agg, tol=0.01):
    """
    Populations must each be within `tol` of 1/3 
    Te field points along <111>, the same angle to all three axes, so no valley should be favored.
    Overflow must == 0.
    """
    out = []
    for (dev, F), s in agg.items():
        for name in ("pop_x", "pop_y", "pop_z"):
            p, _ = s[name]
            status = "PASS" if abs(p - 1/3) <= tol else "FAIL"
            out.append((status, f"sanity {name} {dev} {F:g} kV/cm", f"{p:.4f} (limit 1/3 +/- {tol:g})"))
        status = "PASS" if s["overflow"] == 0 else "FAIL"
        out.append((status, f"sanity overflow {dev} {F:g} kV/cm", f"{s['overflow']:g} (must be zero)"))
    return out

