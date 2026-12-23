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

