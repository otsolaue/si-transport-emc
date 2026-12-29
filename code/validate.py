#!/usr/bin/env python3
"""
Validate EMC results: python3 validate.py <file.csv>
Checks the run against the results observed by Canali et al (1971).
"""

import numpy as np
from plot import load, canali
import argparse
import os
import sys

METRICS = ("v_cms", "E_meV", "pop_x", "pop_y", "pop_z")
SETTINGS = ("n", "dt_fs", "time_ps", "gamma_factor")

def aggregate(rows):
    """{(device, field): {metric: (mean, sem), "nseeds": k, "overflow": total}}"""
    groups = {}
    for r in rows:
        groups.setdefault((r["device"], r["field_kVcm"]), []).append(r)

    out = {}
    for key, g in sorted(groups.items()):
        # raise ValueError if a seed appears twice in g
        seeds = [r["seed"] for r in g]
        if len(set(seeds)) != len(seeds): raise ValueError(f"{key}: repeated in {seeds}")
        # raise ValueError if any column in SETTINGS has more than one value in g
        for name in SETTINGS:
            values = {r[name] for r in g}
            if len(values) > 1: raise ValueError(f"{key}: mixed {name}: {sorted(values)}")
        events = sum(r["n"] * r["time_ps"] * 1e3 / r["dt_fs"] * r["ev_per_step"] for r in g)
        stats = {"nseeds": len(g), "overflow": sum(r["overflow"] for r in g) / events} # fraction of events
        for m in METRICS:
            x = np.array([r[m] for r in g])
            # compute mean and sem (sem is nan if there is only one seed)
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
        out.append((
            status,
            f"experiment v {dev} {F:g} kV/cm",
            f"{diff:+.1%} (limit {tol:.0%})"
        ))
    return out

def check_sanity(agg, tol=0.01, overflow_lim=1e-6):
    """
    Populations must each be within `tol` of 1/3 
    Te field points along <111>, the same angle to all three axes, so no valley should be favored.
    Overflow must not exceed an overflow limit.
    """
    out = []
    for (dev, F), s in agg.items():
        for name in ("pop_x", "pop_y", "pop_z"):
            p, _ = s[name]
            status = "PASS" if abs(p - 1/3) <= tol else "FAIL"
            out.append((status, f"sanity {name} {dev} {F:g} kV/cm", f"{p:.4f} (limit 1/3 +/- {tol:g})"))
        status = "PASS" if s["overflow"] <= overflow_lim else "FAIL"
        out.append((
            status, 
            f"sanity overflow {dev} {F:g} kV/cm", 
            f"{s['overflow']:.1e} of events (limit at {overflow_lim})"
        ))
    return out

def check_consistency(agg, nsigma=4):
    """GPU and CPU reference must agree within their combined error bars."""
    fields = sorted(F for (dev, F) in agg if dev == "gpu" and ("cpu", F) in agg)
    if not fields:
        return [("SKIP", "consistency", "needs both gpu and cpu rows")]
    out = []
    for F in fields:
        g, c = agg[("gpu", F)], agg[("cpu", F)]
        for m in ("v_cms", "E_meV"):
            g_mean, g_sem = g[m]
            c_mean, c_sem = c[m]
            combined_error = np.sqrt(g_sem**2 + c_sem**2)
            if np.isnan(combined_error):
                out.append(("SKIP", f"consistency {m} {F:g} kV/cm", "needs at least 2 seeds per device"))
                continue
            z = ( g_mean - c_mean ) / combined_error # positive when g_mean higher than c_mean
            status = "PASS" if abs(z) <= nsigma else "FAIL"
            diff = (g_mean - c_mean) / c_mean # relative difference of g_mean to c_mean is positive when g is higher
            out.append((
                status,
                f"consistency {m} {F:g} kV/cm",
                f"{diff:+.2%}, z= {z:+.1f} (limit {nsigma:g})"
            ))
    return out

def check_regression(agg, base, nsigma=4, floor=0.005):
    """Results must match the stored baseline within noise or within 0.5%, whichever is larger."""
    out = []
    for dev, F in sorted(base):
        if (dev, F) not in agg:
            out.append(("SKIP", f"regression {dev} {F:g} kV/cm", "in baseline but not in this run"))
            continue
        new, old = agg[(dev, F)], base[(dev, F)]
        for m in METRICS:
            name = f"regression {m} {dev} {F:g} kV/cm"
            n_mean, n_sem = new[m]
            b_mean, b_sem = old[m]
            combined_error = np.sqrt(n_sem**2 + b_sem**2)
            if np.isnan(combined_error):
                out.append(("SKIP", name, "needs at least 2 seeds in both run and baseline"))
                continue
            limit = max(nsigma*combined_error, floor*abs(b_mean))
            status = "PASS" if abs(n_mean - b_mean) <= limit else "FAIL"
            diff = (n_mean - b_mean) / b_mean
            out.append((status, name, f"{diff:+.2%} (limit {limit / abs(b_mean):.2%})"))
    return out

def write_baseline(src, dst):
    """Copy the raw gpu rows of src to dst (all rows if there are no gpu rows)."""
    with open(src) as f:
        header, *lines = f.readlines()
    gpu = [line for line in lines if line.startswith("gpu,")]
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w") as f:
        f.writelines([header] + (gpu or lines))
    return 

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Validate EMC results. Exit code 0 only if no check fails.")
    ap.add_argument("csv", help="results from ./emc --csv, several seeds")
    ap.add_argument("--tol", type=float, default=0.10, help="allowed deviation from experiment (default 0.10)")
    ap.add_argument("--baseline", default=os.path.join(here, "ref", "baseline_v0.csv"))
    ap.add_argument("--write-baseline", metavar="FILE", help="save this run as the new baseline if checks pass")
    a = ap.parse_args()

    rows = load(a.csv)
    if not rows:
        sys.exit(f"ERROR: no rows in {a.csv}")
    try:
        agg = aggregate(rows)
        base = aggregate(load(a.baseline))
    except ValueError as e:
        sys.exit(f"ERROR: {e}")

    results = check_experiment(agg, a.tol) + check_sanity(agg) + check_consistency(agg)
    if a.write_baseline:
        pass # dont judge a new baseline against the old one
    elif base:
        results += check_regression(agg, base)
    else:
        results.append(("SKIP", "regression", f"no baseline at {a.baseline}"))

    for status, name, detail in results:
        print(f"{status}  {name:<36} {detail}")
    count = {s: sum(r[0] == s for r in results) for s in ("PASS", "FAIL", "SKIP")}
    print(f"\n{count['PASS']} passed, {count['FAIL']} failed, {count['SKIP']} skipped")
    if count["FAIL"]:
        print("FAILED:", ", ".join(name for status, name, _ in results if status == "FAIL"))
        sys.exit(1)

    if a.write_baseline:
        write_baseline(a.csv, a.write_baseline)
        print(f"baseline written to {a.write_baseline}")

if __name__ == "__main__":
    main()
