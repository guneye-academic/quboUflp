"""Consolidated hardware results: one row per (platform, instance, variant, p).

Three success probabilities are kept apart (P(within 1% of the optimum)):
  reweighted : (1/r) sum_k p_k over the r admissible classes; the Dicke-C-equivalent distribution. Its standard error
               is the stratified one, sqrt(sum_k p_k (1 - p_k) / N_k) / r, with N_k the shots observed in class k.
  accepted   : near-optimal shots inside the admissible classes / all shots; what one execution of the filtered
               procedure yields. It cannot exceed the kept fraction. Wilson 95% interval.
  unfiltered : near-optimal shots in all classes / all shots; the product-state circuit without the filter.
For plain QAOA the three coincide. Baselines: uniform sampling over the register, and the variant's own start (for
Dicke-C equal class weights and uniform inside each admissible class).

Repeated runs of one circuit are pooled from their per-class shot counts when they agree (|z| < 2 on the reweighted
estimate); the run with the most shots is also reported alone ("confirm" columns), as the confirmatory test that does
not depend on the decision to repeat. Tests against plain QAOA at the same depth: z_vs_plain (reweighted) and
z_accepted_vs_plain (per raw shot), both with unpooled variances.

Run from the repository root:   python scripts/hardware_results.py     (or the C# profile "HW results")
Needs analyses made by the current hardware_runner.py: run "HW refresh" first if columns are reported missing.
Reads data/hardware/<platform>_*/counts_*_analysis.json (platforms ibm, iqm, piastq; dry runs and piastq_smoke skipped);
writes data/hardware/hardware_results.csv.
"""
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HW = os.path.join(ROOT, "data", "hardware")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(HW, "*", "counts_*_analysis.json"))):
        folder = os.path.basename(os.path.dirname(f))
        if folder.startswith("dry") or folder.endswith("_smoke"):        # dry runs and the PIAST-Q smoke test (a test of the
            continue                                                  # pipeline, run without the calibrated layout)
        counts = json.load(open(f.replace("_analysis.json", ".json")))
        for r in json.load(open(f)):
            if "hw_p_near_accepted" not in r:
                raise SystemExit(f"{f} was made by an older analysis; run the 'refresh' step (HW refresh) first")
            inst, var, p = r["circuit"].split("|")
            rows.append({**r, "platform": folder.split("_")[0], "run": folder, "job_id": counts.get("job_id"),
                         "instance": inst, "variant": var, "p": int(p[1:])})
    return rows


def estimate(runs):
    """Estimates from one run or from several runs pooled by their shot counts."""
    shots = sum(r["shots"] for r in runs)
    dicke = bool(runs[0]["classes"])
    if dicke:
        ks = [c["k"] for c in runs[0]["classes"]]
        N = {k: sum(c["shots"] for r in runs for c in r["classes"] if c["k"] == k) for k in ks}
        S = {k: sum(c["near_shots"] for r in runs for c in r["classes"] if c["k"] == k) for k in ks}
        pk = [S[k] / N[k] if N[k] else np.nan for k in ks]
        rew = float(np.mean(pk))
        se = float(np.sqrt(sum(p * (1 - p) / N[k] for p, k in zip(pk, ks) if N[k])) / len(ks)) if all(N.values()) else np.nan
        kept = sum(N.values()) / shots
    else:
        rew = sum(r["near_shots_unfiltered"] for r in runs) / shots
        se = float(np.sqrt(rew * (1 - rew) / shots)); kept = 1.0
    acc = sum(r["near_shots_accepted"] for r in runs) / shots
    unf = sum(r["near_shots_unfiltered"] for r in runs) / shots
    return dict(shots=shots, rew=rew, se=se, acc=acc, unf=unf, kept=kept)


def wilson(p, n, z=1.96):
    if not n:
        return np.nan, np.nan
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ztest(a, sa, b, sb):
    den = np.sqrt(sa * sa + sb * sb)
    return float((a - b) / den) if den > 0 and np.isfinite(den) else np.nan


def binom_se(p, n):
    return float(np.sqrt(p * (1 - p) / n)) if n else np.nan


def main():
    rows = load()
    if not rows:
        raise SystemExit("no analysis files under data/hardware")
    groups = {}
    for r in rows:
        groups.setdefault((r["platform"], r["instance"], r["variant"], r["p"]), []).append(r)
    recs = {}
    for key, runs in groups.items():
        runs = sorted(runs, key=lambda r: r["shots"])
        base, big = runs[0], runs[-1]                 # fewest shots (fidelities), most shots (confirmatory run)
        e_each = [estimate([r]) for r in runs]
        cons = ztest(e_each[0]["rew"], e_each[0]["se"], e_each[-1]["rew"], e_each[-1]["se"]) if len(runs) > 1 else np.nan
        pooled = len(runs) > 1 and (not np.isfinite(cons) or abs(cons) < 2)
        e = estimate(runs) if pooled else e_each[0]
        conf = estimate([big]) if len(runs) > 1 else None
        recs[key] = dict(runs=runs, base=base, e=e, conf=conf, cons=cons, pooled_runs=len(runs) if pooled else 1)
    out = []
    for (plat, inst, var, p), g in recs.items():
        b, e = g["base"], g["e"]
        lo, hi = wilson(e["acc"], e["shots"])
        row = {"platform": plat, "instance": inst, "variant": var, "p": p, "shots": e["shots"],
               "pooled_runs": g["pooled_runs"], "consistency_z": g["cons"], "two_qubit_gates": b["two_qubit_gates"],
               "logical_qubits": b.get("logical_qubits"), "physical_qubits": b.get("physical_qubits"),
               "admissible_classes": " ".join(str(k) for k in b["admissible_classes"]),
               "class_sizes": " ".join(str(c["size"]) for c in b["classes"]),
               "near_in_classes": " ".join(str(c["near_in_class"]) for c in b["classes"]),
               "kept_fraction_hw": e["kept"], "kept_fraction_ideal": b["kept_fraction_ideal"],
               "ideal_p_near": b["ideal_p_near"], "hw_p_near": e["rew"], "hw_p_near_se": e["se"],
               "retained": e["rew"] / b["ideal_p_near"] if b["ideal_p_near"] > 0 else np.nan,
               "ideal_p_near_accepted": b["ideal_p_near_accepted"], "hw_p_near_accepted": e["acc"],
               "accepted_ci_lo": lo, "accepted_ci_hi": hi,
               "ideal_p_near_unfiltered": b["ideal_p_near_unfiltered"], "hw_p_near_unfiltered": e["unf"],
               "start_p_near": b["start_p_near"], "uniform_p_near": b["uniform_p_near"],
               "z_vs_plain": np.nan, "z_accepted_vs_plain": np.nan,
               "confirm_shots": g["conf"]["shots"] if g["conf"] else np.nan,
               "confirm_hw_p_near": g["conf"]["rew"] if g["conf"] else np.nan,
               "confirm_hw_p_near_accepted": g["conf"]["acc"] if g["conf"] else np.nan,
               "z_vs_plain_confirm": np.nan, "z_accepted_vs_plain_confirm": np.nan,
               "hellinger_fidelity": b.get("hellinger_fidelity_raw"),
               "hellinger_fidelity_ceiling": b.get("hellinger_fidelity_shot_noise"),
               "fidelity_ratio": (b["hellinger_fidelity_raw"] / b["hellinger_fidelity_shot_noise"]
                                  if b.get("hellinger_fidelity_shot_noise") else np.nan),
               "fidelity_shots": b["shots"], "tvd_raw": b["tvd_raw"], "tvd_shot_noise": b["tvd_shot_noise"],
               "run": "+".join(r["run"] for r in g["runs"]), "job_id": "+".join(str(r["job_id"]) for r in g["runs"])}
        q = recs.get((plat, inst, "qaoa", p))
        if var != "qaoa" and var != "uniform" and q:
            qe = q["e"]
            row["z_vs_plain"] = ztest(e["rew"], e["se"], qe["rew"], qe["se"])
            row["z_accepted_vs_plain"] = ztest(e["acc"], binom_se(e["acc"], e["shots"]), qe["acc"], binom_se(qe["acc"], qe["shots"]))
            if g["conf"] and q["conf"]:
                c, qc = g["conf"], q["conf"]
                row["z_vs_plain_confirm"] = ztest(c["rew"], c["se"], qc["rew"], qc["se"])
                row["z_accepted_vs_plain_confirm"] = ztest(c["acc"], binom_se(c["acc"], c["shots"]), qc["acc"], binom_se(qc["acc"], qc["shots"]))
        out.append(row)
    R = pd.DataFrame(out).sort_values(["platform", "p", "instance", "variant"])
    path = os.path.join(HW, "hardware_results.csv")
    R.to_csv(path, index=False, float_format="%.6g")
    print(f"wrote {path}: {len(R)} rows")
    D = R[~R.variant.isin(["qaoa", "uniform"])]
    for (plat, p), g in D.groupby(["platform", "p"]):
        n = len(g)
        print(f"  {plat} p={p}: Dicke-C vs plain QAOA on {n} instances (|z| >= 3):  "
              f"reweighted above {(g.z_vs_plain >= 3).sum()}, below {(g.z_vs_plain <= -3).sum()};  "
              f"accepted per shot above {(g.z_accepted_vs_plain >= 3).sum()}, below {(g.z_accepted_vs_plain <= -3).sum()}")
    c = D[D.confirm_shots.notna()]
    if len(c):
        print("  repeated circuits, larger run alone (confirmatory):")
        for _, r in c.iterrows():
            print(f"    {r.instance} p={r.p}: reweighted z {r.z_vs_plain_confirm:.1f}, accepted per shot z {r.z_accepted_vs_plain_confirm:.1f} "
                  f"({int(r.confirm_shots)} shots)")


if __name__ == "__main__":
    main()
