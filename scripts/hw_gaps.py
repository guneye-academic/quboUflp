"""Optimality gaps of plain QAOA on H-R on the benchmark instances (Table 16 instances), per device and depth.

For every (platform, instance, p) of variant 'qaoa' this computes, from the raw counts:
  best gap  : best feasible (nonzero) sample above the optimum, in percent; for the simulation the best of 2,000 samples
              drawn from the exact output distribution of the same circuit (seed: crc32 of the circuit name, as for the
              tiny instances)
  mean gap  : expected cost of the feasible samples above the optimum, in percent; for the simulation the exact value
Runs are combined as in hardware_results.csv: counts of repeated runs are summed when that file reports them pooled
(pooled_runs > 1), otherwise the run with the fewest shots is used.

Run from the repository root:   python scripts/hw_gaps.py
Writes data/hardware/hardware_gaps.csv and the body of tab:hw-gaps (data/tables/tab-hw-gaps.tex), and prints the table.
"""
import glob, json, os, re, sys, zlib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "quantum"))
import hardware_runner as HR                                       # noqa: E402
from common import Instance, hubo_energy_table, load_hubo, restrict_hubo  # noqa: E402

HW = os.path.join(ROOT, "data", "hardware")
ORDER = ["cap101", "cap102", "gapB_n12_m12_k3_s1052", "gapB_n12_m12_k3_s1057", "gapC_n12_m12_k3_s1015",
         "gapC_n12_m12_k3_s1039", "gapB_n16_m16_k3_s1023", "gapB_n16_m16_k3_s1052"]
SIM_SHOTS = 2000


def runs_by_circuit():
    """(platform, circuit name) -> list of (run folder, counts dict, plan record)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(HW, "*", "counts_*.json"))):
        if f.endswith("_analysis.json"):
            continue
        folder = os.path.basename(os.path.dirname(f))
        if folder.startswith("dry") or folder.endswith("_smoke"):
            continue
        plan_path = os.path.join(os.path.dirname(f), "plan.json")
        if not os.path.exists(plan_path):
            continue
        plan = {m["circuit_name"]: m for m in json.load(open(plan_path))["circuits"]}
        data = json.load(open(f))
        for name, cnt in data.get("counts", {}).items():
            if name in plan and plan[name]["variant"] == "qaoa":
                out.setdefault((folder.split("_")[0], name), []).append((folder, cnt, plan[name]))
    return out


def main():
    res = pd.read_csv(os.path.join(HW, "hardware_results.csv"))
    runs = runs_by_circuit()
    cache, rows = {}, []
    for (plat, name), lst in sorted(runs.items()):
        inst_name, _, ptxt = name.split("|")
        if inst_name not in ORDER:
            continue
        p = int(ptxt[1:])
        r = res[(res.platform == plat) & (res.instance == inst_name) & (res.variant == "qaoa") & (res.p == p)]
        pooled = (not r.empty) and int(r.iloc[0].pooled_runs) > 1
        lst = sorted(lst, key=lambda t: sum(t[1].values()))
        use = lst if pooled else lst[:1]
        meta = use[0][2]
        if name not in cache:
            bundle = HR.resolve_bundle(meta["bundle"])
            inst = Instance(bundle); m = inst.m
            off, lz, mo = load_hubo(os.path.join(bundle, "hubo_sparsified.json"))
            if inst.active is not None:
                off, lz, mo = restrict_hubo(off, lz, mo, inst.active)
            energy = hubo_energy_table(m, off, lz, mo)
            cost = inst.cost_table(); ref, _ = inst.reference()
            ideal = HR.ideal_distribution(meta, m, energy)
            nz = np.ones(1 << m, bool); nz[0] = False
            cost = np.where(nz, cost, 0.0)                 # the all-closed string has no finite cost; it is excluded below
            w = ideal * nz
            sim_mean = float((w * cost).sum() / w.sum())
            draw = np.random.default_rng(zlib.crc32(name.encode())).multinomial(SIM_SHOTS, ideal / ideal.sum())
            seen = nz & (draw > 0)
            sim_best = float(cost[seen].min()) if seen.any() else np.nan
            cache[name] = (m, cost, ref, nz, sim_best, sim_mean)
        m, cost, ref, nz, sim_best, sim_mean = cache[name]
        hw = np.zeros(1 << m)
        for _, cnt, _ in use:
            for key, c in cnt.items():
                hw[int(key.replace(" ", ""), 2)] += c
        feas = hw * nz
        hw_mean = float((feas * cost).sum() / feas.sum()) if feas.sum() > 0 else np.nan
        hw_best = float(cost[nz & (hw > 0)].min()) if (nz & (hw > 0)).any() else np.nan
        gap = lambda c: np.nan if not np.isfinite(c) else max(0.0, 100.0 * (c / ref - 1.0))   # clip rounding noise (-0.0)
        rows.append({"platform": plat, "instance": inst_name, "p": p, "shots": int(hw.sum()), "runs": len(use),
                     "sim_best_gap": gap(sim_best), "hw_best_gap": gap(hw_best),
                     "sim_mean_gap": gap(sim_mean), "hw_mean_gap": gap(hw_mean)})
    R = pd.DataFrame(rows)
    path = os.path.join(HW, "hardware_gaps.csv")
    R.to_csv(path, index=False, float_format="%.6g")
    print("wrote", path)
    piv = []
    for inst in ORDER:
        for p in (1, 2):
            g = R[(R.instance == inst) & (R.p == p)].set_index("platform")
            if g.empty:
                continue
            sim = g.iloc[0]
            cell = lambda col, pl: f"{g.loc[pl, col]:.1f}" if pl in g.index and np.isfinite(g.loc[pl, col]) else "---"
            piv.append([inst, p, f"{sim.sim_best_gap:.1f}", cell("hw_best_gap", "ibm"), cell("hw_best_gap", "iqm"),
                        cell("hw_best_gap", "piastq"), f"{sim.sim_mean_gap:.1f}", cell("hw_mean_gap", "ibm"),
                        cell("hw_mean_gap", "iqm"), cell("hw_mean_gap", "piastq")])
    print(pd.DataFrame(piv, columns=["instance", "p", "best:sim", "best:ibm", "best:eqe", "best:pia",
                                     "mean:sim", "mean:ibm", "mean:eqe", "mean:pia"]).to_string(index=False))
    # the body of tab:hw-gaps: instance names without the seed, the name only on the first row of each instance
    lines, prev = [], None
    for row in piv:
        g = re.match(r"gap([ABC])_n\d+_m(\d+)_", row[0])
        name = f"gap-{g.group(1)}, $m{{=}}{g.group(2)}$" if g else row[0]
        lines.append(" & ".join([name if row[0] != prev else "", str(row[1]), *row[2:]]) + r"\\")
        prev = row[0]
    os.makedirs(os.path.join(ROOT, "data", "tables"), exist_ok=True)
    tex = os.path.join(ROOT, "data", "tables", "tab-hw-gaps.tex")
    open(tex, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", tex)


if __name__ == "__main__":
    main()
