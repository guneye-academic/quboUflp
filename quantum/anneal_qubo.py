"""D-Wave simulated annealing (dwave-samplers SimulatedAnnealingSampler) on the exported QUBO models of an instance.

Every .qubo model of the bundle is sampled; samples are decoded by their facility bits (assignment model: full
feasibility check of the x variables). Reported per model: feasible/nonzero rate, P(opt) per read, mean and best gap
of the decoded feasible samples, and time. With --warm every read starts from the exported warm start
(y_ub with its true auxiliaries), the annealing counterpart of reverse annealing; the same script runs on the QPU
by replacing the sampler (see --sampler).

Usage (from the repository root, D-Wave environment active):
    python quantum/anneal_qubo.py data/export/cap71 [...] [--models assignment_exact chain_full chain_sparsified]
        [--reads 500] [--sweeps 1000] [--seed 1] [--warm] [--sampler sa|qpu]
Writes data/anneal_runs.csv (appends one row per model/variant).
"""
import argparse
import csv
import json
import os
import sys
import time

import dimod
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Instance, decode_assignment, decode_facilities, load_qubo  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def to_bqm(names, linear, quad, offset):
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for i in names:
        bqm.add_variable(i, 0.0)
    for i, v in linear.items():
        bqm.add_linear(i, v)
    for (i, j), v in quad.items():
        bqm.add_quadratic(i, j, v)
    bqm.offset = offset
    return bqm


def make_sampler(kind):
    if kind == "sa":
        from dwave.samplers import SimulatedAnnealingSampler
        return SimulatedAnnealingSampler()
    from dwave.system import DWaveSampler, EmbeddingComposite      # requires a Leap token in the environment
    return EmbeddingComposite(DWaveSampler())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--models", nargs="+", default=["assignment_exact", "chain_full", "chain_sparsified"])
    ap.add_argument("--reads", type=int, default=500)
    ap.add_argument("--sweeps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--warm", action="store_true", help="start every read from the exported warm start (y_ub, w*(y_ub))")
    ap.add_argument("--sampler", choices=["sa", "qpu"], default="sa")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "anneal_runs.csv"))
    a = ap.parse_args()
    sampler = make_sampler(a.sampler)
    new = not os.path.exists(a.out)
    out = open(a.out, "a", newline="")
    w = csv.writer(out)
    if new:
        w.writerow(["instance", "model", "sampler", "warm", "vars", "couplings", "reference", "reference_kind", "reads", "sweeps",
                    "feasible_rate", "p_opt", "p_within_1pct", "mean_gap", "best_cost", "best_gap", "seconds"])
    for b in a.bundles:
        inst = Instance(b)
        ref, ref_kind = inst.reference()
        warm = json.load(open(os.path.join(b, "warm_start.json"))) if a.warm else {}
        for model in a.models:
            path = os.path.join(b, model + ".qubo")
            if not os.path.exists(path):
                print(f"{inst.name}: {model} not exported, skipped")
                continue
            names, linear, quad, offset = load_qubo(path)
            bqm = to_bqm(names, linear, quad, offset)
            kw = {}
            if a.sampler == "sa":
                kw = dict(num_reads=a.reads, num_sweeps=a.sweeps, seed=a.seed, randomize_order=True)
                if a.warm and model in warm:
                    init = dimod.SampleSet.from_samples([dict(enumerate(warm[model]))] * a.reads, dimod.BINARY, 0)
                    kw["initial_states"] = init
            else:
                kw = dict(num_reads=a.reads)
            t0 = time.perf_counter()
            ss = sampler.sample(bqm, **kw)
            secs = time.perf_counter() - t0
            feas = hit = near = total = 0
            gaps, best = [], float("inf")
            for rec in ss.data(fields=["sample", "num_occurrences"]):
                occ = int(rec.num_occurrences)
                total += occ
                if model.startswith("assignment"):
                    ok, y, cost = decode_assignment(names, rec.sample, inst)
                else:
                    # QUBO variables are named by original facility index: decode and evaluate in the original space
                    y = decode_facilities(names, rec.sample, inst.m_original)
                    ok = y.any()
                    cost = inst.cost_full(y) if ok else float("nan")
                if not ok:
                    continue
                feas += occ
                gaps += [(cost - ref) / ref] * occ
                best = min(best, cost)
                if abs(cost - ref) <= 1e-6 * (1 + abs(ref)):
                    hit += occ
                if cost <= ref * 1.01 + 1e-6 * (1 + abs(ref)):
                    near += occ
            mean_gap = float(np.mean(gaps)) if gaps else float("nan")
            w.writerow([inst.name, model, a.sampler, a.warm, len(bqm.variables), len(bqm.quadratic), ref, ref_kind, a.reads, a.sweeps,
                        feas / total, hit / total, near / total, mean_gap, best, (best - ref) / ref, secs])
            out.flush()
            print(f"  {inst.name} {model:<18} warm={a.warm}: {len(bqm.variables)} vars, feasible {feas / total:.3f}, "
                  f"P(opt) {hit / total:.3f}, P(<=1%) {near / total:.3f}, mean gap {mean_gap:+.4%}, best gap {(best - ref) / ref:+.4%} ({secs:.1f}s)")
    out.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
