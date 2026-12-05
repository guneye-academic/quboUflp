"""Hardware runs of the tiny-instance comparison (quantum/tiny_compare.py): the assignment QUBO and the assignment-free
models under the same QAOA, with the angles optimized in exact simulation (data/tiny/tiny_angles.jsonl).

Circuits are built from each model's diagonal itself: the normalized energy table is expanded exactly in Pauli-Z
strings (fast Walsh-Hadamard transform), and every term becomes a parity-ladder Z rotation, so the phase separator is
exact for quadratic (assignment, quadratized) and higher-order (HUBO) models alike. Mixers: RX for plain QAOA;
XX+YY rotations on rings for the one-hot assignment variant and for Dicke-C. Starts: |+>; W states per customer plus
|+> on the facilities (one-hot); for Dicke-C the product state with q = mean(K)/N and class-wise reweighting, exactly
as in the main hardware runs (identical to ideal Dicke-C at every set of angles). Degenerate Dicke-C records (a single
admissible class whose configurations are all optimal) are skipped.

Commands (run from the repository root; IBM runs reuse quantum/hardware_runner.py: credentials, dynamical decoupling,
job log, calibration snapshot):
  validate                          every circuit's ideal output vs the exact simulation of tiny_compare
  plan    --backend B --tag T       transpile (best of 8 layouts) -> data/tiny/<T>/plan.json + circuits.qpy
  run     --tag T [--confirm]       submit as one job (real hardware needs --confirm); counts -> data/tiny/<T>/
  analyze --tag T                   metrics vs ideal -> data/tiny/<T>/analysis.csv
"""
import argparse, glob, json, os, sys, time
from math import asin, comb, sqrt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "quantum"))
import tiny_compare as T                                      # noqa: E402
import hardware_runner as H                                   # noqa: E402
from qiskit import QuantumCircuit, transpile, qpy            # noqa: E402
from qiskit.circuit.library import XXPlusYYGate, StatePreparation  # noqa: E402

TINY = os.path.join(ROOT, "data", "tiny")
ANGLES = os.path.join(TINY, "tiny_angles.jsonl")
SIM_SHOTS = 2000            # finite-shot sample of the ideal distribution, for a best gap comparable to the hardware runs


# ------------------------------------------------------------------------------------------------ models
def build_models(name):
    """The configurations of tiny_compare.run for one instance, keyed by (model, variant)."""
    inst = T.Inst(os.path.join(TINY, f"{name}.json"))
    n, m = inst.n, inst.m; nm = n * m
    lists, _ = T.reduce_lists(inst, inst.opt)
    out = {}
    for kind in ("generic", "exact"):
        mdl = T.model_assignment(inst, kind)
        out[("assign_" + kind, "qaoa")] = dict(mdl=mdl, xq=list(range(mdl["N"])), rings=[], start="plus")
    mdl = T.model_assignment(inst, "exact")
    rings = [list(range(i * m, (i + 1) * m)) for i in range(n)]
    out[("assign_onehot", "qaoa_xy")] = dict(mdl=mdl, xq=list(range(nm, nm + m)), rings=rings, start="onehot")
    for model, lst in (("hubo_full", None), ("hubo_sparse", lists)):
        mdl = T.model_hubo(inst, lst); N = mdl["N"]
        out[(model, "qaoa")] = dict(mdl=mdl, xq=list(range(N)), rings=[], start="plus")
        K = T.admissible(inst, lists if lst is not None else [inst.order[i] for i in range(n)], mdl["active"], inst.opt)
        out[(model, "dicke_c")] = dict(mdl=dict(mdl, K=K), xq=[], rings=[list(range(N))], start="dicke", K=K)
    mdl = T.model_quadratized(inst)
    out[("quad_full", "qaoa")] = dict(mdl=mdl, xq=list(range(mdl["N"])), rings=[], start="plus")
    return inst, out


def degenerate(spec, inst):
    """Dicke-C whose admissible classes contain only optimal configurations: the outcome is fixed by the start."""
    if spec["start"] != "dicke":
        return False
    w = T.bits(spec["mdl"]["N"]).sum(1)
    cls = np.isin(w, spec["K"])
    return bool(np.all(spec["mdl"]["feas"][cls] & (np.abs(spec["mdl"]["cost"][cls] - inst.opt) < 1e-6)))


# ------------------------------------------------------------------------------------------------ circuits
def z_expansion(En):
    """Exact expansion En(x) = sum_S h_S prod_{q in S} Z_q (Z = +1 on |0>, -1 on |1>), by fast Walsh-Hadamard."""
    h = En.astype(float).copy(); n = len(h); step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            a = h[i:i + step].copy(); b = h[i + step:i + 2 * step].copy()
            h[i:i + step] = a + b; h[i + step:i + 2 * step] = a - b
        step *= 2
    h /= n
    return {S: c for S, c in enumerate(h) if S and abs(c) > 1e-12}        # S = bit mask; constant term dropped


def zz_rotation(qc, qubits, theta):
    """exp(-i theta/2 * Z_q1 ... Z_qk) by a CX parity ladder."""
    for a, b in zip(qubits[:-1], qubits[1:]):
        qc.cx(a, b)
    qc.rz(theta, qubits[-1])
    for a, b in reversed(list(zip(qubits[:-1], qubits[1:]))):
        qc.cx(a, b)


def build_circuit(spec, angles, name):
    mdl = spec["mdl"]; N = mdl["N"]; p = len(angles) // 2
    E = mdl["E"]; rng = E.max() - E.min(); En = (E - E.min()) / (rng if rng > 0 else 1.0)
    terms = z_expansion(En)
    qc = QuantumCircuit(N, name=name)
    if spec["start"] == "plus":
        qc.h(range(N))
    elif spec["start"] == "onehot":
        m = len(spec["rings"][0]); w = np.zeros(1 << m); w[[1 << k for k in range(m)]] = 1 / np.sqrt(m)
        for r in spec["rings"]:
            qc.append(StatePreparation(w), r)
        qc.h(spec["xq"])
    else:                                                     # Dicke-C on hardware: product state, reweighted later
        q = float(np.mean(spec["K"])) / N
        qc.ry(2 * asin(sqrt(q)), range(N))
    for l in range(p):
        g, b = angles[l], angles[p + l]
        for S, c in terms.items():
            zz_rotation(qc, [k for k in range(N) if (S >> k) & 1], 2 * g * c)
        for qb in spec["xq"]:
            qc.rx(2 * b, qb)
        for r in spec["rings"]:
            g_ = len(r)
            edges = [(r[k], r[k + 1]) for k in range(0, g_ - 1, 2)] + [(r[k], r[k + 1]) for k in range(1, g_ - 1, 2)]
            if g_ > 2:
                edges.append((r[-1], r[0]))
            for a_, b_ in edges:
                qc.append(XXPlusYYGate(2 * b), [a_, b_])
    qc.measure_all()
    return qc


def circuit_probs(qc):
    from qiskit.quantum_info import Statevector
    return np.abs(Statevector(qc.remove_final_measurements(inplace=False)).data) ** 2


def reweight(pr, spec):
    """Class-wise reweighting of a product-state Dicke-C distribution onto equal class weights (other classes dropped)."""
    w = T.bits(spec["mdl"]["N"]).sum(1); out = np.zeros_like(pr); kept = 0.0
    for k in spec["K"]:
        cls = w == k; s = pr[cls].sum(); kept += s
        if s > 0:
            out[cls] = pr[cls] / s / len(spec["K"])
    return out, kept


def records():
    recs = [json.loads(l) for l in open(ANGLES) if l.strip()]
    specs = {}
    for name in sorted({r["instance"] for r in recs}):
        inst, models = build_models(name)
        specs[name] = (inst, models)
    out = []
    for r in recs:
        inst, models = specs[r["instance"]]
        spec = models[(r["model"], r["variant"])]
        if degenerate(spec, inst):
            print(f"[tiny-hw] skipped degenerate Dicke-C: {r['instance']}|{r['model']}|p{r['p']} (K_adm={spec['K']})")
            continue
        out.append((r, inst, spec, f"{r['instance']}|{r['model']}|{r['variant']}|p{r['p']}"))
    return out


# ------------------------------------------------------------------------------------------------ commands
def cmd_validate(a):
    worst = 0.0
    for r, inst, spec, name in records():
        qc = build_circuit(spec, np.array(r["angles"]), name)
        pr = circuit_probs(qc)
        if spec["start"] == "dicke":
            pr, _ = reweight(pr, spec)
        circ = T.Circuit(spec["mdl"]["N"], spec["mdl"]["E"], spec["xq"], spec["rings"],
                         T.init_groups(spec["mdl"]["N"], [("dicke", range(spec["mdl"]["N"]), spec["K"])]) if spec["start"] == "dicke"
                         else T.init_groups(spec["mdl"]["N"], [("w", g) for g in spec["rings"]] + [("plus", spec["xq"])]) if spec["start"] == "onehot"
                         else T.init_product(spec["mdl"]["N"]))
        ref = circ.probs(np.array(r["angles"]))
        tvd = 0.5 * np.abs(pr - ref).sum(); worst = max(worst, tvd)
        print(f"  {name:40s} qubits {spec['mdl']['N']:2d}  TVD(Qiskit circuit, simulation) = {tvd:.2e}")
    print(f"[tiny-hw] largest deviation {worst:.2e}" + ("  OK" if worst < 1e-8 else "  MISMATCH"))
    if worst >= 1e-8:
        sys.exit(1)


def cmd_plan(a):
    backend = H.get_backend(a.backend)
    outdir = os.path.join(TINY, a.tag); os.makedirs(outdir, exist_ok=True)
    circuits, meta = [], []
    for r, inst, spec, name in records():
        qc = build_circuit(spec, np.array(r["angles"]), name)
        best = None
        for s in range(a.seeds):
            t = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=s)
            cz = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
            if best is None or cz < best[1]:
                best = (t, cz)
        t, cz = best; t.name = name
        circuits.append(t)
        meta.append({"circuit_name": name, "instance": r["instance"], "model": r["model"], "variant": r["variant"],
                     "p": r["p"], "qubits": spec["mdl"]["N"], "angles": r["angles"], "K": spec.get("K"),
                     "two_qubit_gates": cz, "depth": t.depth(), "shots": a.shots})
        print(f"  {name:40s} qubits {spec['mdl']['N']:2d}  2q gates {cz:5d}  depth {t.depth():5d}")
    if a.uniform:
        for name_i, nq in sorted({(m_["instance"], m_["qubits"]) for m_ in meta}):
            qc = QuantumCircuit(nq, name=f"{name_i}|uniform{nq}|uniform|p0"); qc.h(range(nq)); qc.measure_all()
            t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=0); t.name = qc.name
            circuits.append(t)
            meta.append({"circuit_name": qc.name, "instance": name_i, "model": f"uniform{nq}", "variant": "uniform",
                         "p": 0, "qubits": nq, "angles": [], "K": None, "two_qubit_gates": 0, "depth": t.depth(), "shots": a.shots})
    with open(os.path.join(outdir, "circuits.qpy"), "wb") as f:
        qpy.dump(circuits, f)
    json.dump({"backend": a.backend, "shots": a.shots, "circuits": meta}, open(os.path.join(outdir, "plan.json"), "w"), indent=1)
    tot = sum(m_["two_qubit_gates"] for m_ in meta)
    print(f"[tiny-hw] plan: {len(circuits)} circuits, {tot} two-qubit gates in total, {a.shots} shots each -> {outdir}")
    if a.backend.startswith("ibm:"):
        # measured on ibm_fez (2026-11): about 0.26 ms per shot plus about 2 s per job; 96 USD per minute, 10 min free per month
        meas = len(circuits) * a.shots * 2.6e-4 + 2.0
        print(f"[tiny-hw] expected charge: about {meas:.0f} s = {meas / 60 * 96:.0f} USD at pay-as-you-go, "
              f"{100 * meas / 600:.1f}% of the 10-minute monthly free allowance")


def cmd_run(a):
    outdir = os.path.join(TINY, a.tag)
    plan = json.load(open(os.path.join(outdir, "plan.json")))
    if plan["backend"] != "fake" and not a.confirm:
        sys.exit(f"plan '{a.tag}' targets real hardware ({plan['backend']}); add --confirm to submit it")
    with open(os.path.join(outdir, "circuits.qpy"), "rb") as f:
        circuits = qpy.load(f)
    backend = H.get_backend(plan["backend"]); sampler = plan["backend"].startswith("ibm:")
    job, res, wall = H._submit(backend, circuits, plan["shots"], sampler, context={"plan": os.path.relpath(outdir, ROOT)})
    out = {"backend": plan["backend"], "shots": plan["shots"], "wall_seconds": wall,
           "job_id": str(getattr(job, "job_id", lambda: "")()), **(H._usage_fields(job, res) if sampler or H.is_mqss(backend) or H.is_piastq(backend) else {}),
           "counts": {}}
    for k, c in enumerate(circuits):
        out["counts"][c.name] = H._extract_counts(res, k, sampler)
    if sampler or H.is_mqss(backend) or H.is_piastq(backend):
        out["calibration"] = H.calibration_snapshot(backend, circuits)
    path = os.path.join(outdir, f"counts_{int(time.time())}.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print(f"[tiny-hw] ran {len(circuits)} circuits x {plan['shots']} shots in {wall:.1f} s -> {path}")


def cmd_analyze(a):
    import csv
    outdir = os.path.join(TINY, a.tag)
    files = sorted((f for f in glob.glob(os.path.join(outdir, "counts_*.json"))), key=os.path.getmtime)
    if not files:
        sys.exit(f"no counts in {outdir}")
    data = json.load(open(files[-1])); plan = json.load(open(os.path.join(outdir, "plan.json")))
    by = {(r["instance"], r["model"], r["variant"], r["p"]): (r, inst, spec) for r, inst, spec, _ in records()}
    rows = []
    for meta in plan["circuits"]:
        name = meta["circuit_name"]; cnt = data["counts"].get(name)
        if cnt is None:
            continue
        nq = meta["qubits"]; shots = sum(cnt.values())
        hw = np.zeros(1 << nq)
        for key, v in cnt.items():
            hw[int(key.replace(" ", ""), 2)] += v
        hw /= shots
        if meta["variant"] == "uniform":
            ideal = np.full(1 << nq, 1 / (1 << nq))
            rows.append(dict(circuit=name, instance=meta["instance"], model=meta["model"], variant="uniform", p=0, qubits=nq,
                             shots=shots, two_qubit_gates=0, **_fid(hw, ideal, shots)))
            continue
        r, inst, spec = by[(meta["instance"], meta["model"], meta["variant"], meta["p"])]
        qc = build_circuit(spec, np.array(r["angles"]), name)
        ideal = circuit_probs(qc)
        mdl = spec["mdl"]
        hw_m, id_m = hw, ideal; kept_hw = kept_id = 1.0
        if spec["start"] == "dicke":
            hw_m, kept_hw = reweight(hw, spec); id_m, kept_id = reweight(ideal, spec)
        mh = T.metrics(hw_m, mdl, inst.opt); mi = T.metrics(id_m, mdl, inst.opt); ms = T.metrics(hw, mdl, inst.opt)
        seen = mdl["feas"] & (hw_m > 0)                     # best feasible solution among the (kept) hardware samples
        best_hw = float(mdl["cost"][seen].min()) if seen.any() else np.nan
        # the same for SIM_SHOTS samples drawn from the ideal distribution (a noiseless device); the seed depends only on
        # the circuit name, so every device's analysis gets the same simulated value
        import zlib
        sim = np.random.default_rng(zlib.crc32(name.encode())).multinomial(SIM_SHOTS, id_m / id_m.sum())
        seen_sim = mdl["feas"] & (sim > 0)
        best_sim = float(mdl["cost"][seen_sim].min()) if seen_sim.any() else np.nan
        rows.append(dict(circuit=name, instance=meta["instance"], model=meta["model"], variant=meta["variant"], p=meta["p"],
                         qubits=nq, shots=shots, two_qubit_gates=meta["two_qubit_gates"],
                         hw_p_feasible=mh["p_feasible"], ideal_p_feasible=mi["p_feasible"],
                         hw_p_opt=mh["p_opt"], ideal_p_opt=mi["p_opt"], hw_p_near=mh["p_near"], ideal_p_near=mi["p_near"],
                         hw_exp_cost_feasible=mh["exp_cost_feasible"], ideal_exp_cost_feasible=mi["exp_cost_feasible"],
                         hw_p_opt_per_shot=ms["p_opt"], kept_fraction_hw=kept_hw, kept_fraction_ideal=kept_id,
                         hw_best_cost_feasible=best_hw, ideal_best_cost_feasible_sampled=best_sim, opt=inst.opt,
                         **_fid(hw, ideal, shots)))
        print(f"  {name:40s} P(feas) hw {mh['p_feasible']:.3f} / ideal {mi['p_feasible']:.3f}   "
              f"P(opt) hw {mh['p_opt']:.4f} / ideal {mi['p_opt']:.4f}   per shot {ms['p_opt']:.4f}")
    path = os.path.join(outdir, "analysis.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r_ in rows for k in r_}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99))
        w.writeheader(); w.writerows(rows)
    print(f"[tiny-hw] analysis -> {path}")


def cmd_figure(a):
    """Per-shot probability of an optimal sample on hardware, all models, exact 95% intervals -> tex/figures/tiny_hw.pdf
    (run tiny_ibm, ibm_fez) or tex/figures/tiny_hw_<suffix>.pdf for any other run (tiny_iqm -> tiny_hw_iqm.pdf, EQE1;
    tiny_piastq -> tiny_hw_piastq.pdf, PIAST-Q)."""
    from scipy.stats import beta
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    outdir = os.path.join(TINY, a.tag)
    files = sorted(glob.glob(os.path.join(outdir, "counts_*.json")), key=os.path.getmtime)
    if not files:
        sys.exit(f"no counts in {outdir}")
    data = json.load(open(files[-1]))
    cp = lambda k, n: ((0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k)))
    P = {}
    for r, inst, spec, name in records():
        if name not in data["counts"]:
            continue
        N = spec["mdl"]["N"]; hw = np.zeros(1 << N)
        for k, v in data["counts"][name].items():
            hw[int(k.replace(" ", ""), 2)] += v
        opt = spec["mdl"]["feas"] & (np.abs(spec["mdl"]["cost"] - inst.opt) < 1e-6)
        k = int(hw[opt].sum()); n = int(hw.sum())
        P[(r["instance"], r["model"], r["variant"], r["p"])] = (k / n, *cp(k, n), k)
    models = [("assign_generic", "qaoa", "Assignment,\ngeneric", "#b0b0b0"), ("assign_exact", "qaoa", "Assignment,\nexact pen.", "#909090"),
              ("assign_onehot", "qaoa_xy", "Assignment,\none-hot XY", "#606060"), ("quad_full", "qaoa", "Quadratized\nQUBO (ours)", "#9bbb59"),
              ("hubo_full", "qaoa", "H\n(ours)", "#4f81bd"), ("hubo_sparse", "qaoa", "H-R\n(ours)", "#2c5d9e"),
              ("hubo_full", "dicke_c", "H, Dicke-C\nper shot (ours)", "#c0504d")]
    titles = {"tinyA": "tinyA: 3 customers x 4 facilities, optimum 29", "tinyB": "tinyB: 4 customers x 4 facilities, optimum 43"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, inst in zip(axes, ("tinyA", "tinyB")):
        for i, (mo, va, lab, col) in enumerate(models):
            for j, p in enumerate((1, 2)):
                v = P.get((inst, mo, va, p))
                if v is None:
                    continue
                x = i + (j - 0.5) * 0.36; val, lo, hi, k = v
                if k == 0:
                    ax.errorbar(x, hi, yerr=[[hi * 0.6], [0]], lolims=True, fmt="v", color=col, ms=6, capsize=0, mec="black", mew=0.4)
                else:
                    ax.bar(x, val, 0.34, color=col, edgecolor="black", linewidth=0.4, alpha=0.95 if p == 2 else 0.6)
                    ax.errorbar(x, val, yerr=[[val - lo], [hi - val]], fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        ax.set_yscale("log"); ax.set_ylim(3e-5, 1.5); ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m[2] for m in models], fontsize=6.5); ax.axvline(2.5, color="grey", lw=0.6, ls=":")
        ax.set_title(titles[inst], fontsize=8.5)
    device = {"tiny_ibm": "ibm_fez", "tiny_iqm": "EQE1", "tiny_piastq": "PIAST-Q"}.get(a.tag, a.tag)
    axes[0].set_ylabel(f"P(optimal sample) on {device}, per shot")
    nshots = max(sum(c.values()) for c in data["counts"].values())          # 2,000 on ibm_fez and EQE1, 200 on PIAST-Q
    fig.text(0.5, 0.005, "light bars: p = 1, dark bars: p = 2; whiskers: exact 95% intervals; triangles: no optimal sample "
             f"in {nshots:,} shots (at the upper 95% bound)", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fname = "tiny_hw.pdf" if a.tag == "tiny_ibm" else f"tiny_hw_{a.tag.split('_', 1)[-1]}.pdf"
    path = os.path.join(ROOT, "tex", "figures", fname); os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    print(f"[tiny-hw] figure -> {path}")


def _fid(hw, ideal, shots):
    f = float(np.sum(np.sqrt(hw * ideal)) ** 2)
    ceil = float(np.median([np.sum(np.sqrt(np.random.default_rng(s).multinomial(shots, ideal / ideal.sum()) / shots * ideal)) ** 2
                            for s in range(20)]))
    return dict(hellinger_fidelity=f, hellinger_fidelity_ceiling=ceil)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validate", "plan", "run", "analyze", "figure"])
    ap.add_argument("--backend", default="fake")
    ap.add_argument("--tag", default="tiny_dry")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    {"validate": cmd_validate, "plan": cmd_plan, "run": cmd_run, "analyze": cmd_analyze, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
