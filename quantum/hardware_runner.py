"""Gate-based hardware experiments for the assignment-free UFLP models (fixed-angle QAOA circuits).

Angles are optimized in exact simulation (qaoa_hubo.py --angles-out) and executed unchanged on hardware, so every
hardware number has an exact ideal counterpart. Variants:
  qaoa        Hadamard start, RX mixer
  dicke_cert  Dicke-C: equal weights on the LP-admissible cardinality classes K_adm, XY ring mixer (final pool)
  dicke_xy    Dicke-1: shell k, XY ring mixer (archive)
  dicke_range_eq  Dicke-R: shells K with equal weights, XY ring mixer
  uniform     Hadamard layer only (sampling baseline)
Dicke states are NOT prepared on hardware (an exact preparation costs about 2km CZ gates). Instead every Dicke circuit
starts from the product state RY(theta)^m with sin^2(theta/2) = mean(K)/m. That state gives the same amplitude to all
strings of a given weight, and the XY circuit conserves the weight, so keeping the shots in the shells K and giving each
shell weight 1/|K| reproduces the Dicke-C / Dicke-1 / Dicke-R distribution exactly, at every set of angles (checked to
1e-16 in simulation). The simulator optimizes the angles on the exact Dicke state, so running those angles here gives the
optimized Dicke algorithm itself, at the cost of keeping only the fraction sum_{k in K} b_k(q) of the shots. On a noisy
device this post-selection mitigates errors only partly: errors that move a sample out of the shells K are removed,
but errors that move a sample from another shell into K are not (the product state legitimately populates all shells).

Commands (run from the repository root):
  rank     transpile dummy circuits for many bundles and list them by two-qubit gate count (choose instances)
  plan     build the circuits of the chosen (instance, variant, p) records, transpile them, save plan.json + circuits.qpy
  probe    one tiny job (Bell pair) and one 12-qubit job: measures what one job costs before anything else is spent
  run      submit a plan as one batch, save raw counts and every timing/usage field the backend reports
  analyze  metrics per circuit and comparison with the ideal distribution of the same circuit

Backends (--backend): "fake" (generic 54-qubit 6 x 9 square lattice, CZ plus single-qubit gates, local noisy simulation
with qiskit-aer; for dry runs), "ibm:<name>" (qiskit-ibm-runtime, SamplerV2), or "module:<path.py>" (a file defining
get_backend(), e.g. for the LRZ Munich Quantum Software Stack; see quantum/backend_lrz_template.py).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qaoa_hubo as Q  # noqa: E402
from common import Instance, hubo_energy_table, load_hubo, restrict_hubo  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_bundle(path):
    """The model bundle of a hardware circuit. The plans record the absolute path on the author's machine
    (...\\data\\export\\<instance>); on any other machine the same bundle is found by its folder name in data/export/
    (rebuilt by the pipeline) or in data/hardware/bundles/ (shipped for the benchmark instances of the paper)."""
    name = os.path.basename(str(path).replace("\\", "/").rstrip("/"))
    for cand in (path, os.path.join(ROOT, "data", "export", name), os.path.join(ROOT, "data", "hardware", "bundles", name)):
        if os.path.exists(os.path.join(cand, "hubo_sparsified.json")):
            return cand
    raise FileNotFoundError(f"bundle '{name}' not found in data/export/ or data/hardware/bundles/")


# ----------------------------------------------------------------------------------------------------------- backends
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Credentials outside every repository, shared with the IMPGATE-LP code (QAOA_IMP/hardware/hw_ibm.py):
# <repos>/_secrets/ibm_quantum.json with "token" (or "apikey"), optional "instance" (or "crn") and "channel".
IBM_SECRETS = os.path.join(os.path.dirname(REPO), "_secrets", "ibm_quantum.json")
IQM_JOB_LOG = os.path.join(REPO, "data", "hardware", "iqm_jobs.json")
PIASTQ_JOB_LOG = os.path.join(REPO, "data", "hardware", "piastq_jobs.json")
JOB_LOG = os.path.join(REPO, "data", "hardware", "ibm_jobs.json")


def ibm_service():
    """QiskitRuntimeService from the shared secrets file, else from the account saved with save_account()."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    if os.path.exists(IBM_SECRETS):
        cfg = json.load(open(IBM_SECRETS))
        token = cfg.get("token") or cfg.get("apikey") or cfg.get("api_key") or cfg.get("apiKey")
        instance = cfg.get("instance") or cfg.get("crn")
        if instance and "PASTE" in instance:
            instance = None
        if not token or "PASTE" in token:
            sys.exit(f"No API key found in {IBM_SECRETS} (expected a field 'token' or 'apikey').")
        print(f"[ibm] credentials: {IBM_SECRETS}")
        return QiskitRuntimeService(channel=cfg.get("channel", "ibm_quantum_platform"), token=token, instance=instance)
    print("[ibm] credentials: account saved with QiskitRuntimeService.save_account()")
    return QiskitRuntimeService()


def calibration_snapshot(backend, circuits):
    """Device-reported errors on the physical qubits and couplers each transpiled circuit uses (median and max of the
    two-qubit, single-qubit and readout errors), from backend.target at run time, and the estimated success probability
    (ESP): the product of (1 - error) over every gate and measurement of the circuit. On IBM the single-qubit gate is sx,
    on IQM r; for EQE1 the errors come from the day's calibration file (backend_lrz.py), recorded under 'source'.
    Never raises."""
    snap = {"device": getattr(backend, "name", "?"), "retrieved": time.strftime("%Y-%m-%d %H:%M:%S"), "circuits": {}}
    if getattr(backend, "calibration_info", None):
        snap["source"] = backend.calibration_info
    try:
        tgt = backend.target
        one_q = next((n for n in ("sx", "r", "prx", "rx") if n in tgt.operation_names), "sx")
        def err(op, qargs):
            try:
                pr = tgt[op][qargs]
                return None if pr is None or pr.error is None else float(pr.error)
            except Exception:
                return None
        stats = lambda v: {"median": float(np.median(v)), "max": float(np.max(v))} if v else None
        for c in circuits:
            qs, edges = set(), set()
            for ins in c.data:
                idx = tuple(c.find_bit(q).index for q in ins.qubits)
                if ins.operation.name in ("barrier", "delay"):
                    continue
                qs.update(idx)
                if len(idx) == 2:
                    edges.add((ins.operation.name, idx))
            e2 = [x for n, e in edges if (x := err(n, e)) is not None]
            e1 = [x for q in qs if (x := err(one_q, (q,))) is not None]
            ro = [x for q in qs if (x := err("measure", (q,))) is not None]
            esp, known = 1.0, True                              # estimated success probability, over every instruction
            for ins in c.data:
                if ins.operation.name in ("barrier", "delay"):
                    continue
                x = err(ins.operation.name, tuple(c.find_bit(q).index for q in ins.qubits))
                if x is None:
                    known = known and ins.operation.name in ("rz",)          # virtual rz carries no error
                else:
                    esp *= 1.0 - x
            snap["circuits"][c.name] = {"physical_qubits": len(qs), "couplers": len(edges),
                                        "two_qubit_error": stats(e2), "sx_error": stats(e1), "readout_error": stats(ro),
                                        "one_qubit_gate": one_q, "esp": esp if known else None}
    except Exception as e:
        snap["error"] = str(e)
    return snap


def _log_job(entry, log=None):
    """Record a submitted job at once, before waiting for it, so its results can be fetched if the wait is interrupted."""
    log = log or JOB_LOG
    os.makedirs(os.path.dirname(log), exist_ok=True)
    jobs = json.load(open(log)) if os.path.exists(log) else []
    jobs.append(entry)
    json.dump(jobs, open(log, "w"), indent=1)


def is_mqss(backend):
    """An LRZ backend of the Munich Quantum Software Stack (e.g. EQE1, Euro-Q-Exa)."""
    return type(backend).__name__.startswith("MQSS")


def is_piastq(backend):
    """PIAST-Q at PCSS (AQT trapped ions) through pcss-qapi."""
    return any(c.__name__ == "PIAST_Q" for c in type(backend).__mro__)


class _PiastqResult:
    """Counts per submitted circuit, merged over its 200-shot jobs (the interface _extract_counts uses)."""
    def __init__(self, counts):
        self._counts = counts

    def get_counts(self, k=None):
        return self._counts[0 if k is None else k]

    def to_dict(self):
        return {}


class _PiastqJobs:
    def __init__(self, ids, billed):
        self.ids, self.usage = ids, billed

    def job_id(self):
        return ",".join(self.ids)


def _piastq_used_seconds(backend):
    try:
        for d in backend.qapi_client.get_my_usage(verbose=False) or []:
            if (d.get("device") or {}).get("name") == "PIAST-Q":
                return d["member_quota"]["used"] / 1e6
    except Exception:
        pass
    return None


def _piastq_recover(backend, circuits, progress, prog_path, context, BP):
    """Collect jobs that an earlier, interrupted call submitted for this plan (data/hardware/piastq_jobs.json) but did not
    collect: succeeded, queued or running jobs are reconnected and waited for; failed ones are left to be submitted again.
    A restart thus never pays twice for a job that was already accepted."""
    if not os.path.exists(PIASTQ_JOB_LOG):
        return
    plan = (context or {}).get("plan")
    index = {c.name: k for k, c in enumerate(circuits)}
    latest = {}
    for e in json.load(open(PIASTQ_JOB_LOG)):
        if e.get("plan") == plan and e.get("circuit") in index:
            latest[(e["circuit"], int(e.get("chunk", 0)))] = e
    todo = [(n, j, e) for (n, j), e in latest.items() if str(j) not in progress.get(n, {}).get("chunks", {})]
    if not todo:
        return
    print(f"[piastq] {len(todo)} jobs submitted earlier but not collected: reconnecting to them first ...", flush=True)
    for n, j, e in todo:
        try:
            status = backend.open_qapi.client.get(f"/jobs/{e['job_id']}", timeout=60).raise_for_status().json().get("status")
        except Exception as ex:
            print(f"[piastq] job {e['job_id']} ({n}): status not available ({type(ex).__name__}); it will be submitted again")
            continue
        if status not in ("succeeded", "queued", "running"):
            print(f"[piastq] job {e['job_id']} ({n}) is {status}: it will be submitted again")
            continue
        try:
            res = BP.wait_result(BP.reattach(backend, e["job_id"], circuits[index[n]], int(e["shots"])))
        except Exception as ex:
            print(f"[piastq] job {e['job_id']} ({n}) could not be collected ({type(ex).__name__}: {ex}); it will be submitted again")
            continue
        entry = progress.setdefault(n, {"chunks": {}, "job_ids": []})
        entry["chunks"][str(j)] = dict(res.get_counts()); entry["job_ids"].append(e["job_id"])
        json.dump(progress, open(prog_path, "w"), indent=1)
        print(f"[piastq] collected job {e['job_id']} ({n}, {status})", flush=True)


def _submit_piastq(backend, circuits, shots, context, batch=8):
    """PIAST-Q takes one circuit and at most 200 shots per job: each circuit runs as ceil(shots/200) jobs, submitted in
    batches of eight. After every batch the counts so far are saved in <plan>/piastq_progress.json and the billed time is
    read; the run stops cleanly when PIASTQ_BUDGET_MIN (minutes of device time for this call) is exceeded or a job fails.
    Running the same command again continues with the circuits still missing and never repeats a finished job."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import backend_piastq as BP
    per = [int(n) for n in shots] if isinstance(shots, (list, tuple)) else [int(shots)] * len(circuits)
    plan_dir = os.path.join(REPO, (context or {}).get("plan", "."))
    prog_path = os.path.join(plan_dir, "piastq_progress.json")
    progress = json.load(open(prog_path)) if os.path.exists(prog_path) else {}
    _piastq_recover(backend, circuits, progress, prog_path, context, BP)
    if os.environ.get("PIASTQ_COLLECT_ONLY"):
        done = sum(1 for c in circuits if c.name in progress)
        print(f"[piastq] collect-only: {done} of {len(circuits)} circuits have results in "
              f"{os.path.relpath(prog_path, REPO)}; no new job submitted", flush=True)
        sys.exit(0)
    budget = float(os.environ.get("PIASTQ_BUDGET_MIN", "0") or 0) * 60 or None
    used0 = _piastq_used_seconds(backend)
    chunks = lambda n: [min(BP.MAX_SHOTS_PER_JOB, n - i) for i in range(0, n, BP.MAX_SHOTS_PER_JOB)]
    tasks = [(k, j, m) for k, c in enumerate(circuits) for j, m in enumerate(chunks(per[k]))
             if str(j) not in progress.get(c.name, {}).get("chunks", {})]
    done_before = sum(len(chunks(per[k])) for k in range(len(circuits))) - len(tasks)
    print(f"[piastq] {len(tasks)} jobs to run ({done_before} done before), {len(circuits)} circuits; "
          f"budget {budget / 60 if budget else 'none'} min; billed so far {used0 if used0 is not None else '?'} s", flush=True)
    stopped = None
    for start in range(0, len(tasks), batch):
        used = _piastq_used_seconds(backend)
        if budget and used0 is not None and used is not None and used - used0 > budget:
            stopped = f"budget of {budget / 60:.1f} min reached ({(used - used0) / 60:.1f} min billed in this call)"
            break
        group = []
        for k, j, m in tasks[start:start + batch]:
            job = backend.run(circuits[k], shots=m)
            _log_job({"job_id": str(job.job_id()), "backend": "PIAST-Q", "circuit": circuits[k].name, "chunk": j, "shots": m,
                      "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": (context or {}).get("plan"),
                      "calibration_day": (getattr(backend, "calibration_info", None) or {}).get("day")}, PIASTQ_JOB_LOG)
            group.append((k, j, job))
        for k, j, job in group:                              # collect every job of the batch: they have all run (and cost)
            try:
                res = BP.wait_result(job)
            except Exception as e:
                stopped = f"job {job.job_id()} ({circuits[k].name}) failed: {type(e).__name__}: {e}"
                continue
            e = progress.setdefault(circuits[k].name, {"chunks": {}, "job_ids": []})
            e["chunks"][str(j)] = dict(res.get_counts()); e["job_ids"].append(str(job.job_id()))
        json.dump(progress, open(prog_path, "w"), indent=1)
        now = _piastq_used_seconds(backend)
        n_done = sum(len(v["chunks"]) for v in progress.values())
        print(f"[piastq] {n_done} jobs done; billed in this call {((now or 0) - (used0 or 0)) / 60:.1f} min", flush=True)
        if stopped:
            break
    missing = [c.name for k, c in enumerate(circuits) if len(progress.get(c.name, {}).get("chunks", {})) < len(chunks(per[k]))]
    if missing:
        sys.exit(f"[piastq] stopped: {stopped or 'incomplete'}; {len(missing)} circuits still missing. Finished circuits are "
                 f"kept in {os.path.relpath(prog_path, REPO)}: run the same command again to continue.")
    counts, ids = [], []
    for c in circuits:
        merged = {}
        for cnt in progress[c.name]["chunks"].values():
            for key, v in cnt.items():
                merged[key] = merged.get(key, 0) + v
        counts.append(merged); ids += progress[c.name]["job_ids"]
    billed = {"billed_seconds_this_call": None if used0 is None else round((_piastq_used_seconds(backend) or used0) - used0, 2),
              "jobs": len(ids)}
    return _PiastqJobs(ids, billed), _PiastqResult(counts)


def get_backend(spec):
    if spec == "fake":
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.transpiler import CouplingMap
        cm = CouplingMap.from_grid(6, 9)
        return GenericBackendV2(num_qubits=54, coupling_map=cm, basis_gates=["cz", "rz", "sx", "x"], seed=1)
    if spec.startswith("ibm:"):
        return ibm_service().backend(spec[4:])
    if spec.startswith("module:"):
        path = spec[7:]
        mod_spec = importlib.util.spec_from_file_location("user_backend", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod.get_backend()
    raise ValueError(f"unknown backend spec {spec}")


def two_qubit_count(qc):
    return sum(1 for ins in qc.data if ins.operation.num_qubits == 2)


def transpile_best(qc, backend, seeds):
    best = None
    for s in range(seeds):
        t = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=s)
        key = (two_qubit_count(t), t.depth())
        if best is None or key < best[0]:
            best = (key, t)
    return best[1], best[0][0], best[0][1]


# ----------------------------------------------------------------------------------------------------------- circuits
# Variants whose initial state is a superposition of Dicke states. On hardware all of them start from a product state
# and are reweighted class by class (see the module docstring); dicke_cert is Dicke-C of the paper, the final pool's
# cardinality-aware start, whose angles the simulator optimizes on the exact Dicke-C state.
DICKE_VARIANTS = ("dicke_cert", "dicke_xy", "dicke_range_eq", "dicke_range", "dicke_lp")


def product_q(m, shells):
    return float(np.mean(shells)) / m


def build_circuit(rec, m, linear_z, monos):
    """Logical circuit (with measurements) for one record of --angles-out, or for the uniform baseline."""
    v = rec["variant"]
    qc = QuantumCircuit(m)
    if v == "uniform":
        qc.h(range(m))
    elif v == "qaoa":
        qc.compose(Q.circuit(m, linear_z, monos, np.array(rec["angles"]), None, "x"), inplace=True)
    elif v in DICKE_VARIANTS:
        q = product_q(m, rec["shells"])
        theta = 2 * np.arcsin(np.sqrt(q))
        qc.ry(theta, range(m))
        qc.compose(Q.circuit(m, linear_z, monos, np.array(rec["angles"]), None, "xy", prepare=False), inplace=True)
    else:
        raise ValueError(f"variant {v} is not supported on hardware")
    qc.measure_all()
    return qc


def ideal_distribution(rec, m, energy):
    """Exact output distribution of the hardware circuit (before post-selection)."""
    v = rec["variant"]
    if v == "uniform":
        return np.full(1 << m, 1.0 / (1 << m))
    if v == "qaoa":
        mode = {"mixer": "x", "init": np.full(1 << m, 1 / np.sqrt(1 << m), dtype=complex)}
    else:
        q = product_q(m, rec["shells"])
        mode = {"mixer": "xy", "init": Q.product_state(m, np.full(m, q))}
    return np.abs(Q.simulate(m, energy, np.array(rec["angles"]), mode)) ** 2


# ----------------------------------------------------------------------------------------------------------- commands
def cmd_rank(a):
    backend = get_backend(a.backend)
    rows = []
    for b in a.bundles:
        inst = Instance(b)
        off_, lz, mo = load_hubo(os.path.join(b, "hubo_sparsified.json"))
        if inst.active is not None:                         # L / P bundles: circuit on the surviving facilities
            off_, lz, mo = restrict_hubo(off_, lz, mo, inst.active)
        for v in ("qaoa", "dicke_xy"):
            for p in a.p:
                rec = {"variant": v, "angles": [1e-3] * p + [0.3] * p, "shells": [max(1, inst.m // 3)]}
                t, cz, depth = transpile_best(build_circuit(rec, inst.m, lz, mo), backend, a.seeds)
                rows.append((inst.name, v, p, cz, depth, len(mo)))
                print(f"  {inst.name:28s} {v:9s} p={p}: 2q gates {cz:4d}, depth {depth:4d}, monomials {len(mo)}")
    rows.sort(key=lambda r: (r[2], r[3]))
    out = os.path.join(a.outdir, "rank.json"); os.makedirs(a.outdir, exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


def cmd_plan(a):
    backend = get_backend(a.backend)
    recs = [json.loads(l) for l in open(a.angles) if l.strip()]
    recs = [r for r in recs if r["p"] in a.p and r["variant"] in a.variants
            and (not a.instances or r["instance"] in a.instances) and r["model"] == "sparsified"]
    # keep the last record per (instance, variant, p) in case the angles file was appended to several times
    keyed = {}
    for r in recs:
        keyed[(r["instance"], r["variant"], r["p"])] = r
    recs = list(keyed.values())
    if a.uniform:
        for inst_name in sorted({r["instance"] for r in recs}):
            r0 = next(r for r in recs if r["instance"] == inst_name)
            recs.append({"bundle": r0["bundle"], "instance": inst_name, "variant": "uniform", "p": 0, "angles": [], "shells": None})
    circuits, meta = [], []
    for r in sorted(recs, key=lambda r: (r["instance"], r["variant"], r["p"])):
        bundle = resolve_bundle(r["bundle"])
        inst = Instance(bundle)
        off_, lz, mo = load_hubo(os.path.join(bundle, "hubo_sparsified.json"))
        if inst.active is not None:
            off_, lz, mo = restrict_hubo(off_, lz, mo, inst.active)
        t, cz, depth = transpile_best(build_circuit(r, inst.m, lz, mo), backend, a.seeds)
        t.name = f"{r['instance']}|{r['variant']}|p{r['p']}"
        circuits.append(t)
        meta.append({**r, "two_qubit_gates": cz, "depth": depth, "circuit_name": t.name, "shots": a.shots})
        print(f"  {t.name:50s} 2q gates {cz:4d}, depth {depth:4d}")
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "circuits.qpy"), "wb") as f:
        qpy.dump(circuits, f)
    json.dump({"backend": a.backend, "shots": a.shots, "circuits": meta}, open(os.path.join(a.outdir, "plan.json"), "w"), indent=1)
    tot = sum(m["two_qubit_gates"] for m in meta)
    print(f"plan: {len(circuits)} circuits, {tot} two-qubit gates in total, {a.shots} shots each -> {a.outdir}")
    if a.backend.startswith("ibm:"):
        # rough QPU time, as in the IMPGATE-LP runs: shots x (repetition delay + circuit) plus a few seconds per circuit
        rep = getattr(backend, "default_rep_delay", None) or 2.5e-4
        est = sum(a.shots * (rep + 2e-5) + 2.0 for _ in circuits)
        print(f"estimated IBM QPU time about {est:.0f} s (rough; the probe and the first job report the real usage)")
        # measured on ibm_fez (2026-11): about 0.26 ms per shot plus about 2 s per job; pay-as-you-go 96 USD per minute,
        # free allowance 10 min per month
        meas = len(circuits) * a.shots * 2.6e-4 + 2.0
        print(f"expected charge (measured rate): about {meas:.0f} s = {meas / 60 * 96:.0f} USD at pay-as-you-go, "
              f"{100 * meas / 600:.1f}% of the 10-minute monthly free allowance")


def _extract_counts(result_or_pub, i, sampler):
    if sampler:
        return result_or_pub[i].data.meas.get_counts()
    return result_or_pub.get_counts(i)


def _usage_fields(job, result):
    """Collect whatever timing / usage information the provider exposes, without assuming a particular API."""
    info = {}
    for name in ("usage", "metrics", "usage_estimation"):
        try:
            attr = getattr(job, name, None)
            val = attr() if callable(attr) else attr
            if val is not None:
                info[name] = val if isinstance(val, (int, float, str, dict, list)) else str(val)
        except Exception as e:  # provider-specific failures are recorded, not fatal
            info[name + "_error"] = str(e)
    try:                                                        # MQSS: timestamps only in the result's dictionary
        ts = result.to_dict().get("timestamps")
        if ts:
            info["result_timestamps"] = {k: str(v) for k, v in ts.items()}
    except Exception:
        pass
    for name in ("timestamps", "metadata", "time_taken", "date"):
        try:
            val = getattr(result, name, None)
            val = val() if callable(val) else val
            if val is not None:
                info["result_" + name] = val if isinstance(val, (int, float, str, dict, list)) else str(val)
        except Exception as e:
            info["result_" + name + "_error"] = str(e)
    return info


def _submit(backend, circuits, shots, sampler, context=None):
    """shots: one number for all circuits, or a list with one number per circuit (one job either way on IBM)."""
    t0 = time.time()
    per_circuit = isinstance(shots, (list, tuple))
    if sampler:
        from qiskit_ibm_runtime import SamplerV2
        smp = SamplerV2(mode=backend)
        smp.options.dynamical_decoupling.enable = True            # as in the IMPGATE-LP runs
        smp.options.dynamical_decoupling.sequence_type = "XY4"
        job = smp.run([(c, None, int(n)) for c, n in zip(circuits, shots)]) if per_circuit else smp.run(circuits, shots=shots)
        jid = str(job.job_id())
        _log_job({"job_id": jid, "backend": backend.name, "shots": shots, "circuits": len(circuits),
                  "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), **(context or {})})
        print(f"[ibm] submitted job {jid} (logged in {os.path.relpath(JOB_LOG, REPO)}); waiting for the result. "
              f"If the wait is interrupted, fetch it later with the 'fetch' step.", flush=True)
    elif is_mqss(backend):
        # LRZ / IQM: the circuits were transpiled here for this device and run as they are (no_modify=True: no server-side
        # transpilation), so the reported qubits, gates and depth are those executed; one shot count per job
        if per_circuit and len(set(shots)) > 1:
            sys.exit("mixed shot counts in one job are not supported on MQSS backends: split the plan by shot count")
        n = shots[0] if per_circuit else shots
        job = backend.run(circuits, shots=int(n), no_modify=True)
        jid = str(job.job_id())
        _log_job({"job_id": jid, "backend": backend.name, "shots": n, "circuits": len(circuits),
                  "submitted": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "calibration_day": (getattr(backend, "calibration_info", None) or {}).get("day"), **(context or {})},
                 IQM_JOB_LOG)
        print(f"[lrz] submitted job {jid} ({len(circuits)} circuits x {n} shots; logged in "
              f"{os.path.relpath(IQM_JOB_LOG, REPO)}); waiting for the result ...", flush=True)
    elif is_piastq(backend):
        job, result = _submit_piastq(backend, circuits, shots, context)
        return job, result, time.time() - t0
    else:
        if per_circuit and len(set(shots)) > 1:
            sys.exit("mixed shot counts need an IBM backend (per-circuit shots); local backends take one shot count")
        job = backend.run(circuits, shots=shots[0] if per_circuit else shots)
    result = job.result()
    wall = time.time() - t0
    return job, result, wall


def cmd_probe(a):
    backend = get_backend(a.backend)
    sampler = a.backend.startswith("ibm:")
    bell = QuantumCircuit(2); bell.h(0); bell.cx(0, 1); bell.measure_all()
    wide = QuantumCircuit(12); wide.h(range(12)); wide.measure_all()
    report = {"backend": a.backend, "jobs": []}
    for qc, shots, label in ((bell, 100, "bell_100_shots"), (wide, 1000, "h12_1000_shots")):
        t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=1)
        job, res, wall = _submit(backend, [t], shots, sampler)
        counts = _extract_counts(res, 0, sampler)
        entry = {"label": label, "shots": shots, "wall_seconds": wall, "job_id": str(getattr(job, "job_id", lambda: "")()),
                 "distinct_outcomes": len(counts), **_usage_fields(job, res)}
        report["jobs"].append(entry)
        print(json.dumps(entry, indent=1, default=str))
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, f"probe_{int(time.time())}.json")
    json.dump(report, open(out, "w"), indent=1, default=str)
    print("wrote", out, "- read the usage / timestamp fields above to size the real runs")


def cmd_fetch(a):
    """Download a finished IBM job (e.g. after an interrupted wait) and save it like 'run' does."""
    with open(os.path.join(a.plan, "circuits.qpy"), "rb") as f:
        circuits = qpy.load(f)
    jobs = json.load(open(JOB_LOG)) if os.path.exists(JOB_LOG) else []
    entry = next((j for j in jobs if j["job_id"] == a.job), None)
    names = entry["selection"] if entry and entry.get("selection") else [c.name for c in circuits]
    job = ibm_service().job(a.job)
    res = job.result()
    out = {"backend": entry["backend"] if entry else "ibm", "shots": entry["shots"] if entry else None, "wall_seconds": None,
           "job_id": a.job, **_usage_fields(job, res), "counts": {}}
    for k, name in enumerate(names):
        out["counts"][name] = _extract_counts(res, k, True)
    out["counts"] = _aggregate_replicas(out["counts"])
    path = os.path.join(a.plan, f"counts_{int(time.time())}.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print(f"fetched job {a.job}: {len(names)} circuits -> {path}")


def _aggregate_replicas(counts):
    """Sum the counts of replicated circuits 'name#1', 'name#2', ... under 'name'."""
    out = {}
    for name, cnt in counts.items():
        base = name.split("#")[0]
        acc = out.setdefault(base, {})
        for k, v in cnt.items():
            acc[k] = acc.get(k, 0) + v
    return out


def cmd_merge(a):
    """Combine several plans for the same backend into one plan, so that they are submitted as one job.
    IBM's Sampler requires one shot count per job, so the job uses the smallest shot count of the plans and a circuit
    that needs more shots enters it as several identical copies 'name#1', 'name#2', ..., whose counts 'run' and 'fetch'
    add up again (statistically the same as one longer run). Circuit names must be unique across the plans."""
    all_circ, all_meta, backends = [], [], set()
    for d in a.plans:
        plan = json.load(open(os.path.join(d, "plan.json")))
        with open(os.path.join(d, "circuits.qpy"), "rb") as f:
            circs = qpy.load(f)
        backends.add(plan["backend"])
        by_name = {m["circuit_name"]: m for m in plan["circuits"]}
        for c in circs:
            m = dict(by_name[c.name]); m.setdefault("shots", plan["shots"])
            all_circ.append(c); all_meta.append(m)
    if len(backends) != 1:
        sys.exit(f"plans target different backends: {sorted(backends)}")
    names = [c.name for c in all_circ]
    if len(set(names)) != len(names):
        sys.exit("duplicate circuit names across the plans; they cannot share one job")
    base = min(m["shots"] for m in all_meta)
    job_circ = []
    for c, m in zip(all_circ, all_meta):
        if m["shots"] % base:
            sys.exit(f"{c.name}: {m['shots']} shots is not a multiple of the job's {base} shots")
        reps = m["shots"] // base
        if reps == 1:
            job_circ.append(c)
        for r in range(1, reps + 1) if reps > 1 else ():
            cc = c.copy(); cc.name = f"{c.name}#{r}"; job_circ.append(cc)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "circuits.qpy"), "wb") as f:
        qpy.dump(job_circ, f)
    json.dump({"backend": backends.pop(), "shots": base, "merged_from": [os.path.relpath(d, REPO) for d in a.plans],
               "circuits": all_meta}, open(os.path.join(a.outdir, "plan.json"), "w"), indent=1)
    print(f"merged {len(all_meta)} circuits from {len(a.plans)} plans into one job of {len(job_circ)} circuits x {base} shots "
          f"({len(job_circ) * base} shots in total) -> {a.outdir}")


def cmd_run(a):
    plan = json.load(open(os.path.join(a.plan, "plan.json")))
    with open(os.path.join(a.plan, "circuits.qpy"), "rb") as f:
        circuits = qpy.load(f)
    backend = get_backend(a.backend or plan["backend"])
    sampler = (a.backend or plan["backend"]).startswith("ibm:")

    sel = list(range(len(circuits))) if not a.only else [i for i, c in enumerate(circuits) if any(s in c.name for s in a.only)]
    by_name = {m["circuit_name"]: m for m in plan["circuits"]}
    per = [a.shots or ("#" not in circuits[i].name and by_name.get(circuits[i].name, {}).get("shots")) or plan["shots"]
           for i in sel]
    shots = per if len(set(per)) > 1 else per[0]
    batch = [circuits[i] for i in sel]
    check = None
    if (is_mqss(backend) or is_piastq(backend)) and not a.no_check:
        # bit-order check: X on the first of three measured qubits must read '001' in Qiskit's order (c2 c1 c0). The Bell test
        # cannot show a reversed order (00 and 11 read the same both ways); a reversed order would scramble every analysis.
        qc = QuantumCircuit(3, 3); qc.x(0); qc.measure(range(3), range(3))
        check = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=1)
        check.name = "check|bitorder"
        batch = batch + [check]
        shots = (per + [per[0]]) if isinstance(shots, list) else shots
    job, res, wall = _submit(backend, batch, shots, sampler,
                             context={"plan": os.path.relpath(a.plan, REPO), "selection": [c.name for c in batch]})
    out = {"backend": a.backend or plan["backend"], "shots": shots, "wall_seconds": wall,
           "job_id": str(getattr(job, "job_id", lambda: "")()), **_usage_fields(job, res), "counts": {}}
    for k, i in enumerate(sel):
        out["counts"][circuits[i].name] = _extract_counts(res, k, sampler)
    out["counts"] = _aggregate_replicas(out["counts"])
    if check is not None:
        cc = _extract_counts(res, len(sel), sampler)
        top = max(cc, key=cc.get) if cc else None
        out["bitorder_check"] = {"counts": cc, "expected": "001", "ok": top == "001"}
    if sampler or is_mqss(backend) or is_piastq(backend):
        out["calibration"] = calibration_snapshot(backend, [circuits[i] for i in sel if "#" not in circuits[i].name
                                                            or circuits[i].name.endswith("#1")])
    path = os.path.join(a.plan, f"counts_{int(time.time())}.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print(f"ran {len(sel)} circuits ({sum(per)} shots in total) in {wall:.1f} s wall time -> {path}")
    if check is not None:
        bc = out["bitorder_check"]
        print(f"[{'piastq' if is_piastq(backend) else 'lrz'}] bit-order check: {bc['counts']} -> {'OK' if bc['ok'] else 'FAILED: the counts are not in Qiskit bit order'}")
        if not bc["ok"]:
            sys.exit(3)                                         # stops the campaign before further jobs are spent


def _probs_from_counts(counts, m):
    p = np.zeros(1 << m)
    for key, c in counts.items():
        p[int(key.replace(" ", ""), 2)] += c
    return p / p.sum()


def _physical_qubits(c):
    """Physical qubits a transpiled circuit acts on (including routing), ignoring barriers and delays."""
    used = set()
    for ins in c.data:
        if ins.operation.name not in ("barrier", "delay"):
            used.update(c.find_bit(q).index for q in ins.qubits)
    return len(used)


def cmd_analyze(a):
    plan = json.load(open(os.path.join(a.plan, "plan.json")))
    data = json.load(open(a.counts))
    phys = {}
    try:
        with open(os.path.join(a.plan, "circuits.qpy"), "rb") as f:
            for c in qpy.load(f):
                phys.setdefault(c.name.split("#")[0], _physical_qubits(c))
    except Exception as e:
        print("physical qubit counts unavailable:", e)
    rows = []
    for meta in plan["circuits"]:
        name = meta["circuit_name"]
        if name not in data["counts"]:
            continue
        bundle = resolve_bundle(meta["bundle"])
        inst = Instance(bundle); m = inst.m
        off, lz, mo = load_hubo(os.path.join(bundle, "hubo_sparsified.json"))
        if inst.active is not None:
            off, lz, mo = restrict_hubo(off, lz, mo, inst.active)
        energy = hubo_energy_table(m, off, lz, mo)
        cost = inst.cost_table(); ref, _ = inst.reference()
        nz = np.ones(1 << m, bool); nz[0] = False
        opt = nz & (np.abs(cost - ref) <= 1e-6 * (1 + abs(ref))); near = nz & (cost <= 1.01 * ref)
        hw = _probs_from_counts(data["counts"][name], m)
        n_shots = int(sum(data["counts"][name].values()))
        ideal = ideal_distribution(meta, m, energy)
        w = np.array([bin(x).count("1") for x in range(1 << m)])
        def finish(p):
            if meta["variant"] in DICKE_VARIANTS:
                ks = meta["shells"]; out = np.zeros_like(p); kept = 0.0
                for k in ks:
                    mk = w == k; s = p[mk].sum(); kept += s
                    if s > 0:
                        # Dicke-R: equal weight per shell; Dicke with proportional weights would use binomial weights
                        out[mk] = p[mk] / s / len(ks)
                return out, kept
            return p, 1.0
        hw_p, hw_kept = finish(hw); id_p, id_kept = finish(ideal)
        unif_opt, unif_near = opt.sum() / nz.sum(), near.sum() / nz.sum()
        # --- three different success probabilities, which must not be confused ---------------------------------
        #  reweighted : (1/r) sum_k p_k over the admissible classes; the Dicke-C-equivalent distribution (hw_p_near)
        #  accepted   : near-optimal shots INSIDE the admissible classes / all shots; what one execution of the
        #               filtered procedure yields (cannot exceed the kept fraction)
        #  unfiltered : near-optimal shots in ALL classes / all shots; the product-state circuit without the filter
        # For plain QAOA there is no filter and the three coincide.
        dicke = meta["variant"] in DICKE_VARIANTS
        ks = [int(k) for k in meta["shells"]] if dicke else []
        in_cls = np.isin(w, ks) if dicke else np.ones(1 << m, bool)
        cnt = np.rint(hw * n_shots)
        classes, var = [], 0.0
        for k in ks:
            mk = w == k
            N_k, S_k, O_k = int(cnt[mk].sum()), int(cnt[mk & near].sum()), int(cnt[mk & opt].sum())
            classes.append({"k": k, "size": int(mk.sum()), "near_in_class": int((mk & near).sum()),
                            "opt_in_class": int((mk & opt).sum()), "shots": N_k, "near_shots": S_k, "opt_shots": O_k})
            if N_k > 0:
                pk = S_k / N_k; var += pk * (1 - pk) / N_k
            else:
                var = float("nan")
        if dicke:      # stratified estimator: equal weight 1/r per class, binomial variance within each class
            se_rew = float(np.sqrt(var) / len(ks)) if ks else float("nan")
            # the start itself: equal class weights, uniform inside each class (Dicke-C at p = 0)
            start_near = float(np.mean([c["near_in_class"] / c["size"] for c in classes])) if classes else float("nan")
            start_opt = float(np.mean([c["opt_in_class"] / c["size"] for c in classes])) if classes else float("nan")
        else:
            pq = float(hw[near].sum()); se_rew = float(np.sqrt(pq * (1 - pq) / n_shots))
            start_near, start_opt = float(near.sum() / (1 << m)), float(opt.sum() / (1 << m))   # |+>^m, all 2^m strings
        row = {"circuit": name, "variant": meta["variant"], "p": meta["p"], "two_qubit_gates": meta["two_qubit_gates"],
               "hw_p_opt": float(hw_p[opt].sum()), "ideal_p_opt": float(id_p[opt].sum()),
               "hw_p_near": float(hw_p[near].sum()), "ideal_p_near": float(id_p[near].sum()),
               "hw_opt_over_uniform": float(hw_p[opt].sum() / unif_opt), "ideal_opt_over_uniform": float(id_p[opt].sum() / unif_opt),
               "hw_near_over_uniform": float(hw_p[near].sum() / unif_near),
               "kept_fraction_hw": hw_kept, "kept_fraction_ideal": id_kept,
               "tvd_raw": float(0.5 * np.abs(hw - ideal).sum()),
               # what a perfect device would show with the same number of shots (median of 20 multinomial draws)
               "tvd_shot_noise": float(np.median([0.5 * np.abs(np.random.default_rng(s_).multinomial(n_shots, ideal / ideal.sum()) / n_shots - ideal).sum()
                                                  for s_ in range(20)])),
               "hellinger_fidelity_raw": float(np.sum(np.sqrt(hw * ideal)) ** 2),
               # Hellinger fidelity a perfect device would reach with the same number of shots (median of 20 draws):
               # the finite-shot ceiling against which the raw fidelity has to be read
               "hellinger_fidelity_shot_noise": float(np.median([np.sum(np.sqrt(np.random.default_rng(s_).multinomial(n_shots, ideal / ideal.sum()) / n_shots * ideal)) ** 2
                                                                 for s_ in range(20)])),
               "logical_qubits": int(m), "physical_qubits": phys.get(name),
               "shots": n_shots, "hw_p_near_se": se_rew,
               "hw_p_near_accepted": float(hw[near & in_cls].sum()), "ideal_p_near_accepted": float(ideal[near & in_cls].sum()),
               "hw_p_opt_accepted": float(hw[opt & in_cls].sum()),
               "hw_p_near_unfiltered": float(hw[near].sum()), "ideal_p_near_unfiltered": float(ideal[near].sum()),
               "hw_p_opt_unfiltered": float(hw[opt].sum()),
               "near_shots_accepted": int(cnt[near & in_cls].sum()), "near_shots_unfiltered": int(cnt[near].sum()),
               "uniform_p_near": float(unif_near), "uniform_p_opt": float(unif_opt),
               "start_p_near": start_near, "start_p_opt": start_opt,
               "admissible_classes": ks, "classes": classes}
        rows.append(row)
        print(f"  {name:50s} P(opt) hw {row['hw_p_opt']:.4f} / ideal {row['ideal_p_opt']:.4f} "
              f"({row['hw_opt_over_uniform']:.1f}x / {row['ideal_opt_over_uniform']:.1f}x uniform), "
              f"kept {hw_kept:.2f}/{id_kept:.2f}, TVD {row['tvd_raw']:.3f} (shot noise alone {row['tvd_shot_noise']:.3f})")
        print(f"  {'':50s} P(<=1%) reweighted {row['hw_p_near']:.4f} +- {se_rew:.4f} | accepted per shot "
              f"{row['hw_p_near_accepted']:.4f} | unfiltered {row['hw_p_near_unfiltered']:.4f} | start {start_near:.4f} | "
              f"uniform {unif_near:.4f}")
    out = a.counts.replace(".json", "_analysis.json")
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank"); r.add_argument("bundles", nargs="+"); r.add_argument("--backend", default="fake")
    r.add_argument("--p", nargs="+", type=int, default=[1, 2]); r.add_argument("--seeds", type=int, default=4)
    r.add_argument("--outdir", default=os.path.join(ROOT, "data", "hardware"))
    pl = sub.add_parser("plan"); pl.add_argument("--angles", required=True); pl.add_argument("--backend", default="fake")
    pl.add_argument("--instances", nargs="*", default=None); pl.add_argument("--variants", nargs="+", default=["qaoa", "dicke_cert"])
    pl.add_argument("--p", nargs="+", type=int, default=[1, 2]); pl.add_argument("--uniform", action="store_true")
    pl.add_argument("--shots", type=int, default=4000); pl.add_argument("--seeds", type=int, default=8)
    pl.add_argument("--outdir", required=True)
    pr = sub.add_parser("probe"); pr.add_argument("--backend", required=True)
    pr.add_argument("--outdir", default=os.path.join(ROOT, "data", "hardware"))
    ru = sub.add_parser("run"); ru.add_argument("--plan", required=True); ru.add_argument("--backend", default=None)
    ru.add_argument("--no-check", action="store_true", help="MQSS: leave out the bit-order check circuit")
    ru.add_argument("--shots", type=int, default=None); ru.add_argument("--only", nargs="*", default=None,
                                                                         help="substrings of circuit names to run (subset)")
    an = sub.add_parser("analyze"); an.add_argument("--plan", required=True); an.add_argument("--counts", required=True)
    fe = sub.add_parser("fetch"); fe.add_argument("--plan", required=True); fe.add_argument("--job", required=True)
    me = sub.add_parser("merge"); me.add_argument("--plans", nargs="+", required=True); me.add_argument("--outdir", required=True)
    a = ap.parse_args()
    {"rank": cmd_rank, "plan": cmd_plan, "probe": cmd_probe, "run": cmd_run, "analyze": cmd_analyze, "fetch": cmd_fetch,
     "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
