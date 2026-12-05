"""Hardware campaign orchestrator: one entry point for every step of the IBM / IQM runs, called from C#
(QuboUflp hardware <step>) or directly. Instances come from data/hardware/hardware_selection.csv.

Steps
  angles    optimize plain QAOA and Dicke-C angles (p = 1, 2) for the selected instances in exact simulation, with the
            Qiskit validation -> data/hardware/qaoa_selected.csv, data/hardware/angles_selected.jsonl
  devices   list the IBM backends this account can use
  dry       plan + run + analyze on the local fake backend (free end-to-end test) -> data/hardware/dry_p<p>
  probe     one tiny and one 12-qubit job on --backend: what a job costs, before anything else is spent
  plan      transpile the circuits for --backend -> data/hardware/<tag>/plan.json + circuits.qpy (no submission)
  run       submit the plan in data/hardware/<tag>; real hardware requires --confirm. IBM jobs are logged in
            data/hardware/ibm_jobs.json at submission
  fetch     download a finished IBM job (--job ID) into data/hardware/<tag>, e.g. after an interrupted wait
  analyze   metrics against the ideal distributions, from the newest counts file in data/hardware/<tag>
  status    what exists so far
  batch     several sub-plans (--part 'tag|p|shots|inst1,...', repeatable) planned, merged into ONE job with per-circuit
            shots, submitted (real hardware requires --confirm) and analyzed -> data/hardware/<tag>
  results   consolidated table of all hardware runs (pooled where consistent) -> data/hardware/hardware_results.csv,
            and the hardware tables of the paper (both devices) -> data/tables/tab-hw*.tex, tab-tinyA.tex, tab-tinyB.tex
  tiny      assignment QUBO vs the assignment-free models under the same QAOA on data/tiny/tinyA, tinyB (simulation)
            -> data/tiny/tiny_sim.csv, tiny_angles.jsonl
  refresh   re-analyze every hardware run with the current analysis (qubits, fidelities), both tiny comparisons, and
            rebuild the results table and the hardware tables of the paper (scripts/hardware_tables.py -> data/tables)
  tinyhw    tiny-instance comparison on hardware (--action validate | plan | run | analyze) -> data/tiny/<tag>
  calibration  fetch the newest day's EQE1 calibration from qclogin (SSH, login from _secrets/lrz_ssh.json; --date YYYYMMDD
            for another day) -> data/hardware/calibration
  piastq    PIAST-Q (PCSS, AQT trapped ions; VPN), one part per call: --part smoke | tiny | p1 | p2, 200 shots per circuit.
            smoke: an end-to-end test on cap102 at p = 1 (plain, Dicke-C, uniform, bit-order check) in data/hardware/piastq_smoke.
            tiny: the tiny comparison (data/tiny/tiny_piastq); p1: the 11 benchmark instances at p = 1 with the uniform
            baseline (data/hardware/piastq_p1); p2: the same instances at p = 2 (piastq_p2). Without --confirm the part is
            planned (calibration-aware layout) and its device time estimated; with --confirm it runs, in 200-shot jobs,
            stopping cleanly at --budget minutes of billed time; running the same command again continues where it stopped.
  iqm       the whole EQE1 (Euro-Q-Exa, LRZ) campaign in one step: fetch today's calibration, then the four jobs of the
            IBM campaign: iqm_p1 (p = 1, 11 instances, + uniform), iqm_p2 (p = 2, 8 instances), iqm_rerun (p = 1, 3
            instances, 8000 shots) and the tiny comparison (data/tiny/tiny_iqm). Each job is planned with the calibration
            (noise-aware layout), submitted with --confirm, and analyzed; a job whose counts exist is skipped, so the step
            resumes after an interruption without spending a job twice. Without --confirm it plans everything, submits nothing.

Examples
  python quantum/hardware_campaign.py angles
  python quantum/hardware_campaign.py dry
  python quantum/hardware_campaign.py plan --backend ibm:ibm_fez --p 1 --uniform --tag ibm_p1
  python quantum/hardware_campaign.py run --tag ibm_p1 --confirm
  python quantum/hardware_campaign.py analyze --tag ibm_p1
  python quantum/hardware_campaign.py iqm                    (plan the four EQE1 jobs; free)
  python quantum/hardware_campaign.py iqm --confirm          (fetch, plan, submit and analyze them: four jobs)
"""
import argparse, csv, glob, json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HW = os.path.join(ROOT, "data", "hardware")
SELECTION = os.path.join(HW, "hardware_selection.csv")
ANGLES = os.path.join(HW, "angles_selected.jsonl")
RUNNER = os.path.join(ROOT, "quantum", "hardware_runner.py")
FETCH = os.path.join(ROOT, "quantum", "fetch_calibration.py")
IQM_BACKEND = "module:quantum/backend_lrz.py"
# the instances of the IBM campaign (REPRODUCE.md, Section 5.2): phase 1, phase 2 and the 8,000-shot reruns
IQM_P1 = ["cap101", "cap102", "gapB_n12_m12_k3_s1052", "gapB_n12_m12_k3_s1057", "gapC_n12_m12_k3_s1039", "gapC_n12_m12_k3_s1015",
          "gapC_n16_m16_k3_s1005", "gapC_n16_m16_k3_s1002", "gapB_n16_m16_k3_s1052", "gapB_n16_m16_k3_s1023", "gapA_n32_m16_k3_s1004"]
IQM_P2 = ["cap101", "cap102", "gapB_n12_m12_k3_s1052", "gapB_n12_m12_k3_s1057", "gapC_n12_m12_k3_s1039", "gapC_n12_m12_k3_s1015",
          "gapB_n16_m16_k3_s1052", "gapB_n16_m16_k3_s1023"]
IQM_RERUN = ["gapC_n12_m12_k3_s1015", "gapB_n16_m16_k3_s1052", "gapB_n16_m16_k3_s1023"]
# (tag, p, shots, uniform baseline, instances): one job each (MQSS takes one shot count per job)
PIASTQ_BACKEND = "module:quantum/backend_piastq.py"
PIASTQ_SHOTS = 200
PIASTQ_PARTS = {"p1": ("piastq_p1", [1], True), "p2": ("piastq_p2", [2], False),       # tag, depth, uniform baseline
                "smoke": ("piastq_smoke", [1], True)}          # end-to-end test: cap102 only, in its own folder
IQM_JOBS = [("iqm_p1", [1], 2000, True, IQM_P1), ("iqm_p2", [2], 2000, False, IQM_P2), ("iqm_rerun", [1], 8000, False, IQM_RERUN)]


def selection():
    rows = [r for r in csv.DictReader(l for l in open(SELECTION) if not l.startswith("# ") and l.strip())]
    if not rows:
        sys.exit(f"no instances in {SELECTION}")
    return rows


def call(args):
    print("[hardware]", " ".join(os.path.relpath(x, ROOT) if os.path.isabs(x) else x for x in args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def newest_counts(plan_dir):
    files = sorted(glob.glob(os.path.join(plan_dir, "counts_*.json")), key=os.path.getmtime)
    files = [f for f in files if not f.endswith("_analysis.json")]
    if not files:
        sys.exit(f"no counts_*.json in {plan_dir}: run the plan first")
    return files[-1]


def hardware_angles(outdir, keep_degenerate=False):
    """Angle records for hardware plans. A Dicke-C record whose admissible set is a single class containing one
    configuration (k = 0 or k = m', i.e. the reduction has certified the optimal open set itself) is excluded: its
    circuit stays in that basis state, so on hardware it would only measure readout, not the algorithm."""
    import json
    from math import comb
    m_of = {r["instance"]: int(r["qubits"]) for r in selection()}
    kept, dropped = [], []
    for line in open(ANGLES):
        if not line.strip():
            continue
        r = json.loads(line)
        ks = r.get("shells") or []
        m = m_of.get(r["instance"])
        if (not keep_degenerate and r["variant"].startswith("dicke") and m is not None
                and sum(comb(m, k) for k in ks) == 1):
            dropped.append(f"{r['instance']}|{r['variant']}|p{r['p']} (K_adm={ks}, m'={m})")
            continue
        kept.append(line.strip())
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "angles_used.jsonl")
    open(path, "w").write("\n".join(kept) + "\n")
    for d in dropped:
        print(f"[hardware] excluded degenerate Dicke-C record (one-configuration class): {d}")
    return path


def has_counts(plan_dir):
    return any(not f.endswith("_analysis.json") for f in glob.glob(os.path.join(plan_dir, "counts_*.json")))


def iqm_campaign(a):
    """Fetch today's calibration, then plan / submit / analyze the four EQE1 jobs (see the docstring)."""
    backend = a.backend if a.backend.startswith("module:") else IQM_BACKEND
    if not a.no_fetch:
        call([FETCH])
    planned, submitted, skipped = [], [], []
    for tag, p, shots, uniform, insts in IQM_JOBS:
        pd = os.path.join(HW, tag)
        if has_counts(pd):
            skipped.append(tag); print(f"[iqm] {tag}: results exist, skipped"); continue
        sub = argparse.Namespace(p=p, variants=a.variants, shots=shots, uniform=uniform, instances=insts,
                                 keep_degenerate=a.keep_degenerate)
        call(plan_args(sub, backend, pd)); planned.append(tag)
        if a.confirm:
            call([RUNNER, "run", "--plan", pd]); submitted.append(tag)
            call([RUNNER, "analyze", "--plan", pd, "--counts", newest_counts(pd)])
    tiny_dir = os.path.join(ROOT, "data", "tiny", "tiny_iqm")
    tiny = [os.path.join(ROOT, "quantum", "tiny_hardware.py")]
    if has_counts(tiny_dir):
        skipped.append("tiny_iqm"); print("[iqm] tiny_iqm: results exist, skipped")
    else:
        call(tiny + ["plan", "--backend", backend, "--tag", "tiny_iqm", "--shots", "2000", "--uniform"]); planned.append("tiny_iqm")
        if a.confirm:
            call(tiny + ["run", "--backend", backend, "--tag", "tiny_iqm", "--shots", "2000", "--confirm"]); submitted.append("tiny_iqm")
            call(tiny + ["analyze", "--backend", backend, "--tag", "tiny_iqm", "--shots", "2000"])
    print(f"[iqm] planned {planned or 'nothing'}; submitted {submitted or 'nothing'}; skipped (done before) {skipped or 'nothing'}")
    if planned and not a.confirm:
        print(f"[iqm] nothing was submitted: add --confirm to submit the {len(planned)} planned job(s) "
              f"(one job each; the token allows 10)")


def piastq_estimate(plan_dir):
    """Billed minutes of a plan on PIAST-Q: about 1.66 s per 200-shot job plus (84.2 ms + 0.508 ms per RXX gate) per shot
    (measured 30 November 2026; gate time from the PCSS benchmark)."""
    plan = json.load(open(os.path.join(plan_dir, "plan.json")))
    tot = 0.0
    for c in plan["circuits"]:
        n = int(c.get("shots") or plan["shots"]); g = int(c.get("two_qubit_gates") or 0)
        tot += n * (0.0842 + 0.000508 * g) + -(-n // 200) * 1.66
    return len(plan["circuits"]), tot / 60


def piastq_campaign(a):
    """One part of the PIAST-Q campaign per call (see the docstring). The plan is made once and then reused, so that a
    continued run matches its progress file; delete the part's folder to plan it afresh."""
    a.part = a.part[-1] if isinstance(a.part, list) and a.part else a.part      # --part is shared with the batch step
    if a.part not in ("tiny", "p1", "p2", "smoke"):
        sys.exit("piastq: give --part smoke, tiny, p1 or p2")
    if a.part == "tiny":
        pd = os.path.join(ROOT, "data", "tiny", "tiny_piastq")
        tiny = [os.path.join(ROOT, "quantum", "tiny_hardware.py")]
        if not os.path.exists(os.path.join(pd, "plan.json")):
            call(tiny + ["plan", "--backend", PIASTQ_BACKEND, "--tag", "tiny_piastq", "--shots", str(PIASTQ_SHOTS), "--uniform"])
    else:
        tag, p, uniform = PIASTQ_PARTS[a.part]
        pd = os.path.join(HW, tag)
        if not os.path.exists(os.path.join(pd, "plan.json")):
            sub = argparse.Namespace(p=p, variants=a.variants, shots=PIASTQ_SHOTS, uniform=uniform,
                                     instances=["cap102"] if a.part == "smoke" else IQM_P1,
                                     keep_degenerate=a.keep_degenerate)
            call(plan_args(sub, PIASTQ_BACKEND, pd))
    n, minutes = piastq_estimate(pd)
    print(f"[piastq] part {a.part}: {n} circuits x {PIASTQ_SHOTS} shots, estimated device time {minutes:.1f} min "
          f"(budget for this call: {a.budget:.0f} min)")
    if has_counts(pd):
        print(f"[piastq] part {a.part} has results already: nothing to run"); return
    if a.collect_only:                              # reconnect to jobs submitted earlier, save their results, submit nothing
        os.environ["PIASTQ_COLLECT_ONLY"] = "1"
        if a.part == "tiny":
            call(tiny + ["run", "--backend", PIASTQ_BACKEND, "--tag", "tiny_piastq", "--shots", str(PIASTQ_SHOTS), "--confirm"])
        else:
            call([RUNNER, "run", "--plan", pd])
        return
    if not a.confirm:
        print("[piastq] planned only; add --confirm to run it"); return
    os.environ["PIASTQ_BUDGET_MIN"] = str(a.budget)
    if a.part == "tiny":
        call(tiny + ["run", "--backend", PIASTQ_BACKEND, "--tag", "tiny_piastq", "--shots", str(PIASTQ_SHOTS), "--confirm"])
        call(tiny + ["analyze", "--backend", PIASTQ_BACKEND, "--tag", "tiny_piastq", "--shots", str(PIASTQ_SHOTS)])
    else:
        call([RUNNER, "run", "--plan", pd])
        call([RUNNER, "analyze", "--plan", pd, "--counts", newest_counts(pd)])


def plan_args(a, backend, outdir):
    args = [RUNNER, "plan", "--angles", hardware_angles(outdir, a.keep_degenerate), "--backend", backend, "--p", *map(str, a.p),
            "--variants", *a.variants, "--shots", str(a.shots), "--outdir", outdir]
    if a.uniform:
        args.append("--uniform")
    if a.instances:
        args += ["--instances", *a.instances]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["angles", "devices", "dry", "probe", "plan", "run", "fetch", "analyze", "status", "batch", "results", "tiny", "refresh", "tinyhw", "lambdachart", "calibration", "iqm", "piastq"])
    ap.add_argument("--backend", default="fake", help="fake | ibm:<device> | module:<path.py>")
    ap.add_argument("--p", nargs="+", type=int, default=[1])
    ap.add_argument("--variants", nargs="+", default=["qaoa", "dicke_cert"])
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--uniform", action="store_true", help="add the Hadamard-only baseline (once per instance)")
    ap.add_argument("--instances", nargs="*", default=None, help="restrict to these instance names (e.g. phase 2)")
    ap.add_argument("--tag", default=None, help="folder under data/hardware for plan / run / analyze")
    ap.add_argument("--confirm", action="store_true", help="required to submit to real hardware")
    ap.add_argument("--job", default=None, help="IBM job id for the fetch step (see data/hardware/ibm_jobs.json)")
    ap.add_argument("--action", default=None, choices=["validate", "plan", "run", "analyze", "figure"],
                    help="tinyhw step: validate | plan | run | analyze | figure (quantum/tiny_hardware.py)")
    ap.add_argument("--part", action="append", default=[],
                    help="batch step: one sub-plan as 'tag|p|shots|inst1,inst2,...' (repeatable); all parts go into one job; "
                         "piastq step: smoke, tiny, p1 or p2")
    ap.add_argument("--date", default=None, help="calibration step: the day to fetch (YYYYMMDD) instead of the newest")
    ap.add_argument("--budget", type=float, default=25.0, help="piastq step: minutes of billed device time per call")
    ap.add_argument("--collect-only", action="store_true",
                    help="piastq step: collect the results of jobs submitted earlier for the part; submit nothing")
    ap.add_argument("--no-fetch", action="store_true", help="iqm step: use the calibration already in data/hardware/calibration")
    ap.add_argument("--keep-degenerate", action="store_true",
                    help="keep Dicke-C records whose admissible class is a single configuration (excluded by default)")
    a = ap.parse_args()

    if a.step == "angles":
        bundles = [os.path.join(ROOT, r["bundle"]) for r in selection()]
        missing = [b for b in bundles if not os.path.exists(os.path.join(b, "hubo_sparsified.json"))]
        if missing:
            sys.exit("missing bundles: " + ", ".join(missing))
        call([os.path.join(ROOT, "quantum", "qaoa_hubo.py"), *bundles, "--models", "sparsified", "--p", "1", "2",
              "--warm-modes", "dicke_cert", "--restarts", "8", "--validate",
              "--out", os.path.join(HW, "qaoa_selected.csv"), "--angles-out", ANGLES])
        return
    if a.step == "calibration":
        call([FETCH] + (["--date", a.date] if a.date else []))
        return
    if a.step == "piastq":
        piastq_campaign(a)
        return
    if a.step == "iqm":
        if not os.path.exists(ANGLES):
            sys.exit(f"{ANGLES} is missing: run the 'angles' step first")
        iqm_campaign(a)
        return
    if a.step == "lambdachart":
        call([os.path.join(ROOT, "scripts", "lambda_chart.py")])
        return
    if a.step == "tinyhw":
        if not a.action:
            sys.exit("tinyhw needs --action validate | plan | run | analyze")
        args = [os.path.join(ROOT, "quantum", "tiny_hardware.py"), a.action, "--backend", a.backend,
                "--tag", a.tag or "tiny_ibm", "--shots", str(a.shots)]
        if a.uniform:
            args.append("--uniform")
        if a.confirm:
            args.append("--confirm")
        call(args)
        return
    if a.step == "refresh":
        # re-analyze the newest counts of every hardware run (not dry runs) with the current analysis, then consolidate
        for pj in sorted(glob.glob(os.path.join(HW, "*", "plan.json"))):
            pd = os.path.dirname(pj)
            if os.path.basename(pd).startswith("dry") or not glob.glob(os.path.join(pd, "counts_*.json")):
                continue
            call([RUNNER, "analyze", "--plan", pd, "--counts", newest_counts(pd)])
        for tag in ("tiny_ibm", "tiny_iqm"):                    # the tiny comparisons of both devices
            if has_counts(os.path.join(ROOT, "data", "tiny", tag)):
                call([os.path.join(ROOT, "quantum", "tiny_hardware.py"), "analyze", "--tag", tag])
        call([os.path.join(ROOT, "scripts", "hardware_results.py")])
        call([os.path.join(ROOT, "scripts", "hardware_tables.py")])
        return
    if a.step == "results":
        call([os.path.join(ROOT, "scripts", "hardware_results.py")])
        call([os.path.join(ROOT, "scripts", "hardware_tables.py")])
        return
    if a.step == "tiny":
        call([os.path.join(ROOT, "quantum", "tiny_compare.py"), os.path.join(ROOT, "data", "tiny", "tinyA.json"),
              os.path.join(ROOT, "data", "tiny", "tinyB.json")])
        return
    if a.step == "devices":
        sys.path.insert(0, os.path.join(ROOT, "quantum"))
        from hardware_runner import ibm_service
        svc = ibm_service()
        for b in svc.backends():
            st = b.status()
            print(f"  {b.name:20s} {b.num_qubits:4d} qubits  pending jobs {st.pending_jobs:5d}  {'operational' if st.operational else 'down'}")
        return
    if a.step == "status":
        print("selection:", len(selection()), "instances;", "angles:", "present" if os.path.exists(ANGLES) else "missing")
        for d in sorted(glob.glob(os.path.join(HW, "*", "plan.json"))):
            pd = os.path.dirname(d)
            n = len([f for f in glob.glob(os.path.join(pd, "counts_*.json")) if not f.endswith("_analysis.json")])
            print(f"  {os.path.relpath(pd, ROOT):32s} plan present, {n} counts file(s)")
        return
    if a.step != "probe" and not os.path.exists(ANGLES):
        sys.exit(f"{ANGLES} is missing: run the 'angles' step first")

    if a.step == "dry":
        outdir = os.path.join(HW, a.tag or f"dry_p{''.join(map(str, a.p))}")
        call(plan_args(a, "fake", outdir))
        call([RUNNER, "run", "--plan", outdir])
        call([RUNNER, "analyze", "--plan", outdir, "--counts", newest_counts(outdir)])
    elif a.step == "probe":
        call([RUNNER, "probe", "--backend", a.backend, "--outdir", HW])
    elif a.step == "plan":
        if not a.tag:
            sys.exit("--tag is required for plan (folder under data/hardware)")
        call(plan_args(a, a.backend, os.path.join(HW, a.tag)))
        print(f"[hardware] plan written to data/hardware/{a.tag}; check the two-qubit counts above before 'run'")
    elif a.step == "run":
        if not a.tag:
            sys.exit("--tag is required for run")
        pd = os.path.join(HW, a.tag)
        if not os.path.exists(os.path.join(pd, "plan.json")):
            sys.exit(f"no plan in {pd}: run the 'plan' step first")
        import json
        backend = json.load(open(os.path.join(pd, "plan.json")))["backend"]
        if backend != "fake" and not a.confirm:
            sys.exit(f"plan '{a.tag}' targets real hardware ({backend}); add --confirm to submit it")
        call([RUNNER, "run", "--plan", pd])
    elif a.step == "batch":
        # plan every part, merge them into one plan (one IBM job, per-circuit shots), submit, analyze
        if not a.tag or not a.part:
            sys.exit("batch needs --tag (combined folder) and at least one --part 'tag|p|shots|inst1,inst2,...'")
        part_dirs = []
        for spec in a.part:
            fields = spec.split("|")
            if len(fields) != 4:
                sys.exit(f"bad --part '{spec}': expected 'tag|p|shots|inst1,inst2,...'")
            ptag, pp, ps, insts = fields
            sub = argparse.Namespace(p=[int(x) for x in pp.split(",")], variants=a.variants, shots=int(ps), uniform=False,
                                     instances=[x for x in insts.split(",") if x], keep_degenerate=a.keep_degenerate)
            d = os.path.join(HW, a.tag, ptag)
            call(plan_args(sub, a.backend, d))
            part_dirs.append(d)
        merged = os.path.join(HW, a.tag)
        call([RUNNER, "merge", "--plans", *part_dirs, "--outdir", merged])
        if a.backend != "fake" and not a.confirm:
            sys.exit(f"batch '{a.tag}' planned and merged; it targets real hardware ({a.backend}): add --confirm to submit")
        call([RUNNER, "run", "--plan", merged])
        call([RUNNER, "analyze", "--plan", merged, "--counts", newest_counts(merged)])
    elif a.step == "fetch":
        if not a.tag or not a.job:
            sys.exit("fetch needs --tag (plan folder) and --job (id from data/hardware/ibm_jobs.json)")
        call([RUNNER, "fetch", "--plan", os.path.join(HW, a.tag), "--job", a.job])
    elif a.step == "analyze":
        if not a.tag:
            sys.exit("--tag is required for analyze")
        pd = os.path.join(HW, a.tag)
        call([RUNNER, "analyze", "--plan", pd, "--counts", newest_counts(pd)])


if __name__ == "__main__":
    main()
