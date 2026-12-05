"""First contact with PIAST-Q (PCSS Poznan) through Open QAPI. Needs the PCSS VPN and the token in _secrets/piastq.json.

    python quantum/piastq_check.py            devices and quota; submits nothing
    python quantum/piastq_check.py --test     and two test jobs of 100 shots each (Bell pair; bit-order check)
    python quantum/piastq_check.py --test --session   the same inside a reserved session on PIAST-Q
    python quantum/piastq_check.py --job ID   the server's full record of a job (status, error, result); submits nothing

The bit-order check prepares X on the first of three qubits, which must read '001' in Qiskit's order (c2 c1 c0); a Bell
pair cannot show a reversed order. Each job's wall time is recorded, for planning the campaign on a trapped-ion device.
Results are appended to data/hardware/piastq_check.json.
"""
import argparse
import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend_piastq as B                                       # noqa: E402

OUT = os.path.join(B.REPO, "data", "hardware", "piastq_check.json")


def job_record(c, job_id):
    """The server's full record of a job (the client library reports a failure only as 'Error')."""
    try:
        return c.client.get(f"/jobs/{job_id}", timeout=30).raise_for_status().json()
    except Exception as e:
        return {"error_fetching_record": f"{type(e).__name__}: {e}"}


def run_one(backend, qc, shots):
    from qiskit import transpile
    t = transpile(qc, backend, optimization_level=1, seed_transpiler=1)
    t0 = time.time()
    job = backend.run(t, shots=shots)
    print(f"[piastq] submitted job {job.job_id()} ({qc.name}, {shots} shots); waiting ...", flush=True)
    try:
        res = B.wait_result(job)
    except Exception as e:
        rec = job_record(backend.open_qapi, job.job_id())
        print(f"[piastq] job {job.job_id()} FAILED after {time.time() - t0:.0f} s: {type(e).__name__}: {e}")
        print("[piastq] server record:", json.dumps(rec, indent=1, default=str)[:4000])
        return {"circuit": qc.name, "job_id": str(job.job_id()), "shots": shots, "failed": True, "record": rec,
                "wall_seconds": round(time.time() - t0, 1), "transpiled_ops": {k: int(v) for k, v in t.count_ops().items()}}
    wall = time.time() - t0
    return {"circuit": qc.name, "job_id": str(job.job_id()), "shots": shots, "wall_seconds": round(wall, 1),
            "transpiled_ops": {k: int(v) for k, v in t.count_ops().items()}, "depth": t.depth(),
            "counts": dict(res.get_counts())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="run the two test jobs (--shots each, default 100)")
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--job", default=None, help="print the server's record of this job id and exit")
    ap.add_argument("--session", action="store_true", help="run the test jobs inside a session reserved on PIAST-Q")
    a = ap.parse_args()
    c = B.client()
    print("[piastq] connected to Open QAPI")
    if a.job:
        print(json.dumps(job_record(c, a.job), indent=1, default=str))
        return
    try:
        devices = c.list_device()
        print("[piastq] devices:", json.dumps(devices, indent=1, default=str)[:2000])
    except Exception as e:
        print(f"[piastq] device list not available: {e}")
    print("[piastq] quota:")
    try:
        c.get_my_usage(verbose=True)
        usage = c.get_my_usage(verbose=False)
    except Exception as e:
        print(f"[piastq] usage not available: {e}"); usage = None
    if not a.test:
        print("[piastq] no job submitted; add --test to run the Bell test and the bit-order check")
        return
    from qiskit import QuantumCircuit
    backend = c.piast_q_backend()
    bell = QuantumCircuit(2, 2, name="bell"); bell.h(0); bell.cx(0, 1); bell.measure([0, 1], [0, 1])
    order = QuantumCircuit(3, 3, name="bitorder"); order.x(0); order.measure(range(3), range(3))
    runs = []
    ctx = c.session(["PIAST-Q"], "QuboUflp check") if a.session else contextlib.nullcontext()
    with ctx as sess:
        if a.session:
            print(f"[piastq] session active: {json.dumps(sess, default=str)[:300]}")
        for qc in (bell, order):
            runs.append(run_one(backend, qc, a.shots))
            if runs[-1].get("failed"):
                break                                         # do not spend quota on a second job that fails the same way
    if runs[-1].get("failed"):
        print("[piastq] quota after the failed job:")
        try:
            c.get_my_usage(verbose=True)
        except Exception:
            pass
        log = json.load(open(OUT)) if os.path.exists(OUT) else []
        log.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "usage_before": usage})
        os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(log, open(OUT, "w"), indent=1, default=str)
        print(f"[piastq] stopped; the record is saved in {os.path.relpath(OUT, B.REPO)}")
        return
    b, o = runs
    p_bell = (b["counts"].get("00", 0) + b["counts"].get("11", 0)) / b["shots"]
    top = max(o["counts"], key=o["counts"].get)
    print(f"[piastq] Bell: {b['counts']} -> P(00 or 11) = {p_bell:.3f}; {b['wall_seconds']} s")
    print(f"[piastq] bit order: {o['counts']} -> {'OK' if top == '001' else 'NOT Qiskit order: tell Claude before any campaign'};"
          f" {o['wall_seconds']} s")
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "p_bell": p_bell, "bitorder_ok": top == "001",
             "usage_before": usage}
    try:
        entry["usage_after"] = c.get_my_usage(verbose=False)
    except Exception:
        pass
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    log = json.load(open(OUT)) if os.path.exists(OUT) else []
    log.append(entry)
    json.dump(log, open(OUT, "w"), indent=1, default=str)
    print(f"[piastq] saved to {os.path.relpath(OUT, B.REPO)}")


if __name__ == "__main__":
    main()
