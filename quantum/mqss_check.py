"""Check the access to the IQM devices at LRZ through the MQSS Qiskit adapter (pip install mqss-qiskit).

The token comes from the Munich Quantum Portal (https://portal.quantum.lrz.de) and is read, as by backend_lrz.py, from
<repos>/_secrets/iqm_quantum.json (or iqm.json; field "apikey" or "token", outside the repository), else from the
environment variable MQSS_TOKEN;
never from a file in the repository or from the command line:

    python quantum/mqss_check.py                             list the backends -> data/hardware/iqm_backends.json
    python quantum/mqss_check.py --bell <backend> [--shots 200] [--queued]

The Bell test transpiles locally and submits with no_modify=True, as the QAOA runs will, so that the circuit that runs is the
one whose qubits, two-qubit gates and depth are reported; where a backend does not accept local transpilation, the script
says so and lets the server transpile.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def describe(backend, online):
    d = {"name": backend.name, "online": backend.name in online}
    probes = {
        "num_qubits": lambda: backend.num_qubits,
        "operations": lambda: sorted(backend.operation_names),
        "coupling_edges": lambda: len(backend.coupling_map.get_edges()) if backend.coupling_map is not None else None,
        "couplings": lambda: sorted({tuple(sorted(e)) for e in backend.coupling_map.get_edges()}) if backend.coupling_map is not None else None,
        "pending_jobs": lambda: backend.num_pending_jobs,
        "max_circuits": lambda: backend.max_circuits,           # circuits one job may hold (None: no stated limit)
    }
    for key, fn in probes.items():
        try:
            d[key] = fn()
        except Exception as e:                      # a backend may not expose every property
            d[key] = f"n/a ({type(e).__name__})"
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bell", metavar="BACKEND", help="run a 2-qubit Bell test on this backend")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--queued", action="store_true", help="queue the job if the backend is offline")
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from backend_lrz import adapter as make_adapter          # the token from _secrets/iqm_quantum.json or MQSS_TOKEN
    adapter = make_adapter()

    online = {b.name for b in adapter.backends(online=True)}
    info = [describe(b, online) for b in adapter.backends()]
    for d in info:
        print(f"[mqss] {d['name']:<24} online {str(d['online']):5}  qubits {d['num_qubits']}  couplings {d['coupling_edges']}  "
              f"pending jobs {d['pending_jobs']}  max circuits per job {d['max_circuits']}\n       operations: {d['operations']}")
    out = ROOT / "data" / "hardware" / "iqm_backends.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"[mqss] wrote {out}")

    if not a.bell:
        return
    from qiskit import QuantumCircuit, transpile
    backend = adapter.get_backend(a.bell)
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.cx(0, 1); qc.measure([0, 1], [0, 1])
    try:
        tqc = transpile(qc, backend, optimization_level=3)
        local = True
        two_q = sum(1 for inst in tqc.data if inst.operation.num_qubits == 2)
        print(f"[bell] transpiled locally: depth {tqc.depth()}, two-qubit gates {two_q}, operations {dict(tqc.count_ops())}")
        print(f"[bell] layout: {tqc.layout.final_index_layout() if tqc.layout else 'n/a'}")
    except Exception as e:
        print(f"[bell] local transpilation not possible on {a.bell} ({type(e).__name__}: {e}); the server transpiles instead")
        tqc, local = qc, False
    job = backend.run(tqc, shots=a.shots, no_modify=local, queued=a.queued)
    print(f"[bell] submitted to {a.bell}; status {job.status()}; waiting for the result ...")
    result = job.result()
    counts = result.get_counts()
    p = (counts.get("00", 0) + counts.get("11", 0)) / a.shots
    print(f"[bell] counts {counts}; P(00 or 11) = {p:.3f} (ideal 1.000)")
    try:
        ts = result.to_dict()["timestamps"]
        print(f"[bell] submitted {ts.get('submitted')}, scheduled {ts.get('scheduled')}, completed {ts.get('completed')}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
