"""Deployability of the QAOA circuits on IQM and IBM hardware: routed two-qubit gate counts, depths and an estimated
success probability, and the largest instances that pass a fidelity threshold. For information only; nothing here
feeds the manuscript directly.

Backends (transpiled with Qiskit, optimization level 3, best of --seeds layouts):
  iqm  54-qubit square lattice with CZ gates (the IQM Radiance layout; hardware_runner.get_backend("fake"))
  ibm  IBM Heron r2 'Fez' model (156 qubits, heavy-hex, CZ) from qiskit_ibm_runtime.fake_provider if installed,
       otherwise a generic heavy-hex lattice (distance 9, 193 qubits) with CZ gates
Estimated success probability (ESP), the probability that no gate fails:
  ESP = (1 - eps2)^N2 * (1 - eps1)^N1
with N2 / N1 the routed two-/one-qubit gate counts and eps2 / eps1 per-gate error rates (assumptions, adjustable by
command-line options; defaults are typical published medians: IQM 0.5% / 0.1%, IBM Heron 0.3% / 0.03%).
An instance counts as deployable at depth p when ESP >= --esp-min (default 0.1).

Run from the repository root, e.g.
  python scripts/gate_counts_compare.py --patterns _m12_ _m16_ cap --p 1 2
Writes data/gate_counts_compare.csv and prints, per backend and depth, the deployable share per family and the
largest deployable instances.
"""
import argparse, csv, glob, json, os, re, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "quantum"))
from qiskit import transpile                                   # noqa: E402
from common import Instance, load_hubo, restrict_hubo          # noqa: E402
import hardware_runner as H                                    # noqa: E402


def ibm_backend():
    try:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        return FakeFez(), "IBM Fez (Heron r2, 156 q, heavy-hex)"
    except Exception:
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.transpiler import CouplingMap
        cm = CouplingMap.from_heavy_hex(9)
        return (GenericBackendV2(num_qubits=cm.size(), coupling_map=cm, basis_gates=["cz", "rz", "sx", "x"], seed=1),
                "generic heavy-hex (d=9, 193 q)")


def counts(t):
    n2 = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
    n1 = sum(1 for ins in t.data if ins.operation.num_qubits == 1 and ins.operation.name not in ("measure", "barrier", "delay"))
    return n2, n1


def family(name):
    m = re.match(r"(cap\d\d|gap[ABC]|unif|ga\d+[abc]|\d+Gap[ABC])", name)
    f = m.group(1) if m else name
    if f.startswith("cap"):
        return {"cap7": "ORLIB-16", "cap1": "ORLIB-25" if f[:5] == "cap10" else "ORLIB-50"}.get(f[:4], f)
    size = re.search(r"_m(\d+)", name)                 # generated instances: keep the size apart (m=12 vs m=16)
    return f"{f}-m{size.group(1)}" if size else f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", nargs="+", default=["_m12_", "_m16_", "cap"], help="substrings of bundle folder names")
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2], help="QAOA depths")
    ap.add_argument("--variants", nargs="+", default=["qaoa", "dicke_cert"])
    ap.add_argument("--backends", nargs="+", default=["iqm", "ibm"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eps2-iqm", type=float, default=0.005); ap.add_argument("--eps1-iqm", type=float, default=0.001)
    ap.add_argument("--eps2-ibm", type=float, default=0.003); ap.add_argument("--eps1-ibm", type=float, default=0.0003)
    ap.add_argument("--esp-min", type=float, default=0.1)
    ap.add_argument("--max-logical-2q", type=int, default=20000, help="skip routing above this logical count (not deployable)")
    ap.add_argument("--export", default=os.path.join(ROOT, "data", "export"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gate_counts_compare.csv"))
    a = ap.parse_args()

    bundles = sorted(d for d in glob.glob(os.path.join(a.export, "*"))
                     if any(pt in os.path.basename(d) for pt in a.patterns) and os.path.exists(os.path.join(d, "hubo_sparsified.json")))
    if not bundles:
        sys.exit("no matching bundles with hubo_sparsified.json")
    backs = {}
    if "iqm" in a.backends:
        backs["iqm"] = (H.get_backend("fake"), "IQM Radiance layout (54 q, square lattice)", a.eps2_iqm, a.eps1_iqm)
    if "ibm" in a.backends:
        b, label = ibm_backend(); backs["ibm"] = (b, label, a.eps2_ibm, a.eps1_ibm)
    for k, v in backs.items():
        print(f"backend {k}: {v[1]}; eps2={v[2]}, eps1={v[3]}")
    rows = []
    for bd in bundles:
        inst = Instance(bd)
        meta = json.load(open(os.path.join(bd, "instance.json")))
        red = (meta.get("reduction") or {}).get("mode", "?") if isinstance(meta.get("reduction"), dict) else "?"
        off, lz, mo = load_hubo(os.path.join(bd, "hubo_sparsified.json"))
        if inst.active is not None:
            off, lz, mo = restrict_hubo(off, lz, mo, inst.active)
        m = inst.m; deg = max((len(S) for _, S in mo), default=1)
        for p in a.p:
            for v in a.variants:
                rec = {"variant": v, "angles": [0.3] * p + [0.2] * p, "shells": [max(1, m // 3)]}
                qc = H.build_circuit(rec, m, lz, mo).remove_final_measurements(inplace=False)
                lt = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=1)
                l2, _ = counts(lt)
                for bk, (backend, label, e2, e1) in backs.items():
                    if l2 > a.max_logical_2q or m > backend.num_qubits:
                        n2 = n1 = depth = None; esp = 0.0
                    else:
                        best = None
                        for s in range(a.seeds):
                            t = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=s)
                            c2, c1 = counts(t); cand = (c2, c1, t.depth())
                            best = cand if best is None or cand[0] < best[0] else best
                        n2, n1, depth = best
                        esp = (1 - e2) ** n2 * (1 - e1) ** n1
                    rows.append({"instance": os.path.basename(bd), "family": family(os.path.basename(bd)), "reduction": red,
                                 "qubits": m, "monomials": len(mo), "degree": deg, "p": p, "variant": v, "backend": bk,
                                 "logical_2q": l2, "routed_2q": n2, "routed_1q": n1, "routed_depth": depth,
                                 "esp": round(esp, 6), "deployable": int(esp >= a.esp_min)})
                    print(f"{os.path.basename(bd):24s} p={p} {v:10s} {bk}: m={m:2d} monos={len(mo):3d} 2q={n2} depth={depth} ESP={esp:.3g}", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {a.out}\n\nDeployable share (ESP >= {a.esp_min}) per family, and the largest deployable instance:")
    for bk in backs:
        for p in a.p:
            for v in a.variants:
                rs = [r for r in rows if r["backend"] == bk and r["p"] == p and r["variant"] == v]
                fams = sorted({r["family"] for r in rs})
                share = ", ".join(f"{fm} {sum(r['deployable'] for r in rs if r['family'] == fm)}/{sum(1 for r in rs if r['family'] == fm)}" for fm in fams)
                ok = [r for r in rs if r["deployable"]]
                big = max(ok, key=lambda r: (r["qubits"], r["monomials"]), default=None)
                bigtxt = (f"largest: {big['instance']} ({big['qubits']} q, {big['monomials']} monomials, {big['routed_2q']} 2q, ESP {big['esp']:.2f})"
                          if big else "none deployable")
                print(f"  {bk} p={p} {v:10s}: {share}\n      {bigtxt}")


if __name__ == "__main__":
    main()
