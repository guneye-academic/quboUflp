"""QAOA and warm-start QAOA (Qiskit statevector) on the assignment-free HUBO models of an exported instance.

The phase separator applies, for every monomial coef * prod_{j in S}(1 - y_j), the phase exp(-i gamma coef) on the
basis states in which all qubits of S are 0 (X-conjugated multi-controlled phase), and for every linear term -f_j z_j
the phase gate P(-gamma f_j) on qubit j. The circuit is built in Qiskit; the angle optimization uses an exact numpy
simulation of the same circuit (diagonal phase layers, one- and two-qubit mixers), validated against the Qiskit
statevector (--validate).
Warm-start modes (--warm-modes, any subset; plain QAOA with H start and RX mixer always runs):
  dual     product state from the dual-guided y0 of the C# export, Egger's warm-start mixer
           RY(theta_j) RZ(-2 beta) RY(-theta_j), theta_j = 2 asin(sqrt(c_j)), c_j clipped to [eps, 1-eps];
  samples  product state from the marginals of --samples-n classical local optima of F(y) (FLIP/SWAP descent from
           random starts), Egger's warm-start mixer; the classical search cost is reported alongside;
  dicke    equal superposition of all open sets with k in K facilities, K = {k_LP - w, ..., k_LP + w} with
           k_LP = ceil((LP - sum_i c_i^(1)) / mean f) from the strong LP relaxation (scipy HiGHS) and w = --dicke-width,
           capped by the valid bound k <= (UB - sum_i c_i^(1)) / min f; mixed by the cardinality-preserving XY ring
           mixer exp(-i beta (XX+YY)/2) on neighbouring qubit pairs (even pairs, then odd pairs and the wrap-around).
           This estimate assumes that service costs are small against fixed costs (true on the gap classes).
  dicke_lp     the same with k = ceil(sum_j y_j^LP), the LP relaxation's own number of open facilities.
  dicke_range  all shells from ceil(sum_j y_j^LP) up to the 'dicke' estimate (or the reverse), each widened by w:
               robust when one of the two estimates is right, at the price of a weaker initial state.
  dicke_cert   Dicke-C: equal-weight shells over the LP-certified set K_cert = {k : LB_k <= UB}, where LB_k is the
               value of the (reduced) strong relaxation with sum_j y_j = k. Every optimal cardinality of the reduced
               instance lies in K_cert, so the start cannot exclude the optimum; LB_k is convex in k, so K_cert is an
               interval. UB is the best upper bound in the bundle.
  lp       WS-LP: Egger's warm start from the primal y of the (reduced) strong relaxation.
  dicke_range_eq  the same shells, each given equal total weight instead of weight proportional to its size; since
               the XY mixer conserves the weight of every shell, this bounds P(opt) from below by 1/|K| times the
               within-shell success instead of binom(m,k*)/sum_k binom(m,k).
Every row reports the initial-state (p = 0) P(opt), P(<=1%) and <F>/ref of its variant, so that the quality of the
warm start and the improvement QAOA makes on it are separated.
Angles are optimized on the exact expectation <F> (statevector), with random restarts and INTERP from p-1.
Metrics per (model, variant, p): expectation ratio, P(opt), P(y != 0), expected cost of feasible samples, and the best
of --shots samples drawn from the final distribution, decoded by the nearest-open rule (zero string discarded).

Usage (from the repository root, Qiskit environment active):
    python quantum/qaoa_hubo.py data/export/cap71 [data/export/cap72 ...] [--models full sparsified] [--p 1 2 3]
        [--warm-modes dual dicke samples] [--restarts 8] [--shots 2000] [--seed 1] [--max-qubits 20] [--resources]
Writes data/qaoa_runs.csv (appends one row per model/variant/p).
"""
import argparse
import json
import csv
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Statevector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Instance, hubo_energy_table, load_hubo, restrict_hubo  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def phase_layer(qc, m, linear_z, monos, gamma):
    for j in range(m):
        if linear_z[j] != 0:
            qc.p(gamma * linear_z[j], j)           # a z_j = a - a y_j  ->  exp(-i gamma a z_j) = e^{-i gamma a} exp(+i gamma a y_j); a = -f_j
    for coef, S in monos:
        if coef == 0:
            continue
        qc.x(S)
        if len(S) == 1:
            qc.p(-gamma * coef, S[0])
        else:
            qc.mcp(-gamma * coef, S[:-1], S[-1])
        qc.x(S)


def ring_pairs(m):
    """Neighbour pairs of the XY ring mixer: even pairs, then odd pairs including the wrap-around (m-1, 0)."""
    even = [(j, j + 1) for j in range(0, m - 1, 2)]
    odd = [(j, j + 1) for j in range(1, m - 1, 2)]
    if m > 2:
        odd.append((m - 1, 0))
    return even + odd


def circuit(m, linear_z, monos, angles, warm_c=None, mixer="x", prepare=True):
    """QAOA circuit. mixer: "x" (H start, RX mixer), "warm" (RY start, Egger mixer), "xy" (no state preparation is
    added here: the Dicke start is supplied as an initial statevector, see qiskit_state)."""
    p = len(angles) // 2
    gam, bet = angles[:p], angles[p:]
    qc = QuantumCircuit(m)
    theta = 2 * np.arcsin(np.sqrt(warm_c)) if warm_c is not None else None
    if prepare and mixer == "x":
        qc.h(range(m))
    elif prepare and mixer == "warm":
        for j in range(m):
            qc.ry(theta[j], j)
    for l in range(p):
        phase_layer(qc, m, linear_z, monos, gam[l])
        if mixer == "x":
            qc.rx(2 * bet[l], range(m))
        elif mixer == "warm":
            for j in range(m):
                qc.ry(-theta[j], j)
                qc.rz(-2 * bet[l], j)
                qc.ry(theta[j], j)
        else:
            for a, b in ring_pairs(m):
                qc.append(XXPlusYYGate(2 * bet[l]), [a, b])
    return qc


def qiskit_state(m, linear_z, monos, angles, mode):
    """Final Qiskit statevector of a variant (used only for the --validate fidelity check)."""
    if mode["mixer"] == "xy":
        return Statevector(mode["init"]).evolve(circuit(m, linear_z, monos, angles, None, "xy", prepare=False)).data
    return Statevector(circuit(m, linear_z, monos, angles, mode.get("warm_c"), mode["mixer"])).data


# ----------------------------------------------------------------------------- fast exact simulation (numpy)
def _apply_1q(psi, U, j, m):
    """Apply the 2x2 unitary U to qubit j of the state vector psi (Qiskit little-endian: qubit j is bit j)."""
    t = psi.reshape([2] * m)
    axis = m - 1 - j
    t = np.tensordot(U, t, axes=([1], [axis]))      # new axis 0 is the qubit
    t = np.moveaxis(t, 0, axis)
    return t.reshape(-1)


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(phi):
    return np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])


def _apply_2q(psi, U, a, b, m):
    """Apply the 4x4 unitary U (basis |q_b q_a> = 00, 01, 10, 11 with q_a the low bit) to qubits a, b."""
    t = psi.reshape([2] * m)
    ax_a, ax_b = m - 1 - a, m - 1 - b
    t = np.moveaxis(t, [ax_b, ax_a], [0, 1]).reshape(4, -1)
    t = (U @ t).reshape([2, 2] + [2] * (m - 2))
    t = np.moveaxis(t, [0, 1], [ax_b, ax_a])
    return t.reshape(-1)


def _xy(beta):
    """exp(-i beta (XX+YY)/2): rotation by beta inside span{|01>, |10>}, identity on |00>, |11>."""
    c, s_ = np.cos(beta), np.sin(beta)
    return np.array([[1, 0, 0, 0], [0, c, -1j * s_, 0], [0, -1j * s_, c, 0], [0, 0, 0, 1]], dtype=complex)


def product_state(m, pv):
    """Amplitudes of the product state with P(qubit j = 1) = pv[j]."""
    psi = np.ones(1, dtype=complex)
    for j in reversed(range(m)):                     # kron order: qubit m-1 is the most significant bit
        psi = np.kron(psi, np.array([np.sqrt(1 - pv[j]), np.sqrt(pv[j])], dtype=complex))
    return psi


def dicke_state(m, ks, equal_shells=False):
    """Superposition of all basis states whose Hamming weight lies in ks. By default every such string gets the same
    amplitude, so shell k carries weight proportional to binom(m, k); with equal_shells=True every shell carries the
    same total weight 1/|ks| (amplitude 1/sqrt(|ks| binom(m, k)) per string). The phase separator is diagonal and the
    XY mixer preserves Hamming weight, so the weight of each shell is conserved through the whole circuit and bounds
    the probability of any solution in it."""
    w = np.array([bin(s_).count("1") for s_ in range(1 << m)])
    amp = np.zeros(1 << m, dtype=complex)
    for k in ks:
        mask = w == k
        cnt = int(mask.sum())
        if cnt:
            amp[mask] = 1.0 / np.sqrt(cnt) if equal_shells else 1.0   # per-shell weight 1 (equal) or cnt (proportional)
    return amp / np.linalg.norm(amp)


def simulate(m, energy, angles, mode):
    """Exact QAOA state for a variant: phase layers are diagonal (multiply by exp(-i gamma E)); mixers are products of
    one- or two-qubit gates. Identical to the Qiskit circuit up to a global phase (checked with --validate)."""
    p = len(angles) // 2
    gam, bet = angles[:p], angles[p:]
    psi = mode["init"].copy()
    theta = mode.get("theta")
    for l in range(p):
        psi = psi * np.exp(-1j * gam[l] * energy)
        if mode["mixer"] == "x":
            U = np.array([[np.cos(bet[l]), -1j * np.sin(bet[l])], [-1j * np.sin(bet[l]), np.cos(bet[l])]])
            for j in range(m):
                psi = _apply_1q(psi, U, j, m)
        elif mode["mixer"] == "warm":
            for j in range(m):
                U = _ry(theta[j]) @ _rz(-2 * bet[l]) @ _ry(-theta[j])
                psi = _apply_1q(psi, U, j, m)
        else:
            U = _xy(bet[l])
            for a_, b_ in ring_pairs(m):
                psi = _apply_2q(psi, U, a_, b_, m)
    return psi


def probabilities(m, energy, angles, mode):
    return np.abs(simulate(m, energy, angles, mode)) ** 2


def optimize(m, energy, p, mode, restarts, rng, prev=None):
    scale = 1.0 / max(1e-9, np.abs(energy[np.isfinite(energy)]).max())   # gamma ~ 2 pi / max|E| keeps the phases O(1)
    def objective(a):
        pr = probabilities(m, energy, a, mode)
        return float(pr @ energy)
    best, best_val = None, float("inf")
    starts = []
    if prev is not None:                               # INTERP from the (p-1)-layer solution
        g, b = prev[:p - 1], prev[p - 1:]
        gi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), g) if p > 1 else g
        bi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), b) if p > 1 else b
        starts.append(np.concatenate([gi, bi]))
    for _ in range(restarts):
        starts.append(np.concatenate([rng.uniform(0, 2 * np.pi * scale, p), rng.uniform(0, np.pi / 2, p)]))
    for s in starts:
        r = minimize(objective, s, method="Nelder-Mead", options={"maxiter": 400 * p, "xatol": 1e-4, "fatol": 1e-7})
        if r.fun < best_val:
            best, best_val = r.x, r.fun
    return best, best_val


def resources(m, linear_z, monos, mode):
    qc = circuit(m, linear_z, monos, np.array([0.3, 0.2]), mode.get("warm_c"), mode["mixer"], prepare=mode["mixer"] != "xy")
    t = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=1)
    two = sum(1 for ins in t.data if ins.operation.num_qubits == 2)
    return t.num_qubits, two, t.depth()


# ----------------------------------------------------------------------------- classical inputs of the warm starts
def lp_relaxation(inst, k=None):
    """Strong LP relaxation (scipy HiGHS) over the instance's allowed pairs (all pairs if none are given), optionally
    with the cardinality constraint sum_j y_j = k. Returns (value, y); value = +inf if infeasible."""
    n, m = inst.n, inst.m
    pairs = [(i, j) for i in range(n) for j in (inst.allowed[i] if getattr(inst, "allowed", None) else range(m))]
    N = m + len(pairs)
    a_eq = lil_matrix((n + (1 if k is not None else 0), N)); a_ub = lil_matrix((len(pairs), N))
    for p_, (i, j) in enumerate(pairs):
        a_eq[i, m + p_] = 1
        a_ub[p_, m + p_] = 1
        a_ub[p_, j] = -1
    b_eq = np.ones(n + (1 if k is not None else 0))
    if k is not None:
        a_eq[n, :m] = 1
        b_eq[n] = k
    r = linprog(np.concatenate([inst.f, [inst.c[i, j] for i, j in pairs]]), A_ub=a_ub.tocsr(), b_ub=np.zeros(len(pairs)),
                A_eq=a_eq.tocsr(), b_eq=b_eq, bounds=(0, 1), method="highs")
    if r.status != 0:
        return float("inf"), None
    return float(r.fun), r.x[:m]


def certified_shells(inst):
    """K_cert = {k : LB_k <= UB}: no optimal solution of the (reduced) instance has a cardinality outside it.
    Returns (shells, {k: LB_k})."""
    lbs = {k: lp_relaxation(inst, k)[0] for k in range(1, inst.m + 1)}
    tol = 1e-9 * (1 + abs(inst.ub))
    ks = [k for k, v in lbs.items() if v <= inst.ub + tol]
    return ks, lbs


def dicke_shells(inst, lp_value, width, lp_y=None, mode="dicke"):
    base = inst.c.min(axis=1).sum()                                   # sum_i c_i^(1)
    k_fix = int(np.ceil((lp_value - base) / inst.f.mean() - 1e-9))   # fixed-cost share (mean over the circuit's facilities)
    # valid: k f_min + base <= OPT <= UB; void when some fixed cost is zero (then only k <= m)
    k_max = inst.m if inst.f.min() <= 0 else min(inst.m, int(np.floor((inst.ub - base) / inst.f.min() + 1e-9)))
    if mode == "dicke":
        lo = hi = k_fix
    else:
        k_sum = int(np.ceil(float(np.sum(lp_y)) - 1e-9))             # the LP's own number of open facilities
        if mode == "dicke_lp":
            lo = hi = k_sum
        else:                                                         # dicke_range
            lo, hi = min(k_fix, k_sum), max(k_fix, k_sum)
    ks = [k for k in range(lo - width, hi + width + 1) if 1 <= k <= min(k_max, inst.m)]
    return ks or [max(1, min(lo, inst.m))]


def local_search_marginals(inst, count, rng):
    """Marginals of `count` classical local optima of F(y) (FLIP then SWAP first-improvement descent)."""
    sols, evals = [], 0
    for _ in range(count):
        y = (rng.random(inst.m) < 0.15 + 0.5 * rng.random()).astype(int)
        if not y.any():
            y[rng.integers(inst.m)] = 1
        cur = inst.cost(y); evals += 1
        improved = True
        while improved:
            improved = False
            for j in rng.permutation(inst.m):
                y[j] ^= 1; v = inst.cost(y); evals += 1
                if v < cur - 1e-9:
                    cur = v; improved = True; break
                y[j] ^= 1
            if improved:
                continue
            for a_ in rng.permutation(np.flatnonzero(y)):
                for b_ in rng.permutation(np.flatnonzero(1 - y)):
                    y[a_], y[b_] = 0, 1; v = inst.cost(y); evals += 1
                    if v < cur - 1e-9:
                        cur = v; improved = True; break
                    y[a_], y[b_] = 1, 0
                if improved:
                    break
        sols.append((y.copy(), cur))
    return np.mean([y for y, _ in sols], axis=0), min(c for _, c in sols), evals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--models", nargs="+", default=["full", "sparsified"], help="hubo_<model>.json files to run")
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--warm", action="store_true", help="shorthand for --warm-modes dual (kept for older command lines)")
    ap.add_argument("--warm-modes", nargs="*", default=None, choices=["dual", "samples", "lp", "dicke", "dicke_lp", "dicke_range", "dicke_range_eq", "dicke_cert"],
                    help="warm-start variants run in addition to plain QAOA")
    ap.add_argument("--no-plain", action="store_true", help="skip plain QAOA (e.g. when only new warm starts are studied)")
    ap.add_argument("--samples-n", type=int, default=20, help="local optima used by the 'samples' warm start")
    ap.add_argument("--dicke-width", type=int, default=0, help="Dicke shells k_LP - w .. k_LP + w")
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-qubits", type=int, default=20)
    ap.add_argument("--eps", type=float, default=0.25, help="warm-start clipping of y0 to [eps, 1-eps] (Egger et al.)")
    ap.add_argument("--resources", action="store_true", help="also transpile one layer to {cx,u} and report 2q count/depth")
    ap.add_argument("--validate", action="store_true", help="check the numpy simulation against the Qiskit circuit at the optimized angles")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "qaoa_runs.csv"))
    ap.add_argument("--angles-out", default=None, help="append the optimized angles (one JSON object per line) to this file, for hardware runs")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    modes = list(a.warm_modes) if a.warm_modes is not None else (["dual"] if a.warm else [])
    lp_cache = {}
    new = not os.path.exists(a.out)
    out = open(a.out, "a", newline="")
    w = csv.writer(out)
    if new:
        w.writerow(["instance", "model", "variant", "p", "qubits", "monomials", "degree", "reference", "reference_kind",
                    "expectation_ratio", "p_opt", "p_nonzero", "feasible_expectation_ratio", "best_sampled_cost",
                    "best_sampled_gap", "shots", "restarts", "opt_seconds", "cx_one_layer", "depth_one_layer",
                    "p_opt_uniform", "p_opt_over_uniform", "uniform_expectation_ratio", "uniform_best_of_shots_gap",
                    "ub_gap", "p_better_than_ub", "p_within_1pct", "p_within_1pct_uniform",
                    "init_p_opt", "init_p_within_1pct", "init_expectation_ratio", "warm_info", "warm_classical_evals"])
    for b in a.bundles:
        inst = Instance(b)
        if inst.m > a.max_qubits:
            print(f"{inst.name}: m={inst.m} > --max-qubits {a.max_qubits}, skipped")
            continue
        ref, ref_kind = inst.reference()
        cost = inst.cost_table()                                   # true F(s), inf at s=0
        # Baselines that every QAOA number is read against: uniform sampling over the 2^m - 1 nonzero strings,
        # and the dual ascent's own primal solution y_ub (which WS-QAOA must beat to count).
        nz = np.ones(len(cost), dtype=bool); nz[0] = False
        opt_mask = nz & (np.abs(cost - ref) <= 1e-6 * (1 + abs(ref)))
        p_opt_uniform = float(opt_mask.sum() / nz.sum())
        uniform_ratio = float(cost[nz].mean() / ref)
        ub_cost = inst.cost(inst.y_ub)
        ub_gap = (ub_cost - ref) / ref
        better_mask = nz & (cost < ub_cost - 1e-6 * (1 + abs(ub_cost)))
        near_mask = nz & (cost <= ref * 1.01)          # on the gap classes: the optimal number of open facilities
        p_near_uniform = float(near_mask.sum() / nz.sum())
        uni_draws = rng.integers(1, len(cost), size=a.shots)
        uniform_best_gap = float((cost[uni_draws].min() - ref) / ref)
        print(f"  {inst.name}: m={inst.m}, ref={ref:.1f} ({ref_kind}); uniform P(opt)={p_opt_uniform:.2e}, "
              f"uniform <F>/ref={uniform_ratio:.4f}, uniform best-of-{a.shots} gap={uniform_best_gap:+.4%}; y_ub gap={ub_gap:+.4%}")
        for model in a.models:
            path = os.path.join(b, f"hubo_{model}.json")
            if not os.path.exists(path):
                print(f"{inst.name}: {path} missing, skipped")
                continue
            offset, linear_z, monos = load_hubo(path)
            if inst.active is not None:                     # configuration B: circuit on the surviving facilities only
                offset, linear_z, monos = restrict_hubo(offset, linear_z, monos, inst.active)
            energy = hubo_energy_table(inst.m, offset, linear_z, monos)
            deg = max((len(S) for _, S in monos), default=1)
            variants = [] if a.no_plain else [("qaoa", {"mixer": "x", "init": np.full(1 << inst.m, 1 / np.sqrt(1 << inst.m), dtype=complex), "info": "", "evals": 0})]
            for wm in modes:
                if wm == "dual":
                    c_ = np.clip(inst.y0, a.eps, 1 - a.eps)
                    variants.append(("ws_dual", {"mixer": "warm", "warm_c": c_, "theta": 2 * np.arcsin(np.sqrt(c_)),
                                                 "init": product_state(inst.m, c_), "info": "y0 from dual prices", "evals": 0}))
                elif wm == "samples":
                    marg, best_ls, evals = local_search_marginals(inst, a.samples_n, rng)
                    c_ = np.clip(marg, a.eps, 1 - a.eps)
                    variants.append(("ws_samples", {"mixer": "warm", "warm_c": c_, "theta": 2 * np.arcsin(np.sqrt(c_)),
                                                    "init": product_state(inst.m, c_),
                                                    "info": f"marginals of {a.samples_n} local optima, best gap {(best_ls - ref) / ref:+.4%}",
                                                    "evals": evals}))
                elif wm == "lp":
                    if lp_cache.get(inst.name) is None:
                        lp_cache[inst.name] = lp_relaxation(inst)
                    c_ = np.clip(lp_cache[inst.name][1], a.eps, 1 - a.eps)
                    variants.append(("ws_lp", {"mixer": "warm", "warm_c": c_, "theta": 2 * np.arcsin(np.sqrt(c_)),
                                               "init": product_state(inst.m, c_), "info": "y of the strong relaxation", "evals": 0}))
                elif wm == "dicke_cert":
                    ks, lbs = certified_shells(inst)
                    variants.append(("dicke_cert", {"mixer": "xy", "shells": [int(k) for k in ks],
                                                    "init": dicke_state(inst.m, ks, equal_shells=True),
                                                    "info": f"K_cert={ks} (UB={inst.ub:.1f}; LB_k " +
                                                            ", ".join(f"{k}:{v:.0f}" for k, v in lbs.items() if np.isfinite(v)) + ")",
                                                    "evals": 0}))
                elif wm in ("dicke", "dicke_lp", "dicke_range", "dicke_range_eq"):
                    if lp_cache.get(inst.name) is None:
                        lp_cache[inst.name] = lp_relaxation(inst)
                    lp_val, lp_y = lp_cache[inst.name]
                    ks = dicke_shells(inst, lp_val, a.dicke_width, lp_y, "dicke_range" if wm == "dicke_range_eq" else wm)
                    vname_d = {"dicke": "dicke_xy", "dicke_lp": "dicke_lp", "dicke_range": "dicke_range", "dicke_range_eq": "dicke_range_eq"}[wm]
                    variants.append((vname_d, {"mixer": "xy", "shells": [int(k) for k in ks], "init": dicke_state(inst.m, ks, equal_shells=(wm == "dicke_range_eq")),
                                               "info": f"k in {ks} (LP={lp_val:.1f}, sum y_LP={float(np.sum(lp_y)):.2f})", "evals": 0}))
            for vname, mode in variants:
                init_pr = np.abs(mode["init"]) ** 2
                init_p_opt = float(init_pr[opt_mask].sum())
                init_p_near = float(init_pr[near_mask].sum())
                init_ratio = float((init_pr[nz] @ cost[nz]) / init_pr[nz].sum() / ref) if init_pr[nz].sum() > 0 else float("nan")
                print(f"  {inst.name} {model} {vname}: initial state P(opt)={init_p_opt:.2e} ({init_p_opt / p_opt_uniform:.1f}x uniform) "
                      f"P(<=1%)={init_p_near:.4f} <F>/ref={init_ratio:.3f}  {mode['info']}")
                prev = None
                cx, depth = ("", "")
                if a.resources:
                    _, cx, depth = resources(inst.m, linear_z, monos, mode)
                for p in a.p:
                    t0 = time.perf_counter()
                    angles, val = optimize(inst.m, energy, p, mode, a.restarts, rng, prev)
                    secs = time.perf_counter() - t0
                    prev = angles
                    pr = probabilities(inst.m, energy, angles, mode)
                    if a.validate and p == a.p[0]:
                        sv = qiskit_state(inst.m, linear_z, monos, angles, mode)
                        fid = abs(np.vdot(sv, simulate(inst.m, energy, angles, mode))) ** 2
                        print(f"  {inst.name} {model} {vname}: Qiskit circuit vs numpy simulation fidelity {fid:.12f}")
                    nonzero = np.ones_like(pr, dtype=bool); nonzero[0] = False
                    p_nonzero = float(pr[nonzero].sum())
                    is_opt = nonzero & (np.abs(cost - ref) <= 1e-6 * (1 + abs(ref)))
                    p_opt = float(pr[is_opt].sum())
                    feas_ratio = float((pr[nonzero] @ cost[nonzero]) / p_nonzero / ref) if p_nonzero > 0 else float("nan")
                    exp_ratio = float(val / ref)
                    draws = rng.choice(len(pr), size=a.shots, p=pr / pr.sum())
                    draws = draws[draws != 0]
                    best = float(cost[draws].min()) if len(draws) else float("inf")
                    if a.angles_out:
                        rec = {"bundle": os.path.abspath(b), "instance": inst.name, "model": model, "variant": vname, "p": p,
                               "angles": [float(x) for x in angles], "expectation": float(val), "p_opt": p_opt,
                               "shells": mode.get("shells"), "warm_c": [float(x) for x in mode["warm_c"]] if "warm_c" in mode else None}
                        with open(a.angles_out, "a") as fa:
                            fa.write(json.dumps(rec) + "\n")
                    p_better = float(pr[better_mask].sum())
                    p_near = float(pr[near_mask].sum())
                    w.writerow([inst.name, model, vname, p, inst.m, len(monos), deg, ref, ref_kind,
                                exp_ratio, p_opt, p_nonzero, feas_ratio, best, (best - ref) / ref, a.shots, a.restarts, secs, cx, depth,
                                p_opt_uniform, p_opt / p_opt_uniform if p_opt_uniform > 0 else float("nan"), uniform_ratio,
                                uniform_best_gap, ub_gap, p_better, p_near, p_near_uniform,
                                init_p_opt, init_p_near, init_ratio, mode["info"], mode["evals"]])
                    out.flush()
                    print(f"  {inst.name} {model:<11} {vname:<14} p={p}: <F>/ref={exp_ratio:.4f} P(opt)={p_opt:.4f} "
                          f"({p_opt / p_opt_uniform if p_opt_uniform > 0 else float('nan'):.1f}x uniform) P(<=1%)={p_near:.3f} "
                          f"(uniform {p_near_uniform:.3f}) P(<y_ub)={p_better:.3f} "
                          f"best-of-{a.shots} gap={(best - ref) / ref:+.4%} ({secs:.1f}s)")
    out.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
