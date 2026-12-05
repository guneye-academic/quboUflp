"""Plain QAOA on every model within the qubit cap, exported by `QuboUflp qaoa-export` to data/qaoa_models/<instance>/<model>.json.

Each file holds one model as a generic polynomial (offset + sum_t c_t prod_l lit_l, literal = 2*var + negated, over all of
its qubits: facility, auxiliary or assignment variables), its decoding map and the instance data. The runner
  * builds the energy table over all 2^N basis states (N <= the cap, 22 in the paper),
  * decodes every basis state to the cost it stands for: facility models by their facility bits (nearest-open rule; the
    all-closed string is infeasible), assignment QUBOs by the full rule of the C# decoder (every customer assigned to
    exactly one open facility; cost = fixed costs of the open facilities + the assignment costs),
  * runs plain QAOA (uniform start, RX mixer) with the angle optimization of quantum/qaoa_hubo.py (Nelder-Mead on the exact
    expectation, random restarts, INTERP from p-1; the mixer is applied in blocks of qubits, see mixer_x), and
  * reports, per model and p: P(opt), P(feasible), P(within 1%), the expected cost of feasible samples, the best of
    --shots samples, and the same quantities under uniform sampling of all 2^N states (the baseline every number is read
    against).
Check column: energy_min_ratio = min over all states of the energy / reference. It is 1 for every model with provably
sufficient penalties (QA1, QA3, H, H-R, the quadratized models); at most 1 for the lower truncated models and at least 1
for the upper ones (the truncation sandwich); QA2's 0.5 OPT weight carries no guarantee, and a value below 1 then means
that the model's minimizer is infeasible.

Usage (from the repository root):
    python quantum/qaoa_models.py [--root data/qaoa_models] [--include REGEX] [--p 1 2] [--restarts 8] [--shots 2000]
        [--seed 1] [--max-qubits 22] [--out data/qaoa_models_runs.csv] [--resume]
--include selects instance directories by a regular expression on their name; --resume skips (instance, model, p) rows
already in --out. Models are run in order of increasing qubit count.
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMNS = ["instance", "model", "paper", "k", "p", "qubits", "terms", "degree", "reference", "reference_kind",
           "energy_min_ratio", "expectation_ratio", "p_opt", "p_feasible", "feasible_expectation_ratio", "p_within_1pct",
           "best_sampled_gap", "shots", "restarts", "opt_seconds", "p_opt_uniform", "p_feasible_uniform",
           "p_within_1pct_uniform", "uniform_feasible_expectation_ratio"]


def mixer_x(psi, beta, N, block=5):
    """exp(-i beta sum_j X_j), i.e. RX(2 beta) on every qubit. The mixer is a product of identical one-qubit rotations, so a
    block of b qubits is their Kronecker product: one (2^b x 2^b) matrix product on the state reshaped to (2^b, rest)
    transforms the leading b bits, and the transpose rotates them to the end so that the next block leads. The blocks cover
    all N bits, so the bit order returns to the original. Identical to the per-qubit product of quantum/qaoa_hubo.py up to
    rounding (1e-15), and about five times faster at 20-22 qubits, where the per-qubit passes are bound by memory traffic."""
    c, s_ = np.cos(beta), -1j * np.sin(beta)
    u = np.array([[c, s_], [s_, c]])
    x, done = psi, 0
    while done < N:
        b = min(block, N - done)
        U = u
        for _ in range(b - 1):
            U = np.kron(U, u)
        x = (U @ x.reshape(1 << b, -1)).T.reshape(-1)
        done += b
    return x


def probabilities(N, energy, angles):
    """Plain QAOA from |+>^N: alternating phase layers exp(-i gamma E) (diagonal) and RX mixers."""
    p = len(angles) // 2
    psi = np.full(1 << N, 1 / np.sqrt(1 << N), dtype=complex)
    for l in range(p):
        psi = mixer_x(psi * np.exp(-1j * angles[l] * energy), angles[p + l], N)
    return np.abs(psi) ** 2


def optimize(N, energy, p, restarts, rng, prev=None):
    """The angle optimization of quantum/qaoa_hubo.optimize, unchanged: Nelder-Mead on the exact expectation from INTERP
    (the (p-1)-layer angles interpolated) and `restarts` random starts, gamma in [0, 2 pi / max|E|], beta in [0, pi/2]."""
    scale = 1.0 / max(1e-9, np.abs(energy[np.isfinite(energy)]).max())
    def objective(a):
        return float(probabilities(N, energy, a) @ energy)
    best, best_val = None, float("inf")
    starts = []
    if prev is not None:
        g, b = prev[:p - 1], prev[p - 1:]
        gi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), g) if p > 1 else g
        bi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), b) if p > 1 else b
        starts.append(np.concatenate([gi, bi]))
    for _ in range(restarts):
        starts.append(np.concatenate([rng.uniform(0, 2 * np.pi * scale, p), rng.uniform(0, np.pi / 2, p)]))
    for s0 in starts:
        r = minimize(objective, s0, method="Nelder-Mead", options={"maxiter": 400 * p, "xatol": 1e-4, "fatol": 1e-7})
        if r.fun < best_val:
            best, best_val = r.x, r.fun
    return best, best_val


def bit(idx, var):
    return ((idx >> var) & 1).astype(bool)


def energy_table(doc, idx):
    E = np.full(len(idx), float(doc["offset"]))
    for coef, lits in doc["terms"]:
        on = np.ones(len(idx), dtype=bool)
        for lit in lits:
            b = bit(idx, lit >> 1)
            on &= ~b if (lit & 1) else b
        E += coef * on
    return E


def cost_table(doc, idx):
    """(feasible, cost) of every basis state, decoded as the C# decoders do."""
    f = np.asarray(doc["f"], dtype=float)
    c = np.asarray(doc["c"], dtype=float)
    n, m = c.shape
    fv = doc["facility_var"]
    facs = [j for j in range(m) if fv[j] >= 0]
    L = len(facs)
    if L > 20:
        raise ValueError(f"{L} facility qubits: cost table too large")
    # open-set pattern of every state (bit k = facility facs[k] open), and F / fixed cost of every pattern
    pattern = np.zeros(len(idx), dtype=np.int64)
    for k, j in enumerate(facs):
        pattern |= bit(idx, fv[j]).astype(np.int64) << k
    P = 1 << L
    fixed = np.zeros(P)
    minc = np.full((P, n), np.inf)
    for k, j in enumerate(facs):              # patterns with highest bit k = pattern without it + facility facs[k]
        lo, hi = 1 << k, 2 << k
        fixed[lo:hi] = fixed[0:lo] + f[j]
        minc[lo:hi] = np.minimum(minc[0:lo], c[:, j])
    if doc.get("assign_var") is None:
        Fp = fixed + minc.sum(axis=1)
        Fp[0] = np.inf
        feasible = pattern != 0
        return feasible, np.where(feasible, Fp[pattern], np.inf)
    # assignment QUBO: every customer assigned exactly once, only to open facilities
    av = doc["assign_var"]
    feasible = np.ones(len(idx), dtype=bool)
    assign_cost = np.zeros(len(idx))
    for i in range(n):
        count = np.zeros(len(idx), dtype=np.int8)
        for j in range(m):
            if av[i][j] < 0:
                continue
            x = bit(idx, av[i][j])
            count += x
            assign_cost += c[i, j] * x
            if fv[j] >= 0:
                feasible &= ~(x & ~bit(idx, fv[j]))
            else:
                feasible &= ~x
        feasible &= count == 1
    return feasible, np.where(feasible, fixed[pattern] + assign_cost, np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "qaoa_models"))
    ap.add_argument("--include", default=".*", help="regular expression on the instance directory names")
    ap.add_argument("--models", nargs="*", default=None, help="model file names (without .json); default: all")
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-qubits", type=int, default=22)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "qaoa_models_runs.csv"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    jobs = []
    for d in sorted(os.listdir(a.root)):
        if not re.search(a.include, d) or not os.path.isdir(os.path.join(a.root, d)):
            continue
        for fn in sorted(os.listdir(os.path.join(a.root, d))):
            if not fn.endswith(".json") or (a.models and fn[:-5] not in a.models):
                continue
            path = os.path.join(a.root, d, fn)
            with open(path) as fh:
                head = json.load(fh)
            if head["num_vars"] <= a.max_qubits:
                jobs.append((head["num_vars"], d, fn[:-5], path))
    jobs.sort()
    done = set()
    if a.resume and os.path.exists(a.out):
        with open(a.out) as fh:
            for r in csv.DictReader(fh):
                done.add((r["instance"], r["model"], int(r["p"])))
    new = not os.path.exists(a.out)
    out = open(a.out, "a", newline="")
    w = csv.writer(out)
    if new:
        w.writerow(COLUMNS)
    rng = np.random.default_rng(a.seed)
    print(f"[qaoa-models] {len(jobs)} models, p = {a.p}, {a.restarts} restarts, {a.shots} shots")
    for qubits, inst, model, path in jobs:
        if all((inst, model, p) in done for p in a.p):
            continue
        with open(path) as fh:
            doc = json.load(fh)
        N = doc["num_vars"]
        idx = np.arange(1 << N, dtype=np.int64)
        E = energy_table(doc, idx)
        feasible, cost = cost_table(doc, idx)
        ref = float(doc["reference"])
        tol = 1e-6 * (1 + abs(ref))
        opt = feasible & (np.abs(cost - ref) <= tol)
        near = feasible & (cost <= ref * 1.01 + tol)
        e_min = float(E.min() / ref)
        u_feas = float(feasible.mean())
        u_feas_exp = float(cost[feasible].mean() / ref) if feasible.any() else float("nan")
        deg = max((len(l) for _, l in doc["terms"]), default=0)
        print(f"  {inst} {model} ({doc['paper']}): {N} qubits, {len(doc['terms'])} terms, degree {deg}; min E/ref = {e_min:.6f}; "
              f"uniform P(opt) {opt.mean():.2e}, P(feasible) {u_feas:.3f}")
        prev = None
        for p in a.p:
            t0 = time.perf_counter()
            angles, val = optimize(N, E, p, a.restarts, rng, prev)
            secs = time.perf_counter() - t0
            prev = angles
            if (inst, model, p) in done:
                continue
            pr = probabilities(N, E, angles)
            p_feas = float(pr[feasible].sum())
            feas_exp = float((pr[feasible] @ cost[feasible]) / p_feas / ref) if p_feas > 0 else float("nan")
            draws = rng.choice(len(pr), size=a.shots, p=pr / pr.sum())
            good = draws[feasible[draws]]
            best_gap = float((cost[good].min() - ref) / ref) if len(good) else float("nan")
            row = [inst, model, doc["paper"], doc.get("k") or "", p, N, len(doc["terms"]), deg, ref, doc["reference_kind"],
                   e_min, float(val / ref), float(pr[opt].sum()), p_feas, feas_exp, float(pr[near].sum()), best_gap,
                   a.shots, a.restarts, secs, float(opt.mean()), u_feas, float(near.mean()), u_feas_exp]
            w.writerow(row)
            out.flush()
            print(f"    p={p}: P(opt) {pr[opt].sum():.4f} ({pr[opt].sum() / max(opt.mean(), 1e-300):.1f}x uniform), "
                  f"P(feasible) {p_feas:.3f}, P(<=1%) {pr[near].sum():.3f}, feasible <F>/ref {feas_exp:.4f}, "
                  f"best-of-{a.shots} gap {best_gap:+.4%} ({secs:.1f}s)")
    out.close()
    print(f"[qaoa-models] wrote {a.out}")


if __name__ == "__main__":
    main()
