"""Tiny-instance comparison: the assignment QUBO against the assignment-free models under the same QAOA.

Instances: data/tiny/<name>.json (3x4 and 4x4, integrality gap still open after the strongest reduction).
Models (all decoded to the true UFLP cost; feasible = a valid open set and, for the assignment model, a valid assignment):
  assign_generic   assignment QUBO H_A, alpha_i = beta_i = sum f + sum c + 1 (generic bound)       nm+m qubits, X mixer
  assign_exact     H_A with the weights of Theorem 4.1 (alpha_i = c_i^(m)+d+1, beta_i = R_i+d+1)  nm+m qubits, X mixer
  assign_onehot    H_A, one-hot XY ring mixer per customer started in a W state (assignment
                   constraint preserved), X mixer on the facility qubits                         nm+m qubits
  hubo_full        F(y) on m qubits (no reduction), X mixer; also Dicke-C (XY ring, admissible classes)
  hubo_sparse      F^A on the m' facilities that survive the reduction, X mixer; also Dicke-C
  quad_full        quadratized model Q_P of eq. (12) on m + aux qubits (gadget E, P_i = sum_{k>=2} theta_ik + 1)
QAOA: exact state-vector simulation; each model's diagonal is normalized by its own range (so no model gets an angle
scale advantage); the same optimizer for every model: Nelder-Mead on the expected normalized energy, --restarts random
starts at p=1, then INTERP + random starts at p=2. Metrics on the measured distribution: P(feasible), P(opt),
P(within 1%), expected cost of feasible samples; uniform sampling over the same register as baseline.
Results are saved after every model, so an interrupted run keeps what it has.

Run:  python quantum/tiny_compare.py data/tiny/tinyA.json data/tiny/tinyB.json
Writes data/tiny/tiny_sim.csv and data/tiny/tiny_angles.jsonl (angles for the hardware runs).
"""
import argparse, itertools, json, os, sys, time
from math import comb
import numpy as np
from scipy.optimize import minimize, linprog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ------------------------------------------------------------------------------------------------ instance
class Inst:
    def __init__(self, path):
        d = json.load(open(path))
        self.name, self.n, self.m = d["name"], d["n"], d["m"]
        self.f = np.array(d["f"], float); self.c = np.array(d["c"], float); self.opt = float(d["opt"])
        self.order = [list(np.argsort(self.c[i], kind="stable")) for i in range(self.n)]
        self.cmax = self.c.max(1); self.cmin = self.c.min(1)
        self.ub1 = min(self.f[j] + self.c[:, j].sum() for j in range(self.m))

    def F(self, y):
        S = np.flatnonzero(y)
        return np.inf if len(S) == 0 else self.f[S].sum() + self.c[:, S].min(1).sum()


def bits(N):
    return ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1).astype(np.int8)


# ------------------------------------------------------------------------------------------------ reduction
def strong_lp(inst, allowed=None):
    n, m = inst.n, inst.m
    allowed = np.ones((n, m), bool) if allowed is None else allowed
    pairs = [(i, j) for i in range(n) for j in range(m) if allowed[i, j]]
    nv = len(pairs) + m
    cost = np.r_[[inst.c[i, j] for i, j in pairs], inst.f]
    Aeq = np.zeros((n, nv)); Aub = np.zeros((len(pairs), nv))
    for k, (i, j) in enumerate(pairs):
        Aeq[i, k] = 1; Aub[k, k] = 1; Aub[k, len(pairs) + j] = -1
    r = linprog(cost, A_ub=Aub, b_ub=np.zeros(len(pairs)), A_eq=Aeq, b_eq=np.ones(n), bounds=[(0, 1)] * nv, method="highs")
    return r.fun, r.eqlin.marginals


def reduce_lists(inst, ub):
    """Bound-free rule, then Koerkel's test with the LP dual of the reduced relaxation (configuration P)."""
    n, m = inst.n, inst.m
    D = (inst.c + inst.f[None, :]).min(1); keep = np.zeros((n, m), bool)
    for i in range(n):
        keep[i] = inst.c[i] < D[i]; keep[i, int(np.argmin(inst.c[i] + inst.f))] = True
    lb, v = strong_lp(inst, keep)
    s = inst.f - np.array([sum(max(v[i] - inst.c[i, j], 0) for i in range(n) if keep[i, j]) for j in range(m)])
    for i in range(n):
        for j in range(m):
            if keep[i, j] and v.sum() + s[j] + max(inst.c[i, j] - v[i], 0) > ub + 1e-9:
                keep[i, j] = False
    lists = [[j for j in inst.order[i] if keep[i, j]] for i in range(n)]
    return lists, lb


def admissible(inst, lists, active, ub):
    """K_adm = {k : LB_k <= UB} over the reduced relaxation (Proposition 5.4)."""
    n, m = inst.n, inst.m
    pairs = [(i, j) for i in range(n) for j in lists[i]]
    act = list(active); nv = len(pairs) + len(act)
    cost = np.r_[[inst.c[i, j] for i, j in pairs], inst.f[act]]
    K = []
    for k in range(1, len(act) + 1):
        Aeq = np.zeros((n + 1, nv)); Aub = np.zeros((len(pairs), nv)); beq = np.r_[np.ones(n), k]
        for t, (i, j) in enumerate(pairs):
            Aeq[i, t] = 1; Aub[t, t] = 1; Aub[t, len(pairs) + act.index(j)] = -1
        Aeq[n, len(pairs):] = 1
        r = linprog(cost, A_ub=Aub, b_ub=np.zeros(len(pairs)), A_eq=Aeq, b_eq=beq, bounds=[(0, 1)] * nv, method="highs")
        if r.status == 0 and r.fun <= ub + 1e-9:
            K.append(k)
    return K


# ------------------------------------------------------------------------------------------------ models
def model_assignment(inst, kind):
    n, m = inst.n, inst.m; nm = n * m; N = nm + m
    B = bits(N); X = B[:, :nm].reshape(-1, n, m).astype(np.int16); Y = B[:, nm:].astype(np.int16)
    if kind == "generic":
        P = inst.f.sum() + inst.c.sum() + 1; alpha = beta = np.full(n, P)
    else:
        d = max(0.0, (inst.ub1 - inst.cmax.sum()) / n)
        alpha = inst.cmax + d + 1; beta = (inst.cmax - inst.cmin) + d + 1
    t = X.sum(2); lnk = (X * (1 - Y[:, None, :])).sum(2)
    cost = Y @ inst.f + (X * inst.c[None]).sum((1, 2))
    E = cost + ((1 - t) ** 2) @ alpha + lnk @ beta
    feas = (t == 1).all(1) & (lnk == 0).all(1)
    return dict(N=N, E=E, feas=feas, cost=np.where(feas, cost, np.inf))


def facility_decode(inst, B, active):
    y = np.zeros((B.shape[0], inst.m), np.int8); y[:, active] = B[:, :len(active)]
    cost = np.array([inst.F(r) for r in y])
    return np.isfinite(cost), cost


def model_hubo(inst, lists=None):
    active = list(range(inst.m)) if lists is None else sorted({j for l in lists for j in l})
    N = len(active); B = bits(N)
    feas, cost = facility_decode(inst, B, active)
    if lists is None:
        E = np.where(feas, cost, inst.cmax.sum())                        # F_0: y=0 -> sum c_i^(m) (Lambda = 0 here)
    else:                                                                 # F^A: first open facility of the list, else c_i^(m)
        y = np.zeros((B.shape[0], inst.m), np.int8); y[:, active] = B
        E = y @ inst.f
        for i, l in enumerate(lists):
            g = np.full(B.shape[0], inst.cmax[i])
            for j in reversed(l):
                g = np.where(y[:, j] == 1, inst.c[i, j], g)
            E = E + g
    return dict(N=N, E=E.astype(float), feas=feas, cost=cost, active=active)


def model_quadratized(inst):
    """Q_P of eq. (12) for full lists, with one-sided AND gadgets E(u,v,w) = uv - uw - vw + w."""
    m, n = inst.m, inst.n
    terms = []                                          # per customer: (sigma, theta_1..theta_T)
    for i in range(n):
        cs = inst.c[i, inst.order[i]]
        th = list(np.diff(cs))                          # theta_k = c^(k+1) - c^(k), k = 1..m-1
        while th and th[-1] == 0:
            th.pop()
        terms.append((inst.order[i], th))
    aux = []                                            # (i, k) for k = 2..T-1
    for i, (_, th) in enumerate(terms):
        aux += [(i, k) for k in range(2, len(th))]
    N = m + len(aux); B = bits(N); y = B[:, :m].astype(np.int16); z = 1 - y
    widx = {a: m + t for t, a in enumerate(aux)}
    E = y @ inst.f
    for i, (sg, th) in enumerate(terms):
        T = len(th); E = E + inst.c[i, sg[0]]
        if T == 0:
            continue
        E = E + th[0] * z[:, sg[0]]
        if T == 2:
            E = E + th[1] * z[:, sg[0]] * z[:, sg[1]]
        elif T >= 3:
            w = lambda k: B[:, widx[(i, k)]].astype(np.int16)
            P = sum(th[1:]) + 1
            g = lambda u, v, ww: u * v - u * ww - v * ww + ww
            for k in range(2, T):
                E = E + th[k - 1] * w(k)
            E = E + th[T - 1] * w(T - 1) * z[:, sg[T - 1]]
            E = E + P * g(z[:, sg[0]], z[:, sg[1]], w(2))
            for k in range(3, T):
                E = E + P * g(w(k - 1), z[:, sg[k - 1]], w(k))
    feas, cost = facility_decode(inst, B, list(range(m)))
    return dict(N=N, E=E.astype(float), feas=feas, cost=cost)


# ------------------------------------------------------------------------------------------------ QAOA
def xy_pairs(N, group):
    ring = list(group); g = len(ring)
    edges = [(ring[k], ring[k + 1]) for k in range(0, g - 1, 2)] + [(ring[k], ring[k + 1]) for k in range(1, g - 1, 2)]
    if g > 2:
        edges.append((ring[-1], ring[0]))
    idx = np.arange(1 << N); out = []
    for a, b in edges:
        i01 = idx[(((idx >> a) & 1) == 0) & (((idx >> b) & 1) == 1)]
        out.append((i01, i01 ^ ((1 << a) | (1 << b))))
    return out


class Circuit:
    """Diagonal phase + mixer; mixer = X on 'xq' qubits and XY rings on the groups in 'rings'."""
    def __init__(self, N, E, xq, rings, init):
        self.N = N; rng = E.max() - E.min()
        self.En = (E - E.min()) / (rng if rng > 0 else 1.0)
        self.xq = list(xq); self.pairs = [p for gr in rings for p in xy_pairs(N, gr)]; self.init = init

    def state(self, ang):
        p = len(ang) // 2; psi = self.init.astype(complex).copy()
        for l in range(p):
            psi *= np.exp(-1j * ang[l] * self.En)
            cb, sb = np.cos(ang[p + l]), np.sin(ang[p + l])
            for q in self.xq:
                v = psi.reshape(-1, 2, 1 << q); a = v[:, 0, :].copy(); b = v[:, 1, :].copy()
                v[:, 0, :] = cb * a - 1j * sb * b; v[:, 1, :] = -1j * sb * a + cb * b
            for i01, i10 in self.pairs:
                u = psi[i01].copy(); w = psi[i10].copy()
                psi[i01] = cb * u - 1j * sb * w; psi[i10] = -1j * sb * u + cb * w
        return psi

    def probs(self, ang):
        return np.abs(self.state(ang)) ** 2

    def objective(self, ang):
        return float(self.probs(ang) @ self.En)


def optimize(circ, restarts, seed, maxiter):
    rng = np.random.default_rng(seed); best = {}
    for p in (1, 2):
        starts = [np.r_[rng.uniform(0, 2 * np.pi, p), rng.uniform(0, np.pi, p)] for _ in range(restarts)]
        if p == 2 and 1 in best:
            g, b = best[1]["x"][:1], best[1]["x"][1:]
            starts.insert(0, np.r_[g[0] * 0.5, g[0], b[0], b[0] * 0.5])        # INTERP from p = 1
        runs = [minimize(circ.objective, s, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-4, fatol=1e-7)) for s in starts]
        r = min(runs, key=lambda r: r.fun); best[p] = dict(x=r.x, fun=r.fun)
    return best


def metrics(pr, mdl, opt):
    feas = mdl["feas"]; cost = mdl["cost"]; pf = float(pr[feas].sum())
    near = feas & (cost <= 1.01 * opt + 1e-9); hit = feas & (np.abs(cost - opt) < 1e-6)
    ec = float((pr[feas] * cost[feas]).sum() / pf) if pf > 0 else np.nan
    return dict(p_feasible=pf, p_opt=float(pr[hit].sum()), p_near=float(pr[near].sum()), exp_cost_feasible=ec)


def init_product(N):
    return np.full(1 << N, 1 / np.sqrt(1 << N))


def init_groups(N, groups):
    """Product over groups: ('plus', qubits) -> |+>; ('w', qubits) -> W state; ('dicke', qubits, K) -> equal-weight Dicke."""
    B = bits(N); amp = np.ones(1 << N)
    for g in groups:
        q = list(g[1]); h = B[:, q].sum(1); L = len(q)
        if g[0] == "plus":
            amp *= 1 / np.sqrt(2 ** L)
        elif g[0] == "w":
            amp *= np.where(h == 1, 1 / np.sqrt(L), 0.0)
        else:
            K = g[2]; amp *= np.where(np.isin(h, K), 1 / np.sqrt(len(K)) / np.sqrt([comb(L, int(x)) for x in h]), 0.0)
    return amp


# ------------------------------------------------------------------------------------------------ main
def run(inst, a, rows, angles, save):
    n, m = inst.n, inst.m; nm = n * m
    lists, lb_red = reduce_lists(inst, inst.opt)       # UB = best local-search value (equals OPT on these instances)
    configs = []
    for kind in ("generic", "exact"):
        mdl = model_assignment(inst, kind)
        configs.append(("assign_" + kind, "qaoa", mdl, Circuit(mdl["N"], mdl["E"], range(mdl["N"]), [], init_product(mdl["N"]))))
    mdl = model_assignment(inst, "exact")
    rings = [list(range(i * m, (i + 1) * m)) for i in range(n)]
    init = init_groups(mdl["N"], [("w", r) for r in rings] + [("plus", list(range(nm, nm + m)))])
    configs.append(("assign_onehot", "qaoa_xy", mdl, Circuit(mdl["N"], mdl["E"], range(nm, nm + m), rings, init)))
    for name, lst in (("hubo_full", None), ("hubo_sparse", lists)):
        mdl = model_hubo(inst, lst); N = mdl["N"]
        configs.append((name, "qaoa", mdl, Circuit(N, mdl["E"], range(N), [], init_product(N))))
        K = admissible(inst, lists if lst is not None else [inst.order[i] for i in range(n)], mdl["active"], inst.opt)
        mdl = dict(mdl, K=K)
        configs.append((name, "dicke_c", mdl, Circuit(N, mdl["E"], [], [list(range(N))], init_groups(N, [("dicke", range(N), K)]))))
    mdl = model_quadratized(inst)
    configs.append(("quad_full", "qaoa", mdl, Circuit(mdl["N"], mdl["E"], range(mdl["N"]), [], init_product(mdl["N"]))))

    for model, variant, mdl, circ in configs:
        t0 = time.time()
        uni = metrics(np.full(1 << mdl["N"], 1 / (1 << mdl["N"])), mdl, inst.opt)
        start = metrics(np.abs(circ.init) ** 2, mdl, inst.opt)
        best = optimize(circ, a.restarts, a.seed, a.maxiter)
        for p, b in best.items():
            met = metrics(circ.probs(b["x"]), mdl, inst.opt)
            rows.append(dict(instance=inst.name, model=model, variant=variant, qubits=mdl["N"], p=p,
                             K_adm=str(mdl.get("K", "")), **met,
                             p_near_uniform=uni["p_near"], p_feasible_uniform=uni["p_feasible"],
                             p_near_start=start["p_near"], seconds=round(time.time() - t0, 1)))
            angles.append(dict(instance=inst.name, model=model, variant=variant, p=p, qubits=mdl["N"],
                               angles=[float(x) for x in b["x"]], K_adm=mdl.get("K"),
                               active=mdl.get("active"), lists=lists if model == "hubo_sparse" else None))
            print(f"{inst.name} {model:14s} {variant:8s} q={mdl['N']:2d} p={p}: P(feas) {met['p_feasible']:.3f}  "
                  f"P(opt) {met['p_opt']:.3f}  P(<=1%) {met['p_near']:.3f}  (uniform {uni['p_near']:.4f})  "
                  f"E[cost|feas] {met['exp_cost_feasible']:.1f}  [{time.time() - t0:.0f}s]", flush=True)
        save()                                          # results so far, so an interrupted run keeps them


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "tiny", "tiny_sim.csv"))
    ap.add_argument("--angles-out", default=os.path.join(ROOT, "data", "tiny", "tiny_angles.jsonl"))
    a = ap.parse_args()
    rows, angles = [], []
    import csv

    def save():
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        to_py = lambda o: o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)
        with open(a.angles_out, "w") as f:
            for r in angles:
                f.write(json.dumps(r, default=to_py) + "\n")

    for path in a.instances:
        run(Inst(path), a, rows, angles, save)
    print(f"wrote {a.out} and {a.angles_out}")


if __name__ == "__main__":
    main()
