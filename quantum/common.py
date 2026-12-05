"""Shared helpers for the quantum runners: loading the C# export bundles and evaluating the true UFLP cost.

A bundle is data/export/<instance>/ written by `QuboUflp export`:
  instance.json          f, c, published optimum, dual LB/UB, y_ub, dual-guided warm start y0
  hubo_*.json            polynomial in z = 1 - y: offset + sum_j linear_z[j] z_j + sum coef * prod_{j in S} z_j
  *.qubo                 "# var i name" header lines, then "i j coef" (i == j for linear terms)
  warm_start.json        per .qubo model, the bit vector of (y_ub, w*(y_ub)) or (x*(y_ub), y_ub)
"""
import json
import os

import numpy as np


class Instance:
    def __init__(self, bundle_dir):
        d = json.load(open(os.path.join(bundle_dir, "instance.json")))
        self.dir = bundle_dir
        self.name = d["name"]
        self.n, self.m = d["n"], d["m"]
        self.f = np.array(d["f"], dtype=float)
        self.c = np.array(d["c"], dtype=float)          # c[i, j]: customer i, facility j
        self.known_optimum = d.get("known_optimum")
        self.best_known = d.get("best_known")          # UflLib .bub value: best known, not proven optimal
        self.lb, self.ub = d["dual_lb"], d["dual_ub"]
        self.y_ub = np.array(d["y_ub"], dtype=int)
        self.y0 = np.array(d["y0"], dtype=float)
        self.raw = d
        # Configurations L and P (reduction = "linear" or "lp"): the circuit acts only on the surviving facilities.
        # Closed facilities do not change F, so restricting f and c to the surviving columns is exact for every set
        # of surviving facilities, and the reference optimum is unchanged (an optimal solution survives the reduction).
        self.m_original = self.m
        # The original facility space is kept for every consumer that works with the QUBO models (annealing, exact
        # decoding): their variables are named by ORIGINAL facility index, and only QAOA uses the restricted space.
        self.f_full, self.c_full = self.f, self.c
        self.active = None
        self.allowed = None          # per customer: allowed facilities, as indices into the (restricted) facility set
        red = d.get("reduction")
        if red and red.get("mode") in ("lp", "linear"):
            act = [int(j) for j in red["active"]]
            pos = {j: a_ for a_, j in enumerate(act)}
            self.active = act
            self.f, self.c, self.m = self.f[act], self.c[:, act], len(act)
            self.y0, self.y_ub = self.y0[act], self.y_ub[act]
            self.lb, self.ub = float(red["lb"]), float(red["ub"])
            self.allowed = [[pos[j] for j in lst] for lst in red["lists"]]

    def cost_full(self, y):
        """F(y) on the ORIGINAL facility space (y has m_original entries); +inf if no facility is open."""
        y = np.asarray(y, dtype=bool)
        if not y.any():
            return float("inf")
        return float(self.f_full[y].sum() + self.c_full[:, y].min(axis=1).sum())

    def cost(self, y):
        """F(y) by the nearest-open rule, on the circuit's (possibly restricted) facility space; +inf if none is open."""
        y = np.asarray(y, dtype=bool)
        if not y.any():
            return float("inf")
        return float(self.f[y].sum() + self.c[:, y].min(axis=1).sum())

    def cost_table(self):
        """F(s) for every bit string s in {0,1}^m with qubit j <-> bit j (Qiskit little-endian). m <= 22."""
        m = self.m
        states = np.arange(1 << m, dtype=np.int64)
        bits = ((states[:, None] >> np.arange(m)) & 1).astype(bool)       # (2^m, m)
        fixed = bits @ self.f
        service = np.zeros(1 << m)
        big = np.inf
        for i in range(self.n):
            ci = np.where(bits, self.c[i][None, :], big)                   # (2^m, m)
            service += ci.min(axis=1)
        return fixed + service                                             # inf on the all-closed string

    def reference(self):
        """Reference optimum: the published value if present, else the dual UB (an upper bound only)."""
        if self.known_optimum is not None:
            return self.known_optimum, "published"
        if self.best_known is not None:
            return self.best_known, "best_known"
        return self.ub, "dual_ub"


def restrict_hubo(offset, linear_z, monos, active):
    """Fix the facilities outside `active` closed (z = 1) and renumber the rest: a linear term on such a facility
    becomes a constant, and the facility drops out of every monomial that contains it."""
    pos = {j: a for a, j in enumerate(active)}
    off = float(offset)
    lz = np.zeros(len(active))
    for j, v in enumerate(linear_z):
        if j in pos: lz[pos[j]] += v
        else: off += v
    out = []
    for coef, S in monos:
        T = [pos[j] for j in S if j in pos]
        if T: out.append((coef, T))
        else: off += coef
    return off, lz, out


def load_hubo(path):
    d = json.load(open(path))
    monos = [(float(t["coef"]), [int(j) for j in t["z"]]) for t in d["monomials_z"]]
    return float(d["offset"]), np.array(d["linear_z"], dtype=float), monos


def hubo_energy_table(m, offset, linear_z, monos):
    """Energy of the polynomial on every bit string (same indexing as cost_table)."""
    states = np.arange(1 << m, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(m)) & 1).astype(bool)
    z = ~bits
    e = np.full(1 << m, offset)
    e += z @ linear_z
    for coef, S in monos:
        e += coef * z[:, S].all(axis=1)
    return e


def load_qubo(path):
    """Returns (names, linear dict, quadratic dict, offset) of a .qubo file."""
    names, linear, quad, offset = {}, {}, {}, 0.0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("# var "):
                _, _, idx, name = line.split(" ", 3)
                names[int(idx)] = name
            elif "offset" in line:
                offset = float(line.rsplit("offset", 1)[1])
            continue
        i, j, v = line.split()
        i, j, v = int(i), int(j), float(v)
        if i == j:
            linear[i] = linear.get(i, 0.0) + v
        else:
            key = (min(i, j), max(i, j))
            quad[key] = quad.get(key, 0.0) + v
    return names, linear, quad, offset


def decode_facilities(names, sample, m):
    """Facility bits y_j from a sample dict keyed by variable index."""
    y = np.zeros(m, dtype=int)
    for idx, name in names.items():
        if name.startswith("y"):
            y[int(name[1:])] = int(sample[idx])
    return y


def decode_assignment(names, sample, inst):
    """Feasibility and cost of an assignment-model sample (x_ij must select exactly one open facility per customer)."""
    m = inst.m_original                 # QUBO variables are named by original facility index
    y = decode_facilities(names, sample, m)
    x = np.zeros((inst.n, m), dtype=int)
    for idx, name in names.items():
        if name.startswith("x"):
            i, j = name[1:].split("_")
            x[int(i), int(j)] = int(sample[idx])
    if not np.all(x.sum(axis=1) == 1):
        return False, y, float("nan")
    if np.any(x @ (1 - y) > 0):
        return False, y, float("nan")
    return True, y, float(inst.f_full @ y + (inst.c_full * x).sum())
