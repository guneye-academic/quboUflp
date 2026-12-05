"""The hardware tables of Section 5.7 and Appendix C from data/hardware/hardware_results.csv (scripts/hardware_results.py),
one row block per device: ibm_fez (IBM Heron r2), EQE1 (IQM Radiance, LRZ) and PIAST-Q (AQT trapped ions, PCSS), with
identical columns. PIAST-Q ran 200 shots per circuit (the server's limit per job), the others 2,000.

    python scripts/hardware_tables.py

Writes data/tables/tab-hw.tex (tab:ibm, success probabilities), tab-hw-classes.tex (tab:ibm-classes, admissible classes
and yield per raw shot) and tab-hw-fidelity.tex (tab:ibm-fidelity, registers and Hellinger fidelities), and from the tiny
comparisons (data/tiny/tiny_ibm, tiny_iqm, tiny_piastq: analysis.csv) tab-tinyA.tex and tab-tinyB.tex, each cell
'simulation / ibm_fez / EQE1 / PIAST-Q', tab-tiny-resources.tex (tab:tiny-resources: qubits and two-qubit gates of the
five models per device), and tab-hw-summary.tex, the significance counts of Dicke-C against plain QAOA per device and depth (Section 5.7). The labels are those the paper used for the IBM-only tables, so its cross-references stay valid. The table bodies
are pasted into the paper unchanged; numbers are formatted with Python's standard rounding.

Kept-shot rule (all devices): a reweighted Dicke-C value is printed only where at least MIN_KEPT shots fell into the
admissible classes; otherwise the cell shows a dash with a note, and the yield per raw shot (classes table) remains.
"""
import os
import re
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV = os.path.join(ROOT, "data", "hardware", "hardware_results.csv")
OUT = os.path.join(ROOT, "data", "tables")
MIN_KEPT = 50
DEVICES = [("ibm", r"\texttt{ibm\_fez} (IBM Heron r2)"), ("iqm", r"EQE1 (IQM Radiance, LRZ)"),
           ("piastq", r"PIAST-Q (AQT trapped ions, PCSS)")]
ORDER = ["cap101", "cap102", "gapB_n12_m12_k3_s1052", "gapB_n12_m12_k3_s1057", "gapC_n12_m12_k3_s1015", "gapC_n12_m12_k3_s1039",
         "gapB_n16_m16_k3_s1023", "gapB_n16_m16_k3_s1052", "gapC_n16_m16_k3_s1002", "gapC_n16_m16_k3_s1005", "gapA_n32_m16_k3_s1004"]


def label(inst):
    m = re.match(r"gap([ABC])_n\d+_m(\d+)_k\d+_s(\d+)", inst)
    return f"gap-{m.group(1)}, $m{{=}}{m.group(2)}$, s{m.group(3)}" if m else inst


def f3(v):
    return "---" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def f2(v):
    return "---" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def zfmt(z, two_sided=False):
    if z is None or (isinstance(z, float) and np.isnan(z)):
        return "---"
    big = abs(z) >= 3 if two_sided else z >= 3
    if z < 0:
        return rf"$\mathbf{{{z:.1f}}}$" if big else f"${z:.1f}$"
    return rf"\textbf{{{z:.1f}}}" if big else f"{z:.1f}"


def get(d, plat, inst, var, p):
    r = d[(d.platform == plat) & (d.instance == inst) & (d.variant == var) & (d.p == p)]
    return None if r.empty else r.iloc[0]


def kept_shots(r):
    return r.kept_fraction_hw * r.shots if r is not None else 0


def z_uniform(r):
    """One-sided exact binomial test (mid-p) of the hardware count of near-optimal shots against uniform sampling,
    as a standard normal quantile."""
    from scipy.stats import binom, norm
    k, n, u = int(round(r.hw_p_near * r.shots)), int(r.shots), float(r.uniform_p_near)
    return float(norm.isf(binom.sf(k, n, u) + 0.5 * binom.pmf(k, n, u)))


def zfmt_uniform(z):
    if z > 10:
        return r"$\mathbf{>10}$"
    s = f"{z:.1f}"
    s = "0.0" if s == "-0.0" else s
    if z < 0:
        return f"${s}$"
    return rf"\textbf{{{s}}}" if z >= 3 else s


def main_rows(d, plat):
    """tab:ibm (v4): plain QAOA on H-R for the instances run at both depths on every device; physical qubits (larger of
    the two depths), uniform baseline, then per depth 2q, hardware (ideal), z against uniform. Instance names without
    the seed (the order is that of tab:hw-resources)."""
    rows = []
    plats = [pl for pl, _ in DEVICES]
    for inst in ORDER:
        if any(get(d, pl, inst, "qaoa", p) is None for pl in plats for p in (1, 2)):
            continue
        r1, r2 = get(d, plat, inst, "qaoa", 1), get(d, plat, inst, "qaoa", 2)
        ph = max(int(r1.physical_qubits), int(r2.physical_qubits))
        cells = [re.sub(r", s\d+$", "", label(inst)), str(ph), f"{r1.uniform_p_near:.3f}"]
        for r in (r1, r2):
            dag = r"$^\dagger$" if r.pooled_runs > 1 else ""
            cells += [str(int(r.two_qubit_gates)), f"{r.hw_p_near:.3f}{dag} ({r.ideal_p_near:.3f})", zfmt_uniform(z_uniform(r))]
        rows.append(" & ".join(cells) + r"\\")
    return rows


def classes_rows(d, plat):
    rows = []
    for inst in ORDER:
        dk1 = get(d, plat, inst, "dicke_cert", 1)
        if dk1 is None:
            continue
        ks = ",".join(re.findall(r"\d+", str(dk1.admissible_classes)))
        sizes = [int(x) for x in re.findall(r"\d+", str(dk1.class_sizes))]
        cells = [label(inst), rf"$\{{{ks}\}}$", f"{sum(int(x) for x in re.findall(r'\d+', str(dk1.near_in_classes)))}/{sum(sizes)}", f3(dk1.start_p_near), f3(dk1.uniform_p_near)]
        for p in (1, 2):
            dk, pl = get(d, plat, inst, "dicke_cert", p), get(d, plat, inst, "qaoa", p)
            if dk is None or pl is None:
                cells += ["---"] * 4
                continue
            cells += [f2(dk.kept_fraction_hw), f3(dk.hw_p_near_accepted), f3(pl.hw_p_near),
                      zfmt(dk.z_accepted_vs_plain, two_sided=True)]
        rows.append(" & ".join(cells) + r"\\")
    return rows


def fid(r):
    if r is None or np.isnan(r.hellinger_fidelity):
        return "---"
    return f"{r.hellinger_fidelity:.2f}/{r.hellinger_fidelity_ceiling:.2f}"


def fidelity_rows(d, plat):
    rows = []
    for inst in ORDER:
        rs = d[(d.platform == plat) & (d.instance == inst)]
        if rs.empty:
            continue
        circ = rs[rs.variant == "qaoa"]
        qubits = f"{int(circ.logical_qubits.max())}/{int(circ.physical_qubits.max())}"
        cells = [label(inst), qubits]
        for p in (1, 2):
            cells.append(fid(get(d, plat, inst, "qaoa", p)))
        cells.append(fid(get(d, plat, inst, "uniform", 0)))
        rows.append(" & ".join(cells) + r"\\")
    return rows


TINY_MODELS = [("assign_generic", "qaoa", "Assignment, generic"), ("assign_exact", "qaoa", r"Assignment, exact (Thm.~\ref{thm:xy})"),
               ("assign_onehot", "qaoa_xy", "Assignment, one-hot XY"), None,
               ("quad_full", "qaoa", r"Quadratized \eqref{eq:Q}"), ("hubo_full", "qaoa", "H"),
               ("hubo_full", "dicke_c", "H, Dicke-C"), ("hubo_sparse", "qaoa", "H-R"),
               ("hubo_sparse", "dicke_c", "H-R, Dicke-C")]


def rnd(v, digits):
    """Python's standard formatting of the value (as the paper's tables have always been written)."""
    return f"{float(v):.{digits}f}"


def popt(v):
    v = float(v)
    return "0" if v == 0 else (rnd(v, 4) if v < 0.01 else rnd(v, 3))


def tiny_rows(inst, devices):
    """Rows of the tiny tables; devices: list of analysis dicts {circuit: row}, the first being the reference for the
    columns Qubits; every value cell is 'simulation / device 1 / device 2 ...'."""
    rows = []
    for spec in TINY_MODELS:
        if spec is None:
            rows.append(r"\midrule"); continue
        model, var, name = spec
        for p in (1, 2):
            key = f"{inst}|{model}|{var}|p{p}"
            rs = [dv.get(key) for dv in devices]
            if rs[0] is None:
                continue
            r0 = rs[0]; opt = float(r0["opt"])
            gap = lambda c: f"{round(100 * (float(c) / opt - 1))}" if c not in ("", "nan") and float(c) == float(c) else "---"
            feas = " / ".join([rnd(100 * float(r0['ideal_p_feasible']), 1)] + [rnd(100 * float(r['hw_p_feasible']), 1) for r in rs])
            po = " / ".join([popt(r0["ideal_p_opt"])] + [popt(r["hw_p_opt"]) for r in rs])
            if var == "dicke_c":
                po += " [" + " / ".join(rnd(r['hw_p_opt_per_shot'], 3) for r in rs) + "]"
            mg = " / ".join([gap(r0["ideal_exp_cost_feasible"])] + [gap(r["hw_exp_cost_feasible"]) for r in rs])
            bg = " / ".join(gap(r["hw_best_cost_feasible"]) for r in rs)
            q2 = "/".join(str(int(float(r["two_qubit_gates"]))) for r in rs)
            rows.append(" & ".join([name if p == 1 else "", str(p), str(int(float(r0["qubits"]))), q2, feas, po, mg, bg]) + r"\\")
    return rows


# the two assignment QUBOs differ only in their penalty weights, so their circuits are identical in size: one row
# (tiny_resource_rows checks this and falls back to two rows if they differ)
TINY_RES = [(("assign_generic", "assign_exact"), "UA-Q-Gen, UA-Q-Exact"), (("quad_full",), "H-Q-Chain"), (("hubo_full",), "H"),
            (("hubo_sparse",), "H-R")]
TINY_TITLES = {"tinyA": r"tinyA ($n=3$, $m=4$)", "tinyB": r"tinyB ($n=4$, $m=4$)"}
TINY_TAGS = ("tiny_ibm", "tiny_iqm", "tiny_piastq")


def physical_qubits(tag):
    """Physical qubits each transpiled circuit of a tiny run touches (data/tiny/<tag>/circuits.qpy), by circuit name;
    routing can pass SWAPs through qubits outside the logical register. Empty if the file or Qiskit is missing."""
    path = os.path.join(ROOT, "data", "tiny", tag, "circuits.qpy")
    try:
        from qiskit import qpy
        with open(path, "rb") as f:
            circs = qpy.load(f)
    except Exception as e:
        print(f"  physical qubits of {tag} not available: {type(e).__name__}: {e}")
        return {}
    return {c.name: len({c.find_bit(q).index for ins in c.data if ins.operation.name != "barrier" for q in ins.qubits})
            for c in circs}


def tiny_resource_rows(runs, phys):
    """Table tab:tiny-resources (Section 5.7.1): qubits and two-qubit gates per device of the models under plain QAOA,
    p = 1 and 2, on tinyA and tinyB (runs and phys in the order of TINY_TAGS). Two qubit columns: the logical register,
    and the physical qubits the transpiled circuit touches, one number where all devices agree and
    'ibm_fez/EQE1/PIAST-Q' where they do not."""
    data = []
    for inst in ("tinyA", "tinyB"):
        for models, name in TINY_RES:
            for p in (1, 2):
                recs = [[dv.get(f"{inst}|{m}|qaoa|p{p}") for dv in runs] for m in models]
                if any(r is None for rs in recs for r in rs):
                    continue
                keys = [f"{inst}|{m}|qaoa|p{p}" for m in models]
                sizes = [([int(float(r["two_qubit_gates"])) for r in rs], [ph.get(k) for ph in phys], int(float(rs[0]["qubits"])))
                         for rs, k in zip(recs, keys)]
                if all(s == sizes[0] for s in sizes):
                    data.append((inst, name, p) + sizes[0])
                else:                                             # not identical after all: one row per model
                    print(f"  {inst} p={p}: {models} differ in size; separate rows")
                    for m, s in zip(models, sizes):
                        data.append((inst, {"assign_generic": "UA-Q-Gen", "assign_exact": "UA-Q-Exact"}.get(m, m), p) + s)
    with_phys = True                                          # the paper shows logical and physical qubits
    print("  tiny resources: physical qubits (ibm_fez / EQE1 / PIAST-Q) against the logical register:")
    for inst, name, p, gates, phs, logical in data:
        print(f"    {inst} {name:22s} p={p}: logical {logical:2d}, physical {' / '.join(str(x) for x in phs)}")
    ncol = 4 + len(runs)
    rows, cur, last = [], None, None
    for inst, name, p, gates, phs, logical in data:
        if inst != cur:
            if cur is not None:
                rows.append(r"\midrule")                           # between the tinyA and tinyB panels
            rows.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{TINY_TITLES[inst]}}}}}\\")
            cur, last = inst, None
        cells = [name if name != last else "", str(p), str(logical)]
        vals = ["---" if ph is None else str(ph) for ph in phs]
        cells.append(vals[0] if len(set(vals)) == 1 else "/".join(vals))   # one number where all devices agree
        rows.append(" & ".join(cells + [str(g) for g in gates]) + r"\\")
        last = name
    return rows, with_phys


TINY_Q = [("assign_generic", "UA-Q-Gen"), ("assign_exact", "UA-Q-Exact"), ("quad_full", "H-Q-Chain"), ("hubo_full", "H"),
          ("hubo_sparse", "H-R")]


def tiny_quality_rows(runs):
    """Table tab:tiny-quality (Section 5.7.2): plain QAOA on the five models, p = 1 and 2, tinyA and tinyB; every cell
    'simulation/ibm_fez/EQE1/PIAST-Q': P(opt) per shot, best gap (%; simulation = best of 2,000 samples
    drawn from the ideal distribution), mean gap of the feasible samples (%)."""
    rows = []
    for k, inst in enumerate(("tinyA", "tinyB")):
        if k:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{14}}{{@{{}}l}}{{\emph{{{TINY_TITLES[inst]}}}}}\\")
        for model, name in TINY_Q:
            for p in (1, 2):
                rs = [dv.get(f"{inst}|{model}|qaoa|p{p}") for dv in runs]
                if any(r is None for r in rs):
                    continue
                r0 = rs[0]; opt = float(r0["opt"])
                gap = lambda c: f"{round(100 * (float(c) / opt - 1))}" if c not in ("", "nan") and float(c) == float(c) else "---"
                # one column per source (Sim, IBM, EQE, PIA) within each of the three measures
                po = " & ".join([popt(r0["ideal_p_opt"])] + [popt(r["hw_p_opt"]) for r in rs])
                best = " & ".join([gap(r0.get("ideal_best_cost_feasible_sampled", ""))] + [gap(r["hw_best_cost_feasible"]) for r in rs])
                mean = " & ".join([gap(r0["ideal_exp_cost_feasible"])] + [gap(r["hw_exp_cost_feasible"]) for r in rs])
                rows.append(" & ".join([name if p == 1 else "", str(p), po, best, mean]) + r"\\")
    return rows


def summary_rows(d):
    """Dicke-C against plain QAOA per device and depth: instances with a significantly better reweighted probability of a
    near-optimal sample (z >= 3, among those with at least MIN_KEPT kept shots), and with a significantly better or worse
    probability that a raw shot is an accepted near-optimal sample (|z| >= 3, among those with a test)."""
    rows = []
    for plat, name in (("ibm", r"\texttt{ibm\_fez}"), ("iqm", "EQE1"), ("piastq", "PIAST-Q")):
        for p in (1, 2):
            dk = d[(d.platform == plat) & (d.variant == "dicke_cert") & (d.p == p)]
            if dk.empty:
                continue
            rep = dk[dk.kept_fraction_hw * dk.shots >= MIN_KEPT]
            za = dk.z_accepted_vs_plain.dropna()
            rows.append(" & ".join([name if p == 1 else "", str(p), f"{int((rep.z_vs_plain >= 3).sum())} / {len(rep)}",
                                    f"{int((za >= 3).sum())} / {len(za)}", f"{int((za <= -3).sum())} / {len(za)}"]) + r"\\")
    return rows


def hw_resource_rows(d):
    """Table tab:hw-resources (Section 5.7.3): plain QAOA on H-R for the benchmark instances run at p = 1 and 2 on every
    device; logical qubits, physical qubits (larger of the two depths; one number where all devices agree, otherwise
    'ibm_fez/EQE1/PIAST-Q') and two-qubit gates per device at p = 1 and p = 2."""
    plats = [plat for plat, _ in DEVICES]
    rows = []
    for inst in ORDER:
        recs = {(pl, p): get(d, pl, inst, "qaoa", p) for pl in plats for p in (1, 2)}
        if any(r is None for r in recs.values()):
            continue
        ph = [str(max(int(recs[(pl, 1)].physical_qubits), int(recs[(pl, 2)].physical_qubits))) for pl in plats]
        cells = [label(inst), str(int(recs[(plats[0], 1)].logical_qubits)), ph[0] if len(set(ph)) == 1 else "/".join(ph)]
        cells += [str(int(recs[(pl, p)].two_qubit_gates)) for p in (1, 2) for pl in plats]
        rows.append(" & ".join(cells) + r"\\")
    return rows


def block(title, ncol, rows, first):
    head = [] if first else [r"\addlinespace"]
    return head + [rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{title}}}}}\\"] + rows


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT, name))


def main():
    d = pd.read_csv(CSV)
    body = []
    for k, (plat, title) in enumerate(DEVICES):
        if (d.platform == plat).any():
            body += block(title, 9, main_rows(d, plat), k == 0)
    write("tab-hw.tex", body)
    # v4 (paper 1) reports plain QAOA only; the Dicke-C tables (classes_rows, summary_rows) belong to the follow-up paper,
    # and the fidelity table (fidelity_rows) was dropped from the paper
    for name, ncol, fn in ():
        body = []
        for k, (plat, title) in enumerate(DEVICES):
            if (d.platform == plat).any():
                body += block(title, ncol, fn(d, plat), k == 0)
        write(name, body)
    write("tab-hw-resources.tex", hw_resource_rows(d))
    import csv
    tiny = {tag: {r["circuit"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "tiny", tag, "analysis.csv")))}
            for tag in ("tiny_ibm", "tiny_iqm", "tiny_piastq") if os.path.exists(os.path.join(ROOT, "data", "tiny", tag, "analysis.csv"))}
    runs = [tiny[t] for t in ("tiny_ibm", "tiny_iqm", "tiny_piastq") if t in tiny]   # every cell: simulation / one value per device
    for inst in ("tinyA", "tinyB"):
        if len(runs) > 1:
            write(f"tab-{inst}.tex", tiny_rows(inst, runs))
    if len(runs) == 3:
        rows, with_phys = tiny_resource_rows(runs, [physical_qubits(t) for t in TINY_TAGS])
        write("tab-tiny-resources.tex", rows)
        write("tab-tiny-quality.tex", tiny_quality_rows(runs))


if __name__ == "__main__":
    main()
