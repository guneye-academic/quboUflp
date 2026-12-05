"""Summary of the solution-quality results per dataset, as an Excel workbook (simulation only, no hardware data).

    python scripts/summary_tables.py

Writes data/tables/summary_by_dataset.xlsx with three tables, one per sheet, each with the datasets Small, ORLIB, Gap and
Koerkel-Ghosh as row groups over the six models (UA-Q, H-Q-Chain, H-Q-Ros, H-R-Q, H, H-R), pooled over the
dataset's instances, and the methods as column groups:
    T1 Gap            Gurobi-Q, D-Wave SA, PB-SA, QAOA: best gap, and the certified gap (Gurobi) or mean gap (samplers)
    T2 Probabilities  D-Wave SA, PB-SA, QAOA: P(opt), P(<=1%), P(feasible)
    T3 Effort         D-Wave SA, PB-SA, QAOA: samples per optimum and per <=1% solution (median), share of instances solved
from:
    Gurobi-Q    data/pipeline/c1a_ilp, c1b_*/exact_runs.csv
    D-Wave SA   data/pipeline/c2_dsa_*, final_heur_*, final_small_*/anneal_runs.csv   (cold starts only)
    PB-SA       data/pipeline/c4_psa_*/psa_runs.csv
    QAOA p=2    data/qaoa_models_runs.csv                              (plain QAOA from the uniform state)
The sheet Coverage, in the same layout, gives the number of instances behind each cell; Notes gives the definitions.
T1 and T2 are also written as complete LaTeX tables, data/tables/tab-gap.tex and tab-prob.tex (Sections 5.4-5.5 of the
paper); T3 is reported in the text of Section 5.5 and kept in the workbook only. The best gap along the two pathways
from the assignment QUBO (UA-Q -> H-Q-Chain -> H-R-Q and UA-Q -> H -> H-R) is written to data/tables/tab-pathways.tex
(Section 5.4), and the warm starts against plain QAOA (data/qaoa_warm_sweep.csv) to data/tables/tab-warm.tex
(Section 5.6.5).
The small set is the paper's (m = 12 and 16; the m = 20 instances are left out). Truncated-model rows are ignored.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
PIPE, OUT = ROOT / "data" / "pipeline", ROOT / "data" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["UA-Q", "H-Q-Chain", "H-Q-Ros", "H-R-Q", "H", "H-R"]     # the QUBOs first, the HUBOs last; UA-Q: exact weights
# the penalty-weight comparison (its own table): the assignment QUBO with the three weight rules, UA-Q shown as UA-Q-Exact there
WEIGHT_MODELS = [("UA-Q-Gen", "UA-Q-Gen"), ("UA-Q-Opt", "UA-Q-Opt"), ("UA-Q", "UA-Q-Exact")]
HUBOS = ("H", "H-R")
DATASETS = [("tiny", "Tiny"), ("small", "Small"), ("orlib", "ORLIB"), ("gap", "Gap"), ("kg", "Koerkel-Ghosh")]
CODE = {"assignment_generic": "UA-Q-Gen", "assignment_half_opt": "UA-Q-Opt", "assignment_exact": "UA-Q", "hubo_full": "H",
        "chain_full": "H-Q-Chain", "rosenberg_full": "H-Q-Ros", "hubo_sparsified": "H-R",
        "assignment_exact_reduced": "UA-R-Q"}                      # UA-R-Q: only in the reduction table, not in T1-T3


def dataset(inst):
    if inst.startswith("tiny"): return "tiny"
    m = re.match(r"(?:gap[ABC]|unif)_n\d+_m(\d+)_", inst)
    if m: return "small" if m.group(1) in ("12", "16") else None
    if inst.startswith("cap"): return "orlib"
    if re.search(r"Gap[ABC]", inst): return "gap"
    if inst.startswith("ga"): return "kg"
    return None


def read(tag, name):
    p = PIPE / tag / name
    return pd.read_csv(p).assign(tag=tag) if p.exists() else None


def cat(frames):
    frames = [f for f in frames if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- Gurobi
c1a, small = read("c1a_ilp", "exact_runs.csv"), read("c1b_small", "exact_runs.csv")
ilp = pd.concat([c1a[c1a.model == "ilp"], small[(small.model == "ilp") & ~small.instance.isin(c1a.instance)]]).drop_duplicates("instance")
ref = ilp.set_index("instance").apply(lambda r: r.published_optimum if pd.notna(r.published_optimum) else r.value, axis=1)
g = cat([read("c1b_assign_tier1", "exact_runs.csv"), read("c1b_free_tier1", "exact_runs.csv"), small,
         read("c1b_ros_kg250", "exact_runs.csv"),                      # H-Q-Ros on KG-250 (C1b-6)
         read("c1b_qar_small", "exact_runs.csv"), read("c1b_qar_tier1", "exact_runs.csv")])   # UA-R-Q (launch profiles QA3-R 1, 2)
g = g[g.model.isin(list(CODE) + ["chain_sparsified"])].copy()
g["M"] = g.model.map(CODE)
# H-R-Q: the LP runs, and on the Gap classes the DA run (the two reductions give the same model there)
lp = cat([read("c1b_lp_tier1", "exact_runs.csv"), read("c1b_lp_small", "exact_runs.csv")])
lp = lp[lp.model == "chain_sparsified"].assign(M="H-R-Q")
gap_da = g[(g.model == "chain_sparsified") & g.instance.map(lambda s: dataset(s) == "gap")].assign(M="H-R-Q")
g = pd.concat([g[g.model != "chain_sparsified"], lp, gap_da], ignore_index=True)
g = pd.concat([g, ilp.assign(M="ILP")], ignore_index=True)
g["ds"] = g.instance.map(dataset)
g["ref"] = g.instance.map(ref)
g["gap"] = 100 * (g.true_cost_of_argmin - g.ref) / g.ref
g.loc[g.M == "ILP", "gap"] = 100 * (g.value - g.ref) / g.ref
g["infeasible_min"] = (g.status == "OPTIMAL") & (g.value < g.ref - 1e-6 * g.ref) & (g.M != "ILP")
g["proven"] = (g.status == "OPTIMAL") & ~g.infeasible_min
g = g[~g.status.isin(["SKIPPED", "OUT_OF_MEMORY"])].drop_duplicates(["instance", "M"])   # not built: no attempt

# ---------------------------------------------------------------- annealing (D-Wave SA and PB-SA)
def sa_frame(frames, lp_frames, gap_from_da):
    d = cat(frames)
    if d.empty: return d
    if "warm" in d: d = d[~d.warm.astype(str).str.lower().eq("true")]
    d = d[d.model.isin(list(CODE) + ["chain_sparsified"])].copy()
    d["M"] = d.model.map(CODE)
    rq = cat(lp_frames)
    if not rq.empty:
        if "warm" in rq: rq = rq[~rq.warm.astype(str).str.lower().eq("true")]
        rq = rq[rq.model == "chain_sparsified"].assign(M="H-R-Q")
    parts = [d[d.model != "chain_sparsified"], rq]
    if gap_from_da:
        parts.append(d[(d.model == "chain_sparsified") & d.instance.map(lambda s: dataset(s) == "gap")].assign(M="H-R-Q"))
    d = pd.concat(parts, ignore_index=True)
    d["ds"] = d.instance.map(dataset)
    return d.drop_duplicates(["instance", "M"])


dw = sa_frame([read(t, "anneal_runs.csv") for t in ("c2_dsa_tier1", "c2_dsa_kg", "c2_dsa_small", "c2_dsa_tiny",
                                                        "final_heur_L", "final_heur_kg_L", "final_small_L",
                                                        "c2_dsa_ros_kg250", "c2_dsa_qar_small", "c2_dsa_qar_tier1",
                                                        "c2_dsa_qar_kg")],
              [read(t, "anneal_runs.csv") for t in ("final_heur_P", "final_heur_kg_P", "final_small_P", "c2_dsa_tiny_lp")],
              gap_from_da=True)
# the DA files carry chain_sparsified (DA) rows on every family: keep only the H-R-Q rows assembled above
ps = cat([read(t, "psa_runs.csv") for t in ("c4_psa_small", "c4_psa_tier1", "c4_psa_kg", "c4_psa_ros_kg250",
                                              "c4_psa_qar_small", "c4_psa_qar_tier1", "c4_psa_qar_kg")])
if not ps.empty:
    ps = ps.copy(); ps["M"] = ps.model.map(CODE)
    ps.loc[ps.model == "chain_sparsified", "M"] = "H-R-Q"      # the PB-SA runs use configuration LP
    ps["ds"] = ps.instance.map(dataset)

# ---------------------------------------------------------------- QAOA
qp = ROOT / "data" / "qaoa_models_runs.csv"
q = pd.read_csv(qp) if qp.exists() else pd.DataFrame()
if not q.empty:
    q = q[(q.p == 2)].copy()
    q["M"] = q.model.map({**CODE, "chain_sparsified_lp": "H-R-Q"})
    q = q[q.M.notna()]
    q["ds"] = q.instance.map(dataset)
    q["amp"] = q.p_opt / q.p_opt_uniform


METHODS = ["Gurobi-Q", "D-Wave SA", "PB-SA", "QAOA (p = 2)"]
SAMPLERS = METHODS[1:]
GROUPS = DATASETS                                  # all five sets, the tiny one included
def _kg_psa_done():
    """C4-3 is complete when all six Koerkel-Ghosh instances have every model PB-SA runs there: 7 at 250 facilities (all but
    H-Q-Ros) and 4 at 500 (H, H-R, H-Q-Chain, H-R-Q); until then its cells stay 'pending', not partial means."""
    f = PIPE / "c4_psa_kg" / "psa_runs.csv"
    if not f.exists(): return False
    n = pd.read_csv(f).groupby("instance").model.nunique()
    need = {"ga250a-1": 7, "ga250b-1": 7, "ga250c-1": 7, "ga500a-1": 4, "ga500b-1": 4, "ga500c-1": 4}
    return all(n.get(i, 0) >= k for i, k in need.items())


KG_PSA_DONE = _kg_psa_done()
ROS_KG_DONE = {"D-Wave SA": (PIPE / "c2_dsa_ros_kg250" / "anneal_runs.csv").exists(),
               "PB-SA": (PIPE / "c4_psa_ros_kg250" / "psa_runs.csv").exists()}


def rows(ds, m, method):
    """The result rows of a method for one dataset and model."""
    if method == "Gurobi-Q":
        return g[(g.ds == ds) & (g.M == m)]
    if method == "PB-SA" and ds == "kg" and not KG_PSA_DONE and not (ps is not None and not ps.empty and m == "H-Q-Ros"):
        return pd.DataFrame()                                 # C4-3 still running: no partial means
    if method in ("D-Wave SA", "PB-SA"):
        frame = dw if method == "D-Wave SA" else ps
        return frame[(frame.ds == ds) & (frame.M == m)] if frame is not None and not frame.empty else pd.DataFrame()
    return q[(q.ds == ds) & (q.M == m)] if not q.empty else pd.DataFrame()


def finite_mean(v):
    v = pd.Series(v, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()   # no feasible solution: no gap to count
    if not len(v): return None
    x = float(v.mean())
    return 0.0 if -0.01 < x < 0 else x                                        # published ORLIB optima are rounded


def samples_per(p, n_samples):
    """Median over the instances of 1/p; '>N' when the median instance had no hit among its N samples."""
    p = pd.Series(p, dtype=float).dropna()
    if not len(p): return None
    med = float(np.median(np.where(p > 0, 1.0 / p.clip(lower=1e-300), np.inf)))
    return med if np.isfinite(med) else f">{int(n_samples)}"


# metric name -> function(rows of one method, method) returning a value or None
def m_best(d, meth):
    if meth == "Gurobi-Q": return finite_mean(d.gap)
    if meth == "QAOA (p = 2)": return finite_mean(100 * d.best_sampled_gap)
    return finite_mean(100 * d.best_gap)


def m_second(d, meth):
    if meth == "Gurobi-Q":                       # certified gap: best solution against the solver's own bound
        cert = 100 * (d.value - d.bound) / d.value.abs()
        cert = cert.where(d.status != "OPTIMAL", 0.0).clip(lower=0)
        return finite_mean(cert)
    if meth == "QAOA (p = 2)": return finite_mean(100 * (d.feasible_expectation_ratio - 1))
    return finite_mean(100 * d.mean_gap)


def col(d, meth, sa, qa):
    return d[qa] if meth == "QAOA (p = 2)" else d[sa]


def nsamp(d, meth):
    return 2000 if meth == "QAOA (p = 2)" else (d.reads.min() if "reads" in d and len(d) else 0)


TABLES = [
    ("T1 Gap", "Gap to the optimum (%), mean over the instances: best solution found, and a second gap: for Gurobi-Q its "
     "certified gap (best solution against its own bound), for the samplers the mean gap of all samples",
     METHODS, [("best gap %", m_best), ("mean gap %", m_second)]),          # Gurobi-Q's second column: "cert. gap %"
    ("T2 Probabilities", "Probability per sample of an optimal solution, of a solution within 1% of the optimum, and of a "
     "feasible solution, mean over the instances",
     SAMPLERS, [("P(opt)", lambda d, mt: finite_mean(col(d, mt, "p_opt", "p_opt"))),
                ("P(<=1%)", lambda d, mt: finite_mean(col(d, mt, "p_within_1pct", "p_within_1pct"))),
                ("P(feas.)", lambda d, mt: finite_mean(col(d, mt, "feasible_rate", "p_feasible")))]),
    ("T3 Effort", "Samples per optimal solution and per solution within 1% (median over the instances; '>N': no hit "
     "among the N samples), and share of instances solved (best sample optimal)",
     SAMPLERS, [("samples / opt", lambda d, mt: samples_per(col(d, mt, "p_opt", "p_opt"), nsamp(d, mt))),
                ("samples / <=1%", lambda d, mt: samples_per(col(d, mt, "p_within_1pct", "p_within_1pct"), nsamp(d, mt))),
                ("solved", lambda d, mt: finite_mean((col(d, mt, "best_gap", "best_sampled_gap").fillna(np.inf) <= 1e-6).astype(float))
                 if len(d) else None)]),
]


def mark(ds, m, meth):
    """Why a cell has no value: '-' the method cannot take the model (a HUBO on a quadratic solver); '~' out of capacity,
    i.e. the model exceeds a memory, qubit or other hardware limit (the assignment QUBOs under Gurobi and Rosenberg's
    quadratization on Koerkel-Ghosh, out of memory; QAOA beyond 22 qubits); 'pending' the run (C4-3) has not finished yet."""
    if m in HUBOS and meth in ("Gurobi-Q", "D-Wave SA"): return "-"
    if meth == "QAOA (p = 2)": return "~"
    if meth == "PB-SA" and ds == "kg" and not KG_PSA_DONE: return "pending"
    if ds == "kg" and m == "H-Q-Ros" and meth in ("D-Wave SA", "PB-SA") and not ROS_KG_DONE[meth]:
        return "pending"                                       # H-Q-Ros at 250 facilities: runs C2-6 and C4-4
    if ds == "kg": return "~"
    return None


wb = Workbook(); wb.remove(wb.active)
head = Font(bold=True); fill = PatternFill("solid", fgColor="DCE6F1"); thin = Side(style="thin", color="999999")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
counts = g[["instance", "ds"]].drop_duplicates()


def groups_for(name):
    """Every table covers all five sets: on the tiny set, the only one on which every model fits QAOA, the assignment QUBOs'
    best shot misses the optimum and the mean gaps separate the models under every method."""
    return GROUPS


def sheet(name, title, methods, metrics, models=None):
    models = models or [(m, m) for m in MODELS]
    """Rows: the four datasets as groups of the eight models; columns: Dataset, Model, then for each method its metrics."""
    ws = wb.create_sheet(name)
    ws.cell(1, 1, title).font = Font(bold=True, size=11)
    ws.cell(4, 1, "Dataset"); ws.cell(4, 2, "Model")
    c0 = 3
    for meth in methods:
        ws.cell(3, c0, meth)
        ws.merge_cells(start_row=3, start_column=c0, end_row=3, end_column=c0 + len(metrics) - 1)
        for k, (mname, _) in enumerate(metrics):
            ws.cell(4, c0 + k, "cert. gap %" if (meth == "Gurobi-Q" and mname == "mean gap %") else mname)
        c0 += len(metrics)
    for r in (3, 4):
        for c in range(1, c0):
            cell = ws.cell(r, c); cell.font = head; cell.fill = fill; cell.border = box
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    r = 5
    for ds, label in groups_for(name):
        ws.cell(r, 1, f"{label} ({counts[counts.ds == ds].instance.nunique()})").font = head
        ws.merge_cells(start_row=r, start_column=1, end_row=r + len(models) - 1, end_column=1)
        ws.cell(r, 1).alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        for i, (m, shown) in enumerate(models):
            ws.cell(r + i, 1).border = box
            ws.cell(r + i, 2, shown).font = head; ws.cell(r + i, 2).border = box
            c = 3
            for meth in methods:
                d = rows(ds, m, meth)
                for _, fn in metrics:
                    v = fn(d, meth) if len(d) else None
                    if v is None: v = mark(ds, m, meth)
                    cell = ws.cell(r + i, c, v); cell.border = box
                    if isinstance(v, float):
                        hdr = ws.cell(4, c).value
                        if "P(" in hdr or hdr == "solved": cell.number_format = "0.000"
                        elif "samples" in hdr: cell.number_format = "#,##0"
                        else: cell.number_format = "0.00" if v < 100 else "#,##0"
                        if hdr == "cert. gap %" and v > 999: cell.value = ">999"      # no useful bound
                    if isinstance(cell.value, str): cell.alignment = Alignment(horizontal="center")
                    c += 1
        r += len(models)
    ws.column_dimensions["A"].width = 15; ws.column_dimensions["B"].width = 11
    for k in range(3, c0): ws.column_dimensions[get_column_letter(k)].width = 10.5
    ws.row_dimensions[4].height = 30
    ws.freeze_panes = "C5"
    ws.page_setup.orientation = "portrait"                 # one table per portrait page
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 1


for name, title, methods, metrics in TABLES:
    sheet(name, title, methods, metrics)
sheet("Weights", "The assignment QUBO with the three penalty rules (UA-Q-Gen generic, UA-Q-Opt 0.5 OPT, UA-Q-Exact exact = UA-Q): gaps as in T1",
      TABLES[0][2], TABLES[0][3], WEIGHT_MODELS)
sheet("Coverage", "Number of instances behind each cell (the same for every metric of a method)",
      METHODS, [("instances", lambda d, mt: len(d) if len(d) else None)])

ws = wb.create_sheet("Notes")
notes = [
    "Summary of the solution-quality results; simulation only (no hardware). Generated by scripts/summary_tables.py.",
    "Datasets: Small (40: m = 12 and 16), ORLIB (12), Gap (30: Gap-A, B, C), Koerkel-Ghosh (6), number of instances in",
    "  parentheses, and Tiny (8), the only set on which every model fits QAOA.",
    "Models: UA-Q the assignment QUBO with the exact weights (UA-Q-Exact in the sheet Weights, which compares it with UA-Q-Gen, the generic",
    "  weight, and UA-Q-Opt, 0.5 OPT); H-Q-Chain and H-Q-Ros the quadratizations of",
    "  the HUBO; H-R-Q the chain quadratization of the LP-reduced HUBO; H the HUBO; H-R the HUBO on the LP-reduced lists.",
    "Methods: Gurobi-Q, the exact solver on the QUBOs (120 s on the small set, 300 s otherwise); D-Wave SA and PB-SA, simulated",
    "  annealing on the QUBOs and, for PB-SA, also on the HUBOs (500 x 1000 reads x sweeps on the small set, 100 x 1000 on",
    "  ORLIB/Gap, 20 x 200 on KG, final states); QAOA (p = 2), plain QAOA from the uniform state in exact state-vector",
    "  simulation, probabilities exact, best gap from 2,000 shots, on every model within 22 qubits.",
    "T1: best gap = gap of the best solution found (Gurobi: its best solution; samplers: best read or shot). Second gap: for",
    "  Gurobi-Q the certified gap (best solution - bound) / best solution, 0 where proven optimal (UA-Q-Opt's three infeasible",
    "  minima on tiny count as proven; '>999': above 999%, i.e. no useful bound); for the samplers the mean gap of all",
    "  feasible samples.",
    "T2: probability per sample (read or shot) of an optimal, a within-1% and a feasible solution.",
    "T3: samples per optimum and per within-1% solution, 1/P, median over the instances; '>N' where the median instance had",
    "  no hit among its N samples (N = reads, or 2,000 shots for QAOA). Solved: share of instances whose best sample is optimal",
    "  (within a relative 1e-6, since the published ORLIB optima are rounded to two decimals).",
    "An instance on which a method finds no feasible solution does not enter the gap means (UA-Q under D-Wave SA on ga250c-1).",
    "Reference value: the proven optimum, or the best known value where none is proven (two Koerkel-Ghosh instances).",
    "Marks: '-' the method cannot take the model (a HUBO on Gurobi-Q or D-Wave SA); '~' out of capacity, the model exceeds",
    "  a memory, qubit or other hardware limit (on Koerkel-Ghosh the assignment QUBOs under Gurobi and Rosenberg's",
    "  quadratization at 500 facilities; under QAOA every model beyond 22 qubits); 'pending' a run that has not finished.",
    "On Koerkel-Ghosh the assignment QUBOs' annealing values cover the 250-facility instances only (Coverage).",
    "On the Gap classes the LP and DA reductions give the same model; H-R-Q's Gap cells come from that model's run.",
]
for k, t in enumerate(notes, start=1): ws.cell(k, 1, t)
ws.column_dimensions["A"].width = 125
path = OUT / "summary_by_dataset.xlsx"
wb.save(path)
print(f"wrote {path}")

# ---------------------------------------------------------------- the same three tables in LaTeX (Sections 5.4-5.6)
def tex_cell(v, hdr):
    if v is None: return ""
    if isinstance(v, str):
        if v == "-": return "--"
        if v == "~": return r"$\sim$"
        if v.startswith(">"): return "$>$" + v[1:]
        return v
    if hdr == "cert. gap %" and v > 999: return "$>$999"
    if "P(" in hdr or hdr == "solved": return f"{v:.3f}"
    if "samples" in hdr or v >= 100: return f"{round(v):,}".replace(",", "{,}")
    return f"{v:.2f}"


TEX = {"T1 Gap": ("tab-gap.tex", "tab:gap", r"Gap to the optimum (\%), mean over the instances: of the best solution found (best), and for Gurobi-Q the certified gap of that solution against its own bound (cert.), for the samplers the mean gap of all feasible samples (mean)."),
       "T2 Probabilities": ("tab-prob.tex", "tab:prob", r"Probability per sample (annealing read or QAOA shot) of an optimal solution, of a solution within $1\%$ of the optimum and of a feasible solution, mean over the instances."),
       "T3 Effort": ("tab-effort.tex", "tab:effort", r"Samples per optimal solution and per solution within $1\%$ of the optimum, $1/P$, median over the instances ($>$$N$: the median instance had no hit among its $N$ samples), and share of instances solved, i.e.\ whose best sample is optimal.")}
SHORT = {"best gap %": "best", "mean gap %": "mean", "cert. gap %": "cert.", "P(opt)": "P(opt)", "P(<=1%)": r"P($\le1\%$)",
         "P(feas.)": "P(feas.)", "samples / opt": "opt", "samples / <=1%": r"$\le1\%$", "solved": "solved"}
COMMON = (r" Datasets as row groups, number of instances in parentheses."
          r" --: the method cannot take the model (a HUBO on a quadratic solver). $\sim$: out of capacity, the model"
          r" exceeds a memory or qubit limit (on the K\"orkel--Ghosh instances the assignment QUBOs under Gurobi and Rosenberg's"
          r" quadratization at $500$ facilities; under QAOA every model beyond $22$ qubits). Gurobi-Q: $120$\,s on the small set,"
          r" $300$\,s otherwise; annealing: $500$, $100$ and $20$ reads on the small set, on ORLIB and Gap, and on the"
          r" K\"orkel--Ghosh instances; QAOA: $p=2$, exact simulation, $2{,}000$ shots for the best sample.")
def write_tex(name, fname, label, caption, methods, metrics, models):
    """One results table: datasets as row groups over the models [(key, shown)], methods as column groups."""
    ncol = len(methods) * len(metrics)
    lines = [r"\begin{table}[tbp]", r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}",
             r"\caption{" + caption + (COMMON if label == "tab:gap" else r" Conventions as in \cref{tab:gap}"
                                     + ".") + "}", rf"\label{{{label}}}",
             r"\begin{tabular}{@{}l" + " r" * ncol + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{meth.replace('QAOA (p = 2)', 'QAOA, $p=2$')}}}" for meth in methods) + r"\\"]
    cm, c0 = [], 2
    for _ in methods:
        cm.append(rf"\cmidrule(lr){{{c0}-{c0 + len(metrics) - 1}}}"); c0 += len(metrics)
    lines.append("".join(cm))
    hdrs = [("cert. gap %" if (meth == "Gurobi-Q" and mn == "mean gap %") else mn) for meth in methods for mn, _ in metrics]
    lines.append("Model & " + " & ".join(SHORT[h] for h in hdrs) + r"\\")
    lines.append(r"\midrule")
    for gi, (ds, glabel) in enumerate(groups_for(name)):
        if gi: lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{\emph{{{glabel.replace('Koerkel-Ghosh', 'K' + chr(92) + '\"orkel--Ghosh')} ({counts[counts.ds == ds].instance.nunique()})}}}}\\")
        for m, shown in models:
            cells = []
            for meth in methods:
                d = rows(ds, m, meth)
                for (mn, fn), hdr in zip(metrics, [("cert. gap %" if (meth == "Gurobi-Q" and mn == "mean gap %") else mn) for mn, _ in metrics]):
                    v = fn(d, meth) if len(d) else None
                    if v is None: v = mark(ds, m, meth)
                    cells.append(tex_cell(v, hdr))
            lines.append(f"{shown} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / fname}")


for name, title, methods, metrics in TABLES:
    if name == "T3 Effort":                     # sampling effort: reported in the text of Section 5.5, workbook sheet only
        continue
    write_tex(name, *TEX[name], methods, metrics, [(m, m) for m in MODELS])
write_tex("T1 Gap", "tab-weights.tex", "tab:weights",
          r"The assignment QUBO with three penalty rules: the generic weight of~\citep{broesamle2026location} (UA-Q-Gen), the rule"
          r" $P=0.5\,\opt$ of~\citep{li2026uflp} (UA-Q-Opt) and the exact weights of \cref{thm:xy} (UA-Q-Exact, the model UA-Q of"
          r" \cref{tab:gap,tab:prob}).",
          TABLES[0][2], TABLES[0][3], WEIGHT_MODELS)


# ---------------------------------------------------------------- effect of the reduction (subsection after 5.6)
# Each representation without and with the LP reduction: UA-Q -> UA-R-Q, H-Q-Chain -> H-R-Q, H -> H-R. Paired: per method,
# only the instances on which both models have a finite value. Gurobi-Q: certified gap; samplers and QAOA: mean gap.
PAIRS = [("UA-Q", "UA-R-Q"), ("H-Q-Chain", "H-R-Q"), ("H", "H-R")]
QAR_QAOA_DONE = (not q.empty) and (q.M == "UA-R-Q").any()


def red_value(meth, d):
    if meth == "Gurobi-Q":
        cert = 100 * (d.value - d.bound) / d.value.abs()
        return cert.where(d.status != "OPTIMAL", 0.0).clip(lower=0)
    if meth == "QAOA (p = 2)": return 100 * (d.feasible_expectation_ratio - 1)
    return 100 * d.mean_gap


def red_cells(ds, a, b, meth):
    """(full, reduced, number of paired instances) or a mark for both cells."""
    A, B = rows(ds, a, meth), rows(ds, b, meth)
    if a in HUBOS and meth in ("Gurobi-Q", "D-Wave SA"): return ("-", "-", 0)
    if meth == "QAOA (p = 2)" and b == "UA-R-Q" and not QAR_QAOA_DONE and len(A):       # launch profile QA3-R 9b has not run yet
        return (float(red_value(meth, A).replace([np.inf, -np.inf], np.nan).mean()), "pending", 0)
    if not len(A) or not len(B): return ("~", "~", 0)
    A, B = A.drop_duplicates("instance").set_index("instance"), B.drop_duplicates("instance").set_index("instance")
    common = A.index.intersection(B.index)
    va = red_value(meth, A.loc[common]).replace([np.inf, -np.inf], np.nan)
    vb = red_value(meth, B.loc[common]).replace([np.inf, -np.inf], np.nan)
    ok = va.notna() & vb.notna()
    if not ok.any(): return ("~", "~", 0)
    return (float(va[ok].mean()), float(vb[ok].mean()), int(ok.sum()))


ws = wb.create_sheet("Reduction effect", index=3)
ws.cell(1, 1, "Effect of the LP reduction: each representation without (full) and with (red.) the reduction, mean over the "
              "instances on which both have a result; Gurobi-Q: certified gap %, samplers and QAOA: mean gap %").font = Font(bold=True, size=11)
ws.cell(4, 1, "Dataset"); ws.cell(4, 2, "Models")
c0 = 3
for meth in METHODS:
    ws.cell(3, c0, meth); ws.merge_cells(start_row=3, start_column=c0, end_row=3, end_column=c0 + 2)
    for k, h in enumerate(["full", "red.", "n"]): ws.cell(4, c0 + k, h)
    c0 += 3
for r_ in (3, 4):
    for c in range(1, c0):
        cell = ws.cell(r_, c); cell.font = head; cell.fill = fill; cell.border = box
        cell.alignment = Alignment(horizontal="center", vertical="center")
r = 5
tex_rows = []
for gi, (ds, glabel) in enumerate(GROUPS):
    ws.cell(r, 1, f"{glabel} ({counts[counts.ds == ds].instance.nunique()})").font = head
    ws.merge_cells(start_row=r, start_column=1, end_row=r + len(PAIRS) - 1, end_column=1)
    ws.cell(r, 1).alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
    if gi: tex_rows.append(r"\addlinespace")
    tex_rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{glabel.replace('Koerkel-Ghosh', 'K' + chr(92) + '\"orkel--Ghosh')} ({counts[counts.ds == ds].instance.nunique()})}}}}\\")
    for i, (a, b) in enumerate(PAIRS):
        ws.cell(r + i, 1).border = box
        ws.cell(r + i, 2, f"{a} -> {b}").font = head; ws.cell(r + i, 2).border = box
        cells, c = [], 3
        for meth in METHODS:
            full, red, n = red_cells(ds, a, b, meth)
            hdr = "cert. gap %" if meth == "Gurobi-Q" else "mean gap %"
            for k, v in enumerate((full, red, n if n else None)):
                if v is None and k < 2: v = "~" if k == 0 else red
                cell = ws.cell(r + i, c + k, v); cell.border = box
                if isinstance(v, float): cell.number_format = "0.00" if v < 100 else "#,##0"
                if isinstance(v, str): cell.alignment = Alignment(horizontal="center")
            cells += [tex_cell(full if full is not None else "~", hdr), tex_cell(red, hdr)]
            c += 3
        tex_rows.append(rf"{a} $\to$ {b} & " + " & ".join(cells) + r"\\")
    r += len(PAIRS)
ws.column_dimensions["A"].width = 15; ws.column_dimensions["B"].width = 20
for k in range(3, c0): ws.column_dimensions[get_column_letter(k)].width = 9
ws.freeze_panes = "C5"
wb.save(path)

(OUT / "tab-reduction-effect.tex").write_text("\n".join([
    r"\begin{table}[tbp]", r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}",
    r"\caption{Effect of the LP reduction on each representation: the assignment QUBO with exact weights (UA-Q), the chain"
    r" quadratization (H-Q-Chain) and the HUBO (H), each without (full) and with the reduction (red.). Gurobi-Q: certified gap;"
    r" samplers and QAOA: mean gap of the feasible samples (\%). Means over the instances on which both models have a result."
    r" Conventions as in \cref{tab:gap}.}",
    r"\label{tab:reduction-effect}",
    r"\begin{tabular}{@{}l r r r r r r r r@{}}", r"\toprule",
    r" & \multicolumn{2}{c}{Gurobi-Q} & \multicolumn{2}{c}{D-Wave SA} & \multicolumn{2}{c}{PB-SA} & \multicolumn{2}{c}{QAOA, $p=2$}\\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
    r"Models & full & red. & full & red. & full & red. & full & red.\\", r"\midrule"] + tex_rows +
    [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n", encoding="utf-8")
print(f"wrote {OUT / 'tab-reduction-effect.tex'}")


# ---------------------------------------------------------------- the two pathways from the assignment QUBO (Section 5.4)
# Best gap along UA-Q -> H-Q-Chain -> H-R-Q (QUBO path) and UA-Q -> H -> H-R (HUBO path): the first arrow drops the assignment
# variables, the second applies the LP reduction. Paired: each chain over the instances on which all three models have a
# result; where the first model has none, the chain starts with '~' (and with '~ ~' where only the last model has one).
def best_per_instance(ds, m, meth):
    d = rows(ds, m, meth)
    if not len(d): return pd.Series(dtype=float)
    d = d.drop_duplicates("instance").set_index("instance")
    out = {}
    for inst, r in d.iterrows():
        v = m_best(pd.DataFrame([r]), meth)
        if v is not None and np.isfinite(v): out[inst] = v
    return pd.Series(out)


def path_cell(ds, meth, models):
    fmt = lambda v: "0.00" if abs(v) < 0.005 else (f"{v:.2f}" if v < 100 else f"{round(v):,}".replace(",", "{,}"))
    A, B, C = (best_per_instance(ds, m, meth) for m in models)
    arrow, tilde = r" $\to$ ", r"$\sim$"
    full = A.index.intersection(B.index).intersection(C.index)
    if len(full): return arrow.join(fmt(x[full].mean()) for x in (A, B, C))
    bc = B.index.intersection(C.index)
    if len(bc): return arrow.join([tilde, fmt(B[bc].mean()), fmt(C[bc].mean())])
    if len(C): return arrow.join([tilde, tilde, fmt(C.mean())])
    return tilde


PATH_SETS = [("tiny", "Tiny (8)"), ("small", "Small (40)"), ("orlib", "ORLIB (12)"), ("gap", "Gap (30)"),
             ("kg", r"K\"orkel--Ghosh (6)")]
PATH_METHODS = [("Gurobi-Q", "Gurobi-Q", False), ("D-Wave SA", "D-Wave SA", False), ("PB-SA", "PB-SA", True),
                ("QAOA (p = 2)", r"QAOA, $p=2$", True)]
lines = [r"\begin{table}[tbp]", r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
         r"\caption{Best gap to the optimum (\%) along the two pathways from the assignment QUBO: through the chain"
         r" quadratization (QUBO path) and through the HUBO itself (HUBO path). The first arrow drops the assignment variables,"
         r" the second applies the LP reduction. Means over the instances on which all three models of a path have a result"
         r" (on the K\"orkel--Ghosh instances two for the annealers), so they can differ from \cref{tab:gap}. --: the method"
         r" cannot take the HUBOs. $\sim$: out of capacity, as in \cref{tab:gap}.}",
         r"\label{tab:pathways}", r"\begin{tabular}{@{}l l c c@{}}", r"\toprule",
         r"Method & Data set & QUBO path & HUBO path\\",
         r" & & UA-Q $\to$ H-Q-Chain $\to$ H-R-Q & UA-Q $\to$ H $\to$ H-R\\", r"\midrule"]
for k, (meth, shown, takes_hubo) in enumerate(PATH_METHODS):
    if k: lines.append(r"\midrule")
    for j, (ds, label) in enumerate(PATH_SETS):
        first = rf"\multirow{{{len(PATH_SETS)}}}{{*}}{{{shown}}}" if j == 0 else ""
        qubo = path_cell(ds, meth, ("UA-Q", "H-Q-Chain", "H-R-Q"))
        hubo = path_cell(ds, meth, ("UA-Q", "H", "H-R")) if takes_hubo else "--"
        lines.append(f"{first} & {label} & {qubo} & {hubo}\\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab-pathways.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {OUT / 'tab-pathways.tex'}")


# ---------------------------------------------------------------- warm starts against plain QAOA (Section 5.6.5)
# From the warm-start sweep (launch profile QAOA-W): each start paired with plain QAOA (uniform start) on the same instance,
# model and depth, over the six models of the main comparison; the tiny set and the one-instance-per-family set separately.
WARM_MODELS = ["assignment_exact", "chain_full", "rosenberg_full", "chain_sparsified_lp", "hubo_full", "hubo_sparsified"]
WARM_STARTS = [("dual", "WS-dual"), ("lp", "WS-LP"), ("samples", "WS-samples"), ("dicke", "Dicke-C")]
wpath = ROOT / "data" / "qaoa_warm_sweep.csv"
if wpath.exists():
    w = pd.read_csv(wpath)
    w = w[w.model.isin(WARM_MODELS)].copy()
    w["set"] = np.where(w.instance.str.startswith("tiny"), "tiny", "families")
    plain = w[w.start == "uniform"].set_index(["instance", "model", "p"]).p_opt
    geo = lambda v: float(np.exp(np.log(v).mean()))
    lines = [r"\begin{table}[tbp]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Warm starts against plain QAOA from the uniform state, paired on the same instance, model and depth:"
             r" cases per depth; share of the cases in which the start gives a higher probability of an optimal sample than"
             r" plain QAOA (better, \%), and the factor between the two (ratio, geometric mean); the probability of an optimal"
             r" sample of the start alone (start, mean) and the factor by which the circuit at $p=2$ raises it (gain, geometric"
             r" mean). Tiny: the eight tiny instances; Families: cap101 and one generated instance with $m=12$ of each family."
             r" Models as in \cref{tab:gap}; Dicke-C and WS-dual on the assignment-free models only. Plain QAOA's circuit"
             r" raises the probability of the uniform start by a factor of "
             + f"{geo(w[(w.start == 'uniform') & (w.p == 2)].gain_opt_over_start.clip(lower=1e-9)):.2f}" + r" at $p=2$.}",
             r"\label{tab:warm}", r"\begin{tabular}{@{}l l r r r r r r r@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{$p=1$} & \multicolumn{2}{c}{$p=2$} & & \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Set & Start & cases & better & ratio & better & ratio & start & gain\\", r"\midrule"]
    for k, (setkey, setlab) in enumerate((("tiny", "Tiny (8)"), ("families", "Families (5)"))):
        if k: lines.append(r"\midrule")
        for j, (st, lab) in enumerate(WARM_STARTS):
            x = w[(w.start == st) & (w.set == setkey)].copy()
            x["plain"] = [plain.get((i, m, p), np.nan) for i, m, p in zip(x.instance, x.model, x.p)]
            cells = [rf"\multirow{{{len(WARM_STARTS)}}}{{*}}{{{setlab}}}" if j == 0 else "", lab, str(int((x.p == 1).sum()))]
            for p in (1, 2):
                y = x[x.p == p]
                cells += [f"{100 * (y.p_opt > y.plain * 1.0001).mean():.0f}\\%", f"{geo((y.p_opt + 1e-9) / (y.plain + 1e-9)):.2f}"]
            y = x[x.p == 2]
            cells += [f"{y.p_opt_start.mean():.2f}", f"{geo(y.gain_opt_over_start.clip(lower=1e-9)):.2f}"]
            lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab-warm.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'tab-warm.tex'}")
