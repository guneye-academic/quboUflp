"""Pool data/size_table.csv (QuboUflp size-table) per instance family: mean variables and couplings of UA-Q, H and H-Q-Chain
without reduction and with the DA and the LP reduction.

    python scripts/size_table.py

Writes
    data/tables/size_table_pooled.csv   one row per family, columns <reduction>_<model>_<vars|couplings> (for Excel)
    data/tables/tab-size.tex            the rows of the LaTeX table (families as rows; no reduction | DA | LP, each with
                                        UA-Q, H and H-Q-Chain, each with variables and couplings)
    data/tables/tab-size-rq1.tex        Table A of Section 5.3 (complete table): UA-Q, H and H-Q-Chain without reduction, mean
                                        per family (UA-Q has the variables of the integer program: no model needs slack variables)
    data/tables/tab-size-reduction.tex  Table B of Section 5.3 (complete table): the decrease of the same six numbers under
                                        NDGR (config "lp" in the data), in %, computed per instance and averaged per family;
                                        the near-linear variant (config "da") stays in the pooled CSV, for Section 5.6.1
For H, "couplings" are its interaction terms: the distinct monomials of degree at least two.
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "data" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

FAMILIES = [("tiny", "Tiny"), ("small_gap", "Small, gap"), ("small_unif", "Small, uniform"), ("orlib16", "ORLIB-16"),
            ("orlib25", "ORLIB-25"), ("orlib50", "ORLIB-50"), ("gapA", "Gap-A"), ("gapB", "Gap-B"), ("gapC", "Gap-C"),
            ("kg250", "KG-250"), ("kg500", "KG-500")]
CONFIGS = [("none", "No reduction"), ("da", "DA"), ("lp", "LP")]
MODELS = [("qa", "UA-Q"), ("h", "H"), ("chain", "H-Q-Chain")]


def family(inst):
    if inst.startswith("tiny"): return "tiny"
    m = re.search(r"_m(\d+)_", inst)
    if m and m.group(1) not in ("12", "16"):
        return None                                  # the paper's small set has m = 12 and 16 (m = 20 is not used)
    if re.match(r"gap[ABC]_n\d+_m\d+_", inst): return "small_gap"
    if inst.startswith("unif_"): return "small_unif"
    if inst.startswith("cap7"): return "orlib16"
    if inst.startswith("cap10"): return "orlib25"
    if inst.startswith("cap13"): return "orlib50"
    for k in "ABC":
        if f"Gap{k}" in inst: return f"gap{k}"
    if inst.startswith("ga250"): return "kg250"
    if inst.startswith("ga500"): return "kg500"
    return None


d = pd.read_csv(DATA / "size_table.csv")
d["fam"] = d.instance.map(family)
d = d[d.fam.notna()]
d["h_couplings"] = d.h_terms
mean = d.groupby(["fam", "config"])[["qa_vars", "qa_couplings", "h_vars", "h_couplings", "chain_vars", "chain_couplings"]].mean()
count = d.groupby("fam").instance.nunique()

rows, tex = [], []
for fam, label in FAMILIES:
    if fam not in count:
        continue
    row = {"family": f"{label} ({int(count[fam])})"}      # the number of instances pooled, in parentheses
    cells = []
    for cfg, _ in CONFIGS:
        for mdl, _ in MODELS:
            for what in ("vars", "couplings"):
                v = mean.loc[(fam, cfg), f"{mdl}_{what}"] if (fam, cfg) in mean.index else float("nan")
                row[f"{cfg}_{mdl}_{what}"] = round(v) if v == v else None
                cells.append("---" if v != v else f"{round(v):,}".replace(",", "{,}"))
    rows.append(row)
    tex.append(f"{label} ({int(count[fam])}) & " + " & ".join(cells) + "\\\\")

pd.DataFrame(rows).to_csv(OUT / "size_table_pooled.csv", index=False)

# ---- the two tables of Section 5.3 -------------------------------------------------------------------------------
TABLE_FAMILIES = [f for f in FAMILIES if f[0] in count]          # the families present, in the order above
COLS = [(m, w) for m, _ in MODELS for w in ("vars", "couplings")]


def num(v):
    return f"{round(v):,}".replace(",", "{,}")


# Table A: sizes without reduction
none = d[d.config == "none"].groupby("fam")[[f"{m}_{w}" for m, w in COLS]].mean()
a_rows = []
for fam, label in TABLE_FAMILIES:
    r = none.loc[fam]
    a_rows.append(f"{label} ({int(count[fam])}) & " + " & ".join(num(r[f'{m}_{w}']) for m, w in COLS) + "\\\\")
(OUT / "tab-size-rq1.tex").write_text(r"""\begin{table}[tbp]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Model sizes without reduction, mean per family (number of instances in parentheses): variables and couplings of
the assignment QUBO (UA-Q), the HUBO (H) and its chain quadratization (H-Q-Chain). For H, the couplings column counts its
interaction terms, the distinct monomials of degree at least two. No model needs slack variables, so UA-Q has exactly the
variables of the integer program \eqref{eq:ip}.}
\label{tab:size-rq1}
\begin{tabular}{@{}l rr rr rr@{}}
\toprule
 & \multicolumn{2}{c}{UA-Q} & \multicolumn{2}{c}{H} & \multicolumn{2}{c}{H-Q-Chain}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Family & var. & coupl. & var. & terms & var. & coupl.\\
\midrule
""" + "\n".join(a_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")

# Table B: decrease in % under DA and LP, per instance, then averaged per family
piv = d.pivot_table(index=["instance", "fam"], columns="config", values=[f"{m}_{w}" for m, w in COLS])
dec = {}
for cfg in ("da", "lp"):
    for m, w in COLS:
        base, red = piv[(f"{m}_{w}", "none")], piv[(f"{m}_{w}", cfg)]
        dec[f"{cfg}_{m}_{w}"] = 100 * (1 - red / base.where(base > 0))
dec = pd.DataFrame(dec).groupby(level="fam").mean()


def pct(v):
    if v != v: return "---"
    if v == 0: return "0"
    if v < 1: return "$<$1"
    if 99.5 <= v < 100: return "$>$99"           # never rounded up to 100: a reduced model keeps some of its variables
    return f"{v:.0f}"


b_rows = []
for fam, label in TABLE_FAMILIES:
    r = dec.loc[fam]
    b_rows.append(f"{label} ({int(count[fam])}) & " + " & ".join(pct(r[f'lp_{m}_{w}']) for m, w in COLS) + "\\\\")   # NDGR
(OUT / "tab-size-reduction.tex").write_text(r"""\begin{table}[tbp]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Decrease of the model sizes of \cref{tab:size-rq1} under NDGR (\cref{sec:dual}), in percent, computed per instance
and averaged per family (number of instances in parentheses). For H, the couplings column counts its interaction terms.}
\label{tab:size-reduction}
\begin{tabular}{@{}l rr rr rr@{}}
\toprule
 & \multicolumn{2}{c}{UA-Q} & \multicolumn{2}{c}{H} & \multicolumn{2}{c}{H-Q-Chain}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Family & var. & coupl. & var. & terms & var. & coupl.\\
\midrule
""" + "\n".join(b_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
(OUT / "tab-size.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False))
