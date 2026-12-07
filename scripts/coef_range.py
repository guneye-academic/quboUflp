"""Coefficient range log2(rho) of the QUBO models (Section 5.6.2, paragraph "Coefficient range").

rho is defined in Section 3 ("Coefficient precision"): the largest Ising coefficient |h| or |J| divided by the smallest
positive cost increment or opening cost. The pipeline writes it as `precision_ratio` into every model_sizes.csv
(src/QuboUflp/Experiments/ModelSizes.cs). This script collects the values of the paper's instance sets and prints the
numbers quoted in the text; it writes data/tables/coef-range.csv (one row per instance and model).

    python scripts/coef_range.py

Models: UA-Q-Gen, UA-Q-Opt, UA-Q-Exact (assignment QUBO with the three penalty rules), H-Q-Chain (chain quadratization
on the full lists) and H-R-Q (on the lists reduced by NDGR; the LP runs, and on the Gap classes the dual-ascent run, as in
scripts/summary_tables.py). UA-Q-Opt is built in ModelSizes with P = 0.5 UB, the heuristic upper bound in place of the
optimum; the script also prints by how much this can overstate log2(rho) (log2 of the largest UB/OPT).
On the Koerkel-Ghosh set the assignment QUBOs exist only for the three instances with 250 facilities, so every model is
compared on those three.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "data" / "pipeline"
OUT = ROOT / "data" / "tables" / "coef-range.csv"
FIG = ROOT / "figures" / "coef_range.pdf"
SETS = ["tiny", "small", "orlib", "gap", "kg"]


def dataset(inst):
    if inst.startswith("tiny"): return "tiny"
    m = re.match(r"(?:gap[ABC]|unif)_n\d+_m(\d+)_", inst)
    if m: return "small" if m.group(1) in ("12", "16") else None
    if inst.startswith("cap"): return "orlib"
    if re.search(r"Gap[ABC]", inst): return "gap"
    if inst.startswith("ga"): return "kg"
    return None


def read(runs):
    d = pd.concat([pd.read_csv(PIPE / r / "model_sizes.csv") for r in runs]).drop_duplicates(["instance", "model"])
    d["set"] = d.instance.map(dataset)
    return d[d.set.notna()]


def plot(a):
    """Panel (b) of fig:lambda. Same size and fonts as scripts/lambda_chart.py's panel (a), so the two panels sit side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    labels = [("tiny", "Tiny"), ("small", "Small"), ("orlib", "ORLIB"), ("gap", "Gap"), ("kg", "KG")]
    models = [("H-Q-Chain", "#f47230", "^", True), ("H-R-Q", "#f47230", "*", True),        # chain models: orange
              ("UA-Q-Opt", "#84b9f3", "D", True), ("UA-Q-Exact", "#2370cd", "o", True),    # assignment QUBOs: one blue
              ("UA-Q-Gen", "#0e3d7e", "s", True)]                                          # ramp, light to dark
    offset = dict(zip([m[0] for m in models], [-0.3, -0.15, 0.0, 0.15, 0.3]))
    ink, ink2 = "#191919", "#666666"

    def style(col, mk, filled):
        if mk == "*":                                               # H-R-Q: a small star, so it does not hide H-Q-Chain
            return dict(ms=4.5, mfc=col, mec=col, mew=0.4)
        return dict(ms=5, mfc=col if filled else "white", mec="white" if filled else col, mew=0.8 if filled else 1.4)

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for r, (key, label) in enumerate(labels):
        d = a[a.set == key]
        st = d.groupby("M").log2_rho.agg(["median", "min", "max"])
        lo, hi = st.loc["H-Q-Chain", "median"], st.loc["UA-Q-Exact", "median"]
        ax.add_patch(plt.Rectangle((lo, r - 0.4), hi - lo, 0.8, color="#f0f0f0", lw=0, zorder=0))
        for name, col, mk, filled in models:
            y = r + offset[name]
            ax.plot([st.loc[name, "min"], st.loc[name, "max"]], [y, y], color=col, lw=1.0, zorder=2)
            ax.plot(st.loc[name, "median"], y, marker=mk, ls="none", zorder=3, **style(col, mk, filled))
        ax.text(-0.8, r, f"{label} ({d.instance.nunique()})", ha="right", va="center", color=ink, fontsize=8)
    ax.set_yticks([])
    ax.set_ylim(len(labels) - 0.5, -0.55)
    ax.set_xlim(0, 36)
    ax.set_xticks(range(0, 37, 10))
    ax.tick_params(labelsize=8)
    ax.set_xlabel(r"coefficient range $\log_2\rho$ (bits)", fontsize=9)
    ax.grid(axis="x", color="#e6e6e6", lw=0.7, zorder=-1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], marker=mk, color=col, lw=1.0, label=name, **style(col, mk, filled))
               for name, col, mk, filled in models]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1.6, columnspacing=0.8, handletextpad=0.3)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.82, bottom=0.15)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    if (ROOT / "tex").is_dir():                                     # the manuscript's copy, when the tex folder is present
        (ROOT / "tex" / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / "tex" / "figures" / "coef_range.pdf")


full = read(["c1a_ilp", "c2_dsa_tiny", "c2_dsa_kg"])                         # dual-ascent runs: full models
lp = read(["c1b_lp_small", "c1b_lp_tier1", "c2_dsa_tiny_lp", "final_heur_kg_P"])  # NDGR (LP) runs: reduced models
names = {"assignment_generic": "UA-Q-Gen", "assignment_fraction50": "UA-Q-Opt", "assignment_exact": "UA-Q-Exact",
         "chain_full": "H-Q-Chain"}
a = full[full.model.isin(names)].assign(M=lambda d: d.model.map(names))
hrq = pd.concat([lp[(lp.model == "chain_sparsified") & (lp.set != "gap")],
                 full[(full.model == "chain_sparsified") & (full.set == "gap")]]).assign(M="H-R-Q")
a = pd.concat([a, hrq], ignore_index=True)
a = a[a.precision_ratio.notna()].copy()
a["log2_rho"] = np.log2(a.precision_ratio)
common_kg = set(a[(a.set == "kg") & (a.M == "UA-Q-Exact")].instance)        # instances with every model
a = a[(a.set != "kg") | a.instance.isin(common_kg)].copy()
a["largest"] = np.where(a.ising_max_h >= a.ising_max_j, "h", "J")
OUT.parent.mkdir(parents=True, exist_ok=True)
a[["set", "instance", "M", "vars", "couplings", "ising_max_h", "ising_max_j", "resolution", "log2_rho", "largest"]] \
    .sort_values(["set", "instance", "M"]).to_csv(OUT, index=False)

p = a.pivot_table(index=["set", "instance"], columns="M", values="log2_rho")
order = ["UA-Q-Gen", "UA-Q-Opt", "UA-Q-Exact", "H-Q-Chain", "H-R-Q"]
print("instances per set and model:")
print(a.groupby(["set", "M"]).instance.nunique().unstack()[order].reindex(SETS).to_string())
print("\nmedian log2(rho):")
print(p.groupby("set").median()[order].reindex(SETS).round(1).to_string())
diff = pd.DataFrame({"Gen - Exact": p["UA-Q-Gen"] - p["UA-Q-Exact"], "Opt - Exact": p["UA-Q-Opt"] - p["UA-Q-Exact"],
                     "Exact - Chain": p["UA-Q-Exact"] - p["H-Q-Chain"], "H-R-Q - Chain": p["H-R-Q"] - p["H-Q-Chain"]})
print("\nper-instance differences (bits): median per set, and min/max:")
print(diff.groupby("set").agg(["median", "min", "max"]).reindex(SETS).round(1).to_string())
ua = p[["UA-Q-Gen", "UA-Q-Opt", "UA-Q-Exact"]].min(axis=1)
both = ua.notna()
print(f"\nH-Q-Chain below all three assignment QUBOs on {(p['H-Q-Chain'][both] < ua[both]).sum()} of {both.sum()} instances")
print("\nlargest Ising coefficient (h = linear, J = coupling):")
print(pd.crosstab(a.M, [a.set, a.largest]).reindex(order).to_string())
print(f"\nlargest factor of the generic weight: {2 ** diff['Gen - Exact'].groupby('set').median().max():,.0f}")

ilp = pd.read_csv(PIPE / "c1a_ilp" / "exact_runs.csv").query("model == 'ilp'").set_index("instance").value
ub = a.drop_duplicates("instance").set_index("instance")
ratio = (ub.ub / ilp.reindex(ub.index)).dropna()
print(f"UA-Q-Opt with UB in place of OPT overstates log2(rho) by at most {np.log2(ratio.max()):.2f} bits")
plot(a)
print(f"wrote {OUT} and {FIG}")
