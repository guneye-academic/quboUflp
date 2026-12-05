"""Solution quality of plain QAOA against the circuit depth p on the tiny set (Section 5.6.4): one box per depth, pooling
UA-R-Q and the five assignment-free models over the eight tiny instances.

    python scripts/depth_plot.py

Reads data/qaoa_depth_p6.csv (launch profile QAOA-D, p = 1..6), or, until it exists, data/qaoa_depth_tiny.csv (keeping the
latest row per instance, model and depth). Solution quality is the expected gap of the feasible samples to the optimum, in %,
i.e. the mean gap of the result tables. Writes figures/qaoa_depth.pdf (and .png) and copies the PDF to tex/figures.
"""
import os
import shutil
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = {"assignment_exact_reduced": "UA-R-Q", "chain_full": "H-Q-Chain", "rosenberg_full": "H-Q-Ros",
          "chain_sparsified_lp": "H-R-Q", "hubo_full": "H", "hubo_sparsified": "H-R"}


def load():
    for name in ("qaoa_depth_p6.csv", "qaoa_depth_tiny.csv"):
        path = os.path.join(ROOT, "data", name)
        if os.path.exists(path):
            d = pd.read_csv(path)
            d = d[d.model.isin(MODELS) & d.instance.str.startswith("tiny")]
            d = d.drop_duplicates(["instance", "model", "p"], keep="last")      # a rerun appended to the file: keep the latest
            d["gap"] = 100 * (d.feasible_expectation_ratio - 1)
            return d, name
    raise SystemExit("no depth results: run the launch profile QAOA-D first")


def main():
    d, name = load()
    ps = sorted(d.p.unique())
    data = [d[d.p == p].gap.values for p in ps]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.boxplot(data, positions=ps, widths=0.55, showfliers=True, patch_artist=True,
               boxprops=dict(facecolor="#dce6f1", edgecolor="#2f4b7c"), medianprops=dict(color="#c0392b", linewidth=1.6),
               whiskerprops=dict(color="#2f4b7c"), capprops=dict(color="#2f4b7c"),
               flierprops=dict(marker="o", markersize=3, markerfacecolor="#7f7f7f", markeredgecolor="none"))
    ax.set_ylim(bottom=0)                       # linear: several models reach a gap of exactly 0 at small registers
    ax.set_xticks(ps); ax.set_xlabel("QAOA depth $p$")
    ax.set_ylabel("expected gap of feasible samples (%)")
    ax.grid(axis="y", which="major", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures"); os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"qaoa_depth.{ext}"), dpi=200)
    tex = os.path.join(ROOT, "tex", "figures"); os.makedirs(tex, exist_ok=True)
    shutil.copy(os.path.join(out, "qaoa_depth.pdf"), tex)
    summary = d.groupby("p").gap.describe()[["count", "25%", "50%", "75%"]]
    print(f"[depth] {name}: {len(d)} results, {d.model.nunique()} models, {d.instance.nunique()} instances")
    print(summary.round(2).to_string())
    print(f"[depth] wrote figures/qaoa_depth.pdf, .png and tex/figures/qaoa_depth.pdf")


if __name__ == "__main__":
    main()
