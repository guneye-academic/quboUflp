"""Chart of the lambda scan (QuboUflp lambda-scan -> data/lambda_scan.csv).

x: deviation of the penalty weights from the theorem's value, (lambda - 1) * 100 %;
y: share of instances whose QUBO minimizer (exact, Gurobi) is infeasible for its own model:
   assignment QUBO  - the minimizer violates an assignment or linking constraint;
   quadratized model - the minimizer violates an AND gadget (w != product). With every gadget satisfied the energy
                      equals F(y) >= OPT, so a minimum below OPT proves a violated gadget.
Two lines, one per model, pooled over the instances on which BOTH models were solved (the assignment QUBO does not
close on ORLIB, so ORLIB is left out of the chart and reported in the text). Only solves that Gurobi closed are used.
Writes figures/lambda_scan.pdf (and tex/figures/lambda_scan.pdf when tex/ exists) and prints the pooled values and the thresholds.

Run from the repository root:   python scripts/lambda_chart.py
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(os.path.join(ROOT, "data", "lambda_scan.csv"))
    closed = d.status.astype(str).str.upper().eq("OPTIMAL")
    if (~closed).any():
        print(f"[lambda-chart] {int((~closed).sum())} solves not closed by Gurobi are left out")
    d = d[closed].copy()
    tol = 1e-5 * (1 + d.opt.abs())
    d["infeasible"] = np.where(d.model == "assignment", 1 - d.minimizer_feasible, (d.qubo_min < d.opt - tol).astype(int))
    common = set(d[d.model == "assignment"].instance) & set(d[d.model == "quadratized"].instance)
    c = d[d.instance.isin(common)].copy()
    c["dev"] = (c["lambda"] - 1.0) * 100.0
    # no theorem numbers in the figure: the caption names the theorems, so renumbering cannot make it stale
    style = {"assignment": ("Assignment QUBO, exact weights", "#606060", "o"),
             "quadratized": ("Quadratized model, exact weights", "#2c7fb8", "s")}
    fig, ax = plt.subplots(figsize=(3.4, 3.0))     # half the text width, beside coef_range.py's panel (b)
    for model, (lab, col, mk) in style.items():
        agg = c[c.model == model].groupby("dev").infeasible.mean() * 100
        ax.plot(agg.index, agg.values, marker=mk, color=col, lw=1.5, ms=5, label=lab)
        print(f"[lambda-chart] {model:12s} % infeasible by lambda: " +
              ", ".join(f"{1 + x / 100:.2f}:{v:.1f}" for x, v in agg.items()))
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.text(2.5, 12, "theorem's\nweight", fontsize=8, va="center")
    ax.set_xlabel("deviation from the theorem's weights (%)", fontsize=9)
    ax.set_ylabel("instances with an infeasible\nQUBO minimizer (%)", fontsize=9)
    ax.set_ylim(-2, 50)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False, title=f"{len(common)} instances, each solved to optimality",
              title_fontsize=7, labels=["Assignment QUBO", "Quadratized model"])
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "lambda_scan.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    if os.path.isdir(os.path.join(ROOT, "tex")):                    # the manuscript's copy, when the tex folder is present
        os.makedirs(os.path.join(ROOT, "tex", "figures"), exist_ok=True)
        fig.savefig(os.path.join(ROOT, "tex", "figures", "lambda_scan.pdf"))
    print(f"[lambda-chart] {len(common)} common instances; figure -> {out}")


if __name__ == "__main__":
    main()
