"""One entry point for reproducing the paper (run from the repository root, any operating system).

    python reproduce.py fetch           download the published benchmark instances and check their SHA-256
                                        (options: --check, --root DIR; see scripts/fetch_instances.py)
    python reproduce.py tables          Level A: every table and figure of the paper from the archived results (minutes)
    python reproduce.py verify          compare the regenerated tables with the manuscript (tex/main_v4.tex)
    python reproduce.py level-a         tables, then verify

Level A needs only Python and requirements.txt. The experiments themselves (Level B: instances, reduction, Gurobi,
annealing, QAOA simulation) and new hardware runs (Level C) are described step by step in REPRODUCE.md.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# Level A: script -> what it regenerates (inputs are listed in docs/PAPER_MAP.md)
TABLES = [
    ("scripts/size_table.py", "model sizes without and with reduction (tab:size-rq1, tab:size-reduction)"),
    ("scripts/summary_tables.py", "solution quality (tab:gap, tab:prob, tab:pathways, tab:reduction-effect, tab:weights)"),
    ("scripts/lambda_chart.py", "penalty scan (fig:lambda, panel a)"),
    ("scripts/coef_range.py", "coefficient ranges of the QUBO models (fig:lambda, panel b)"),
    ("scripts/depth_plot.py", "QAOA depth (fig:depth)"),
    ("scripts/hardware_results.py", "consolidated hardware results (data/hardware/hardware_results.csv)"),
    ("scripts/hardware_tables.py", "hardware tables (tab:tiny-resources, tab:tiny-quality, tab:hw-resources, tab:ibm)"),
    ("scripts/hw_gaps.py", "optimality gaps on hardware (tab:hw-gaps)"),
]


def run(script, *args):
    print(f"\n[reproduce] python {script} {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, script), *args], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[reproduce] {script} failed with exit code {r.returncode}")


def tables():
    for script, what in TABLES:
        print(f"\n[reproduce] --- {what}")
        run(script)
    print("\n[reproduce] tables in data/tables/, figures in figures/")


def verify(extra):
    run("scripts/verify_tables.py", *extra)


def main():
    cmd, extra = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "fetch":
        run("scripts/fetch_instances.py", *extra)
    elif cmd == "tables":
        tables()
    elif cmd == "verify":
        verify(extra)
    elif cmd == "level-a":
        tables()
        verify(extra)
    else:
        print(__doc__)
        sys.exit(0 if cmd in ("", "-h", "--help") else 1)


if __name__ == "__main__":
    main()
