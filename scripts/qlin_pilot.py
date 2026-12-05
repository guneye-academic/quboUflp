"""Summary of the PreQLinearize pilot (profiles QLIN 1-4): Gurobi on the QUBO models under the four settings.

Run from the repository root after the four profiles:   python scripts/qlin_pilot.py
Reads data/pipeline/qlin_{auto,0,1,2}/exact_runs.csv; prints, per instance and model, for every setting:
status, incumbent gap to the ILP optimum (%), bound / OPT, and seconds.
"""
import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TAGS = [("qlin_auto", "-1 auto"), ("qlin_0", "0 quadratic"), ("qlin_1", "1 strong"), ("qlin_2", "2 compact")]

rows = []
for tag, label in TAGS:
    path = os.path.join(ROOT, "data", "pipeline", tag, "exact_runs.csv")
    if not os.path.exists(path):
        print(f"missing {path} (run the profile first)")
        continue
    d = pd.read_csv(path)
    opt = d[d.model == "ilp"].set_index("instance").value
    for _, r in d[d.model.isin(["assignment_exact", "chain_full"])].iterrows():
        o = opt.get(r.instance)
        rows.append(dict(instance=r.instance, model=r.model, setting=label, status=r.status,
                         gap=100 * (r.true_cost_of_argmin - o) / o if o else float("nan"),
                         bound_over_opt=r.bound / o if o else float("nan"), seconds=r.seconds))
if rows:
    D = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for model in ["assignment_exact", "chain_full"]:
        print(f"\n=== {model}: incumbent gap to OPT (%) | bound/OPT | seconds | status")
        x = D[D.model == model]
        t = x.pivot_table(index="instance", columns="setting",
                          values=["gap", "bound_over_opt", "seconds"], aggfunc="first")
        print(t.round(3).to_string())
        print(x.pivot_table(index="instance", columns="setting", values="status", aggfunc="first").to_string())
