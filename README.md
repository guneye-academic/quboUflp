# QuboUflp: assignment-free formulations and exact problem reduction for quantum optimization of the UFLP

Code, instances and results of the paper

> E. Güney, *Assignment-free formulations and exact problem reduction for quantum optimization of the uncapacitated
> facility location problem*, submitted to Mathematical Programming Computation.

## Reproducing the paper in three commands

```
python -m pip install -r requirements.txt
python reproduce.py fetch          # optional for this step: the published benchmark instances, checked by SHA-256
python reproduce.py level-a        # every table and figure from the archived results, compared with the manuscript
```

`level-a` needs only Python and ends with `[verify] 12 tables identical, 0 differ`. Rerunning the experiments
themselves (Gurobi, simulated annealing, QAOA simulation) and new quantum hardware runs are described step by step in
**[REPRODUCE.md](REPRODUCE.md)**; `docs/PAPER_MAP.md` lists, for every table and figure, the script and the data behind it.

## What the code does

The uncapacitated facility location problem (UFLP) is written as an unconstrained polynomial in the facility variables
only, so that quantum solvers need no assignment variables and no constraint penalties. The code builds this model and
its quadratizations, reduces them exactly with the dual-based preprocessing NDGR, and solves them with an exact solver,
simulated annealing and QAOA, next to the classical assignment QUBO.

| Paper | Code |
|---|---|
| assignment QUBO with exact, generic and OPT-based penalty weights (UA-Q, UA-Q-Gen, UA-Q-Opt; reduced: UA-R-Q) | `src/QuboUflp/Qubo/AssignmentModel.cs` |
| assignment-free HUBO on full and reduced lists (H, H-R) | `src/QuboUflp/Qubo/PolynomialModel.cs` |
| chain quadratization with one-sided AND gadgets (H-Q-Chain, H-R-Q) | `src/QuboUflp/Qubo/ChainModel.cs` |
| Rosenberg's greedy quadratization (H-Q-Ros) | `src/QuboUflp/Qubo/RosenbergModel.cs` |
| NDGR: bound-free rule, dual ascent, LP dual, pair tests, primal heuristic | `src/QuboUflp/Dual/` |
| Gurobi on the integer program and on every QUBO (Gurobi-Q) | `src/QuboUflp/Solvers/GurobiSolver.cs` |
| PB-SA, simulated annealing on QUBOs and HUBOs | `src/QuboUflp/Solvers/PolynomialAnnealer.cs` |
| D-Wave SA (`dwave-samplers`) on the QUBOs | `quantum/anneal_qubo.py` |
| QAOA in exact simulation | `quantum/qaoa_models.py`, `quantum/qaoa_hubo.py`, `quantum/common.py` |
| tiny-instance comparison and hardware runs (ibm_fez, EQE1, PIAST-Q) | `quantum/tiny_compare.py`, `quantum/tiny_hardware.py`, `quantum/hardware_campaign.py`, `quantum/hardware_runner.py`, `quantum/backend_lrz.py`, `quantum/backend_piastq.py` |
| tables, figures, checks | `scripts/`, `reproduce.py` |

## Layout

```
QuboUflp/
├── README.md, REPRODUCE.md, LICENSE, CITATION.cff
├── requirements.txt        Python packages (requirements-piastq.txt: the PIAST-Q runs only)
├── reproduce.py            fetch | tables | verify | level-a
├── src/QuboUflp.sln        C# (.NET 8): dotnet build src/QuboUflp.sln -c Release
│   └── QuboUflp/
│       ├── Program.cs      command-line interface (no arguments: a seconds-long self-test)
│       ├── Model/          instances, readers, generators
│       ├── Dual/           dual ascent, NDGR, pair tests
│       ├── Qubo/           assignment QUBO, HUBO, chain and Rosenberg quadratizations
│       ├── Solvers/        Gurobi, PB-SA, facility search
│       ├── Experiments/    pipeline, exports, size table, penalty scan, generators, hardware front end
│       ├── Io/             CSV writer, downloader, repository paths
│       └── Properties/launchSettings.json   one Visual Studio launch profile per experiment
├── quantum/                Python: annealing, QAOA simulation, hardware runs
├── scripts/                Python: tables, figures, verification, instance download
├── data/                   instances, results, hardware runs (see data/README.md)
├── figures/                figures written by the scripts
├── tex/                    the manuscript (main_v4.tex), read by reproduce.py verify
└── docs/PAPER_MAP.md       table and figure -> script -> data
```

## Requirements

Level A: Python 3.12 and `requirements.txt` (Qiskit >= 2.4 to read the archived circuit files); about 0.6 GB of disk
with the Python environment. Level B, in addition: .NET 8 SDK and Gurobi 12.0 with a licence (`GUROBI_HOME` set), and
3.2 GB for the exported models. Level C: accounts on the quantum devices
(REPRODUCE.md, Section 5). Every random draw takes an explicit seed; CSV files are written in the invariant culture.

## Licence and citation

MIT licence (`LICENSE`). Please cite the paper above when using the code or the generated instances.
