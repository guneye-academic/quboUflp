# Reproducing the results

This guide reproduces every table and figure of

> E. Güney, *Assignment-free formulations and exact problem reduction for quantum optimization of the uncapacitated
> facility location problem*, submitted to Mathematical Programming Computation.

It is organized in three levels. Each step gives the command, its run time on the author's machine, its output and
the part of the paper it feeds. `docs/PAPER_MAP.md` lists the same mapping from the paper's side.

| Level | What it does | Needs | Time |
|---|---|---|---|
| **A** | rebuilds every table and figure from the archived results in `data/`, and checks them against the manuscript | Python | minutes |
| **B** | reruns the experiments: instances, reduction, Gurobi, simulated annealing, QAOA simulation | .NET 8, Gurobi 12, Python | hours to days |
| **C** | new runs on quantum hardware | accounts and QPU time | minutes of QPU time |

Run every command **from the repository root**. Commands are shown for Windows `cmd`; on Linux or macOS use `/` in paths
and run the C# program with `dotnet src/QuboUflp/bin/Release/net8.0/QuboUflp.dll`. Times are wall-clock times on a
Windows 11 laptop (Intel Core i7, 2.88 GHz, 16 GB RAM) with Gurobi at its default thread setting.

---

## 1. Setup

| Component | Version used | Needed for |
|---|---|---|
| Python | 3.12 | Levels A, B, C |
| Python packages | `requirements.txt` (pinned to the versions of the paper; Qiskit >= 2.4 is required to read the archived circuit files); `requirements-piastq.txt` for the PIAST-Q runs only | Levels A, B, C |
| .NET SDK | 8 | Level B (the C# program: instances, models, reduction, Gurobi, PB-SA, exports) |
| Gurobi | 12.0 with a licence, `GUROBI_HOME` set (the installer sets it) | Level B |

Disk space, measured on a fresh clone (Windows, December 2026):

| Part | Size |
|---|---|
| repository (clone, including the git history, after `level-a`) | about 40 MB |
| Python environment `.venv` from `requirements.txt` | 0.53 GB |
| instances fetched by `reproduce.py fetch` (`data/raw/`, including the cached archives) | 24 MB |
| **Level A in total** (clone, `.venv`, fetched instances) | **0.59 GB** |
| Level B, in addition: model bundles exported by the pipeline (`data/export/`) | 3.2 GB |

Level B also needs the .NET 8 SDK and Gurobi, installed outside the repository; the PIAST-Q runs need a second Python environment
(`requirements-piastq.txt`).

```bat
:: Python environment (once)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

:: C# program (once; Level B only)
dotnet build src\QuboUflp.sln -c Release

:: shorthands used below (in every new cmd window)
set PY=.venv\Scripts\python.exe
set QU=src\QuboUflp\bin\Release\net8.0\QuboUflp.exe
set QUBOUFLP_PYTHON=%CD%\.venv\Scripts\python.exe
```

`QUBOUFLP_PYTHON` is the interpreter the C# program calls for its Python steps (annealing, QAOA, hardware); `--python
PATH` on a command overrides it. The Visual Studio launch profiles in `src/QuboUflp/Properties/launchSettings.json` hold
the same commands as this guide; each profile name starts with the section of this guide and carries the run tag (for
example `4.2 | C1a [c1a_ilp]: ...`). They find Python through `QUBOUFLP_PYTHON` (set it once for your user, e.g. with
`setx QUBOUFLP_PYTHON C:\path\to\.venv\Scripts\python.exe`, and restart Visual Studio); the few profiles that run a
Python script directly use `.venv` in the repository root, and the PIAST-Q profiles `.venv-piastq` (Section 5.2).

**Quick checks.** `%QU%` without arguments runs a self-test: a seeded 15 x 8 instance, the dual ascent, random checks of
the identities of the paper (assignment-free objective, chain quadratization at its optimal auxiliaries, sparsified
model, assignment QUBO) and simulated annealing on every model; it takes seconds. A short end-to-end run of the
pipeline on two small instances takes minutes:

```bat
%QU% pipeline --tag smoke --maxm 13 --K 3 --time 60 --reads 50 --sweeps 100 --p "1 2" --restarts 2 --shots 300 data\raw\hard\gapA_n24_m12_k3_s1000.txt data\raw\hard\gapC_n12_m12_k3_s1011.txt
```

---

## 2. Instances

| Set | Paper | In the repository | How to obtain |
|---|---|---|---|
| OR-Library cap71-cap134 (12) | Sections 5.1, 5.7 | no | `%PY% reproduce.py fetch` |
| Kochetov-Ivanenko Gap-A/B/C, first 10 of each (30) | Section 5.1 | no | `%PY% reproduce.py fetch` |
| Koerkel-Ghosh ga250a/b/c-1, ga500a/b/c-1 (6) | Section 5.1 | no | `%PY% reproduce.py fetch` |
| Generated small instances, m = 12 and 16 (40) | Section 5.1 | yes, `data/raw/hard/` | generator: `data/raw/hard/README.md` |
| Tiny instances tinyA-tinyH (8) | Sections 5.1, 5.7 | yes, `data/tiny/` | generator: `data/tiny/README.md` |

`reproduce.py fetch` downloads the published files from OR-Library and UflLib (about 20 MB) into `data/raw/` and checks
each against the SHA-256 of the file used in the paper (`data/instances.sha256`); `--check` only checks. Level A does
not need the instances. The experiments read the instance lists `data/bench_*.lst`; `bench_hard.lst` lists all 60
generated instances, of which the runs keep the 40 with m <= 16 through `--maxm 17`.

---

## 3. Level A: tables and figures from the archived results

```bat
%PY% reproduce.py level-a
```

This runs the seven scripts below, writes the LaTeX table bodies to `data/tables/` and the figures to `figures/`, and
then compares every regenerated table with the manuscript (`tex/main_v4.tex`; another copy with `--tex PATH`). The last
line should read `[verify] 12 tables identical, 0 differ`. `%PY% reproduce.py tables` and `%PY% reproduce.py verify`
run the two halves.

| Script | Regenerates | From |
|---|---|---|
| `scripts/size_table.py` | tab:size-rq1, tab:size-reduction | `data/size_table.csv` |
| `scripts/summary_tables.py` | tab:gap, tab:prob, tab:pathways, tab:reduction-effect, tab:weights (and the workbook `summary_by_dataset.xlsx`) | `data/pipeline/*`, `data/qaoa_models_runs.csv` |
| `scripts/lambda_chart.py` | fig:lambda, panel (a) | `data/lambda_scan.csv` |
| `scripts/coef_range.py` | fig:lambda, panel (b), and the coefficient ranges quoted in Section 5.6.2 | `precision_ratio` in `data/pipeline/*/model_sizes.csv` |
| `scripts/depth_plot.py` | fig:depth | `data/qaoa_depth_p6.csv` |
| `scripts/hardware_results.py` | `data/hardware/hardware_results.csv` | the analyses of every hardware run in `data/hardware/` |
| `scripts/hardware_tables.py` | tab:tiny-resources, tab:tiny-quality, tab:hw-resources, tab:ibm | `hardware_results.csv`, `data/tiny/tiny_*/` |
| `scripts/hw_gaps.py` | tab:hw-gaps | raw counts in `data/hardware/*/`, models in `data/hardware/bundles/` |

Tables 1-4 (literature, model sizes, the worked example, the design), the device table and the tiny instance data are
written by hand; Figures 1-3 are TikZ drawings in the manuscript.

---

## 4. Level B: rerunning the experiments

Each run of the C# `pipeline` command writes to `data/pipeline/<tag>/` (`exact_runs.csv`, `anneal_runs.csv`,
`psa_runs.csv`, `model_sizes.csv`, as applicable); the archived folders of the paper carry the same tags, so a rerun
overwrites them and Level A then tables the new results. Gurobi times, and through the time limits some incumbents,
depend on the machine; the samplers are seeded.

**Names.** The code and the result files use internal model names; the paper's names are:

| Paper | Code (`--exact-models`, `--anneal-models`, `--psa-models`, result files) |
|---|---|
| UA-Q (UA-Q-Exact) | `assignment_exact` |
| UA-Q-Gen | `assignment_generic` |
| UA-Q-Opt | `assignment_half_opt` |
| UA-R-Q | `assignment_exact_reduced` |
| H | `hubo_full` |
| H-R | `hubo_sparsified` |
| H-Q-Chain | `chain_full` |
| H-Q-Ros | `rosenberg_full` |
| H-R-Q | `chain_sparsified` (with `--reduction ndgr`; `chain_sparsified_lp` in the QAOA files) |
| NDGR | `--reduction ndgr` (also accepted: `lp`) |
| NDGR-fast, the near-linear variant (Section 5.6.1) | `--reduction ndgr-fast` (also accepted: `da`, `linear`, the default) |
| Gurobi-Q | the exact runs on the QUBO models; Gurobi on the integer program is `ilp` |
| D-Wave SA, PB-SA | the samplers of `anneal_runs.csv` and `psa_runs.csv` |

The archived folders use the earlier names in their tags: `_L` and `linear` for NDGR-fast, `_P` and `lp` for NDGR. The
commands below are the ones that produced the archived folders, written with the paper's reduction names. `--K` and
the `upper_K11` model belong to truncated models that the paper does not use; the runs that list them write extra rows
that no table reads. Likewise the `m0` rows of Final 3, 4 and 7.

### 4.1 Model sizes (Section 5.2: tab:size-rq1, tab:size-reduction)

| Command | Time | Output |
|---|---|---|
| `%QU% size-table @data\bench_tiny.lst @data\bench_hard.lst @data\bench_tier1.lst` | minutes | `data/size_table.csv` |

The sizes of UA-Q are counted analytically, those of H and H-Q-Chain on the built models, without reduction and with
NDGR-fast and NDGR. `scripts/size_table.py` (Level A) pools them per family.

### 4.2 Reference optima and Gurobi on the QUBOs (Sections 5.3-5.6: tab:gap, tab:reduction-effect, tab:weights)

| Run (tag) | Command | Time |
|---|---|---|
| `c1a_ilp`: Gurobi on the integer program, all sets | `%QU% pipeline --tag c1a_ilp --reduction ndgr-fast --exact-models ilp_only --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1.lst @data\bench_hard.lst @data\bench_tiny.lst` | ~1 h |
| `c1b_assign_tier1`: UA-Q-Gen, UA-Q-Opt, UA-Q on ORLIB, Gap, KG | `%QU% pipeline --tag c1b_assign_tier1 --qlinearize 1 --reduction ndgr-fast --exact-models "assignment_generic assignment_half_opt assignment_exact" --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1.lst` | 10-12 h |
| `c1b_free_tier1`: H-Q-Ros, H-Q-Chain on ORLIB, Gap, KG | `%QU% pipeline --tag c1b_free_tier1 --qlinearize 1 --reduction ndgr-fast --exact-models "rosenberg_full chain_full chain_sparsified" --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1.lst` | 6-8 h |
| `c1b_lp_tier1`: H-R-Q on ORLIB and KG | `%QU% pipeline --tag c1b_lp_tier1 --qlinearize 1 --reduction ndgr --upper-k 3 --exact-models chain_sparsified --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1_orlib_kg.lst` | 1-2 h |
| `c1b_small`: all QUBOs on the small and tiny sets | `%QU% pipeline --tag c1b_small --qlinearize 1 --reduction ndgr-fast --exact-models "assignment_generic assignment_half_opt assignment_exact rosenberg_full chain_full chain_sparsified" --maxm 17 --K 3 --time 120 --skip m0,qaoa,anneal @data\bench_hard.lst @data\bench_tiny.lst` | 1-3 h |
| `c1b_lp_small`: H-R-Q on the small and tiny sets | `%QU% pipeline --tag c1b_lp_small --qlinearize 1 --reduction ndgr --upper-k 3 --exact-models chain_sparsified --maxm 17 --K 3 --time 120 --skip m0,qaoa,anneal @data\bench_hard.lst @data\bench_tiny.lst` | minutes |
| `c1b_ros_kg250`: H-Q-Ros on KG 250 | `%QU% pipeline --tag c1b_ros_kg250 --qlinearize 1 --reduction ndgr-fast --exact-models rosenberg_full --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_kg250.lst` | 1-2 h |
| `c1b_qar_small`: UA-R-Q, small and tiny | `%QU% pipeline --tag c1b_qar_small --qlinearize 1 --reduction ndgr --upper-k 3 --exact-models assignment_exact_reduced --maxm 17 --K 3 --time 120 --skip m0,qaoa,anneal @data\bench_hard.lst @data\bench_tiny.lst` | < 1 h |
| `c1b_qar_tier1`: UA-R-Q, ORLIB, Gap, KG | `%QU% pipeline --tag c1b_qar_tier1 --qlinearize 1 --reduction ndgr --upper-k 3 --exact-models assignment_exact_reduced --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1.lst` | several h |

On the Gap classes NDGR and NDGR-fast give the same lists, so the H-R-Q values there come from `c1b_free_tier1`.
The `PreQLinearize` pilot of Section 5.1 (five instances, the settings -1, 0, 1, 2) is in `qlin_auto`, `qlin_0`,
`qlin_1`, `qlin_2`, made by the same command with `--tag qlin_X --qlinearize X --reduction ndgr-fast --exact-models
"assignment_exact chain_full" --maxm 1000 --K 3 --time 120 --skip m0,qaoa,anneal @data\bench_qlin_pilot.lst`
(`-1` for `qlin_auto`), and compared by `scripts/qlin_pilot.py`.

### 4.3 Simulated annealing (Sections 5.3-5.6: tab:gap, tab:prob, tab:pathways, tab:reduction-effect, tab:weights)

D-Wave SA (`dwave-samplers`, called through `quantum/anneal_qubo.py`) on the QUBOs; PB-SA (`Solvers/PolynomialAnnealer.cs`)
on the QUBOs and the HUBOs. Budgets: 500 reads x 1,000 sweeps (tiny, small), 100 x 1,000 (ORLIB, Gap), 20 x 200 (KG).

| Run (tag) | Command | Time |
|---|---|---|
| `c2_dsa_tier1` | `%QU% pipeline --tag c2_dsa_tier1 --reduction ndgr-fast --maxm 1000 --K 3 --reads 100 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models "assignment_generic assignment_half_opt rosenberg_full" @data\bench_tier1_orlib_gap.lst` | 1-2 h |
| `c2_dsa_kg` | `%QU% pipeline --tag c2_dsa_kg --reduction ndgr-fast --maxm 1000 --K 3 --reads 20 --sweeps 200 --skip exact,m0,qaoa,psa --anneal-models "assignment_generic assignment_half_opt rosenberg_full" @data\bench_tier1_kg.lst` | ~1 h |
| `c2_dsa_small` | `%QU% pipeline --tag c2_dsa_small --reduction ndgr-fast --maxm 17 --K 3 --reads 500 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models "assignment_generic assignment_half_opt rosenberg_full" @data\bench_hard.lst data\tiny\tinyA.txt data\tiny\tinyB.txt` | ~1 h |
| `c2_dsa_tiny` | `%QU% pipeline --tag c2_dsa_tiny --reduction ndgr-fast --maxm 17 --K 3 --reads 500 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models "assignment_generic assignment_half_opt assignment_exact rosenberg_full chain_full chain_sparsified" @data\bench_tiny.lst` | ~10 min |
| `c2_dsa_tiny_lp` | `%QU% pipeline --tag c2_dsa_tiny_lp --reduction ndgr --upper-k 3 --maxm 17 --K 3 --reads 500 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models chain_sparsified @data\bench_tiny.lst` | minutes |
| `c2_dsa_ros_kg250` | `%QU% pipeline --tag c2_dsa_ros_kg250 --reduction ndgr-fast --maxm 1000 --K 3 --reads 20 --sweeps 200 --skip exact,m0,qaoa,psa --anneal-models rosenberg_full @data\bench_kg250.lst` | 1-2 h |
| `c2_dsa_qar_small` | `%QU% pipeline --tag c2_dsa_qar_small --reduction ndgr --upper-k 3 --maxm 17 --K 3 --reads 500 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models assignment_exact_reduced @data\bench_hard.lst @data\bench_tiny.lst` | < 1 h |
| `c2_dsa_qar_tier1` | `%QU% pipeline --tag c2_dsa_qar_tier1 --reduction ndgr --upper-k 3 --maxm 1000 --K 3 --reads 100 --sweeps 1000 --skip exact,m0,qaoa,psa --anneal-models assignment_exact_reduced @data\bench_tier1_orlib_gap.lst` | 1-2 h |
| `c2_dsa_qar_kg` | `%QU% pipeline --tag c2_dsa_qar_kg --reduction ndgr --upper-k 3 --maxm 1000 --K 3 --reads 20 --sweeps 200 --skip exact,m0,qaoa,psa --anneal-models assignment_exact_reduced @data\bench_tier1_kg.lst` | ~1 h |
| `final_heur_L` (UA-Q, H-Q-Chain, ORLIB + Gap) | `%QU% pipeline --tag final_heur_L --reduction ndgr-fast --maxm 1000 --K 3,11 --time 300 --skip exact,qaoa --reads 100 --sweeps 1000 --anneal-models "chain_full chain_sparsified assignment_exact upper_K11" @data\bench_tier1_orlib_gap.lst` | 2-3 h |
| `final_heur_kg_L` (UA-Q, H-Q-Chain, KG) | `%QU% pipeline --tag final_heur_kg_L --reduction ndgr-fast --maxm 1000 --K 11 --time 600 --skip exact,qaoa --reads 20 --sweeps 200 --anneal-models "assignment_exact chain_full chain_sparsified upper_K11" @data\bench_tier1_kg.lst` | 1-2 h |
| `final_small_L` (small set, all QUBOs, with Gurobi) | `%QU% pipeline --tag final_small_L --reduction ndgr-fast --maxm 17 --K 2,3,4 --time 120 --skip qaoa --reads 500 --sweeps 1000 @data\bench_hard.lst` | 1-2 h |
| `final_heur_P` (H-R-Q, ORLIB) | `%QU% pipeline --tag final_heur_P --reduction ndgr --upper-k 3 --maxm 1000 --K 3 --time 300 --skip exact,m0,qaoa --reads 100 --sweeps 1000 --anneal-models chain_sparsified @data\bench_orlib.lst` | minutes |
| `final_heur_kg_P` (H-R-Q, KG) | `%QU% pipeline --tag final_heur_kg_P --reduction ndgr --upper-k 3 --maxm 1000 --K 11 --time 600 --skip exact,m0,qaoa --reads 20 --sweeps 200 --anneal-models chain_sparsified @data\bench_tier1_kg.lst` | ~1 h |
| `final_small_P` (H-R-Q, small set, with Gurobi) | `%QU% pipeline --tag final_small_P --reduction ndgr --upper-k 3 --exact-models chain_sparsified --maxm 17 --K 3 --time 120 --skip m0,qaoa --reads 500 --sweeps 1000 --anneal-models chain_sparsified @data\bench_hard.lst` | < 1 h |
| `c4_psa_small` (PB-SA, all models, small + tiny) | `%QU% pipeline --tag c4_psa_small --reduction ndgr --upper-k 3 --maxm 17 --K 3 --reads 500 --sweeps 1000 --skip exact,m0,qaoa,anneal --psa-models "assignment_generic assignment_half_opt assignment_exact hubo_full hubo_sparsified rosenberg_full chain_full chain_sparsified" @data\bench_hard.lst @data\bench_tiny.lst` | ~30 min |
| `c4_psa_tier1` (PB-SA, ORLIB + Gap) | the same with `--tag c4_psa_tier1 --maxm 1000 --reads 100 --sweeps 1000 ... @data\bench_tier1_orlib_gap.lst` | 3-6 h |
| `c4_psa_kg` (PB-SA, KG) | the same with `--tag c4_psa_kg --maxm 1000 --reads 20 --sweeps 200 ... @data\bench_tier1_kg.lst` | 1-1.5 h |
| `c4_psa_ros_kg250` | `%QU% pipeline --tag c4_psa_ros_kg250 --reduction ndgr --upper-k 3 --maxm 1000 --K 3 --reads 20 --sweeps 200 --skip exact,m0,qaoa,anneal --psa-models rosenberg_full @data\bench_kg250.lst` | 1-2 h |
| `c4_psa_qar_small`, `c4_psa_qar_tier1`, `c4_psa_qar_kg` | as `c4_psa_*` with `--psa-models assignment_exact_reduced` | < 1 h each |

### 4.4 QAOA in simulation (Sections 5.3-5.6: tab:gap, tab:prob, fig:depth)

Plain QAOA from the uniform state, angles optimized by Nelder-Mead on the exact expectation (8 random starts and the
interpolated angles of depth p-1), exact state-vector simulation, 2,000 samples for the best gap. Every model within 22
qubits is exported once, then simulated by `quantum/qaoa_models.py` (resumable: an interrupted run continues).

| Step | Command | Time | Output |
|---|---|---|---|
| export the models | `%QU% qaoa-export --max-qubits 22 @data\bench_qaoa.lst` | minutes | `data/qaoa_models/` |
| p = 1, 2: tiny, ORLIB, small m = 16 | `%PY% quantum\qaoa_models.py --include "^tiny\|^cap\|_m16_" --p 1 2 --restarts 8 --shots 2000 --resume` | up to ~7 h | `data/qaoa_models_runs.csv` |
| p = 1, 2: small m = 12 | `%PY% quantum\qaoa_models.py --include "_m12_" --p 1 2 --restarts 8 --shots 2000 --resume` | up to ~23 h | same file |
| p = 1, 2: UA-R-Q on the tiny set | `%PY% quantum\qaoa_models.py --include "^tiny" --models assignment_exact_reduced --p 1 2 --restarts 8 --shots 2000 --resume` | minutes | same file |
| depth sweep p = 1-6, tiny set (fig:depth) | `%PY% quantum\qaoa_models.py --include "^tiny" --models assignment_exact_reduced chain_full rosenberg_full chain_sparsified_lp hubo_full hubo_sparsified --p 1 2 3 4 5 6 --restarts 8 --shots 2000 --out data\qaoa_depth_p6.csv` | hours | `data/qaoa_depth_p6.csv` (delete it before a fresh run) |

In `cmd` the `|` inside the `--include` pattern needs the quotes shown (written `\|` in this table only).

### 4.5 Penalty weights (Section 3 and Section 5.6.2: fig:lambda)

| Command | Time | Output |
|---|---|---|
| `%QU% lambda-check @data\bench_tier1.lst @data\bench_hard.lst data\tiny\tinyA.txt data\tiny\tinyB.txt` | seconds | `data/lambda_check.csv`: the all-closed-string condition on all 110 instances |
| `%QU% lambda-scan --time 120 @data\bench_hard_m12.lst @data\bench_orlib.lst data\tiny\tinyA.txt data\tiny\tinyB.txt` | 2-3 h | `data/lambda_scan.csv`: Gurobi on the weights scaled by 0.1, ..., 1.0, 1.25 |

### 4.6 NDGR-fast against NDGR (Section 5.6.1)

The comparison uses runs listed above: the sizes of both variants in `data/size_table.csv`; Gurobi and D-Wave SA on
H-R-Q of both variants in `final_small_L` / `final_small_P` (small set) and `final_heur_L` / `final_heur_P` (ORLIB);
the exact runs `final_exact_L` and `final_exact_P`:

| Run (tag) | Command | Time |
|---|---|---|
| `final_exact_L` | `%QU% pipeline --tag final_exact_L --reduction ndgr-fast --maxm 1000 --K 2,3,5,11 --time 300 --skip m0,qaoa,anneal @data\bench_tier1.lst` | overnight |
| `final_exact_P` | `%QU% pipeline --tag final_exact_P --reduction ndgr --upper-k 3 --exact-models chain_sparsified --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1_orlib_kg.lst` | ~1 h |
| `final_exact_kg_new_L` | `%QU% pipeline --tag final_exact_kg_new_L --reduction ndgr-fast --exact-models "assignment_exact chain_full" --maxm 1000 --K 3 --time 300 --skip m0,qaoa,anneal @data\bench_tier1_kg.lst` | ~1.5 h |

### 4.7 The tiny comparison in simulation (Section 5.7: simulation columns of tab:tiny-quality)

| Command | Time | Output |
|---|---|---|
| `%QU% hardware tiny` | 30-60 min | `data/tiny/tiny_sim.csv`, angles `data/tiny/tiny_angles.jsonl` |

QAOA with the same optimizer and budget on UA-Q-Gen, UA-Q, H-Q-Chain, H and H-R at p = 1 and 2 for tinyA and tinyB.

---

## 5. Hardware

### 5.1 Level A: what is archived

Every hardware run of the paper is in the repository, so all hardware tables are regenerated without an account:

| Runs | Folder | Content |
|---|---|---|
| benchmark instances on ibm_fez (10 Nov 2026) | `data/hardware/ibm_p1/`, `ibm_batch2/` | `plan.json`, `circuits.qpy`, raw counts `counts_*.json`, analyses `counts_*_analysis.json` |
| benchmark instances on EQE1 (21 Nov 2026) | `data/hardware/iqm_p1/`, `iqm_p2/`, `iqm_rerun/` | the same |
| benchmark instances on PIAST-Q (30 Nov - 1 Dec 2026) | `data/hardware/piastq_p1/`, `piastq_p2/` | the same, plus the per-job progress files |
| tinyA and tinyB on the three devices | `data/tiny/tiny_ibm/`, `tiny_iqm/`, `tiny_piastq/` | `plan.json`, `circuits.qpy`, raw counts, `analysis.csv` |
| job identifiers | `data/hardware/ibm_jobs.json`, `iqm_jobs.json`, `piastq_jobs.json` | one entry per job |
| calibration | `data/hardware/calibration/`, and the `calibration` entries of the plans | snapshots of the days of the runs |
| models of the 11 instances run on hardware (the 8 of the paper and 3 run but not reported) | `data/hardware/bundles/` | read by the analysis |

The benchmark instances were chosen with `scripts/gate_counts_compare.py` (routed gate counts and the estimated
probability of a run without gate error, `data/gate_counts_compare.csv`); the angles come from exact simulation
(`%QU% hardware angles`, which runs `quantum/qaoa_hubo.py` and writes `data/hardware/angles_selected.jsonl`).
`%QU% hardware refresh` re-analyzes every archived run from its raw counts, with the models in `data/hardware/bundles/`.

### 5.2 Level C: new runs

New runs give new counts: the devices and their calibration change from day to day, so the results are comparable within
the reported statistics but not identical. Every submitting step is guarded by `--confirm`; without it a step plans the
circuits and prints the expected cost, and submits nothing. Credentials are read from outside the repository (below).

**IBM (ibm_fez).** Save the account once with
`%PY% -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='YOUR_TOKEN', set_as_default=True)"`
(or put `{"token": ...}`, optionally with `"instance"`, in `<parent of the repository>/_secrets/ibm_quantum.json`).

| Step | Command | QPU time |
|---|---|---|
| plan p = 1 | `%QU% hardware plan --backend ibm:ibm_fez --p 1 --uniform --shots 2000 --tag ibm_p1 --instances cap101 cap102 gapB_n12_m12_k3_s1052 gapB_n12_m12_k3_s1057 gapC_n12_m12_k3_s1039 gapC_n12_m12_k3_s1015 gapB_n16_m16_k3_s1052 gapB_n16_m16_k3_s1023` | free |
| run p = 1 | `%QU% hardware run --tag ibm_p1 --confirm` | ~20 s |
| analyze | `%QU% hardware analyze --tag ibm_p1` | free |
| p = 2 and the reruns as one job | `%QU% hardware batch --backend ibm:ibm_fez --tag ibm_batch2 --part "p2\|2\|2000\|cap101,cap102,gapB_n12_m12_k3_s1052,gapB_n12_m12_k3_s1057,gapC_n12_m12_k3_s1039,gapC_n12_m12_k3_s1015,gapB_n16_m16_k3_s1052,gapB_n16_m16_k3_s1023" --part "rerun\|1\|8000\|gapC_n12_m12_k3_s1015,gapB_n16_m16_k3_s1052,gapB_n16_m16_k3_s1023" --confirm` | ~24 s |
| tiny comparison | `%QU% hardware tinyhw --action validate`, then `--action plan --backend ibm:ibm_fez --tag tiny_ibm --shots 2000 --uniform`, `--action run --backend ibm:ibm_fez --tag tiny_ibm --confirm`, `--action analyze --backend ibm:ibm_fez --tag tiny_ibm` | ~22 s |

The archived p = 1 run also contains three instances the paper does not report (`gapC_n16_m16_k3_s1005`,
`gapC_n16_m16_k3_s1002`, `gapA_n32_m16_k3_s1004`); the `--part` values contain `|` and must be quoted in `cmd`
(written `\|` in this table only).

**IQM EQE1 (Euro-Q-Exa, LRZ).** Access through the LRZ Munich Quantum Software Stack; the token is read from
`<parent of the repository>/_secrets/iqm_quantum.json` (field `apikey`) or, if that file does not exist, from the
environment variables `MQSS_TOKEN` and `MQSS_BACKEND`; see `quantum/backend_lrz.py` (template:
`quantum/backend_lrz_template.py`). `%QU% hardware calibration` stores the day's calibration; `%QU% hardware iqm` plans
the four jobs of the campaign (benchmark p = 1, p = 2, reruns, tiny comparison) and `%QU% hardware iqm --confirm`
submits and analyzes them (about three minutes of QPU time; a rerun never repeats a finished job).

**PIAST-Q (AQT trapped ions, PCSS).** Access through PCSS (VPN) with the `pcss-qapi` client and `qiskit-aqt-provider`,
which need Qiskit 2.4 and therefore a separate environment, `requirements-piastq.txt` (`python -m venv .venv-piastq`,
then `.venv-piastq\Scripts\python.exe -m pip install -r requirements-piastq.txt`). Every PIAST-Q step plans, submits and
analyzes in that environment: add `--python .venv-piastq\Scripts\python.exe` to the commands below. Its circuit files
are written in the QPY format of Qiskit 2.4, which the main environment reads as well (Level A); the reverse does not
hold, so the IBM and EQE1 circuit files cannot be opened in the PIAST-Q environment. The token is read from `<parent of the repository>/_secrets/piastq.json` (field
`token`) or, if that file does not exist, from `PIASTQ_TOKEN`. One circuit of at most 200 shots per job.
`.venv-piastq\Scripts\python.exe quantum\piastq_check.py` shows the quota and the devices; with `--test` it also runs the bit-order check (results
appended to `data/hardware/piastq_check.json`). Each part is planned without and run with `--confirm`
(`--budget` caps the minutes): `%QU% hardware piastq --part tiny --confirm --budget 25 --python .venv-piastq\Scripts\python.exe`, then `--part p1` and `--part p2`
(about 17, 16 and 19 minutes); `--collect-only` collects finished jobs after an interruption.

After any new run, `%QU% hardware results` (or `%PY% scripts\hardware_results.py`) rebuilds `hardware_results.csv`,
and `%PY% reproduce.py tables` the tables.
