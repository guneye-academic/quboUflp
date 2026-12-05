# Tiny instances and the tiny comparison (Sections 5.1 and 5.7)

## Instances

Eight instances on which every model of the paper, the assignment QUBO included, fits in the 22-qubit simulation limit
(n m + m <= 20): two of each size 3x4, 4x4, 3x5 and 5x3 (customers x facilities). `tiny<X>.txt` is the plain matrix
format (`n m`, the m fixed costs, then n rows of m service costs), `tiny<X>.txt.opt` the optimum; tinyA and tinyB also
come as `.json` for the Python scripts. The included files are the reference set.

| Instance | Size | Origin |
|---|---|---|
| tinyA | 3x4 | earlier selection (below) |
| tinyB | 4x4 | earlier selection (below) |
| tinyC | 3x4 | generator, candidate 434 |
| tinyD | 4x4 | generator, candidate 2546 |
| tinyE, tinyF | 3x5 | generator, candidates 595 and 2175 |
| tinyG, tinyH | 5x3 | generator, candidates 266 and 748 |

**Generator** (`src/QuboUflp/Experiments/TinyGen.cs`): for each size, 4,000 seeded candidates (seed 2026 + 1000 n + m) in
which every customer has two cheap facilities (service cost 0 to 5, otherwise 20 to 39) and the fixed costs are 8 to 19.
Kept are candidates with a fractional LP relaxation, an LP gap of at least 5% and at least two facilities left after the
strongest reduction (bound-free rule, then the pair test with the ascent's dual and the LP dual, upper bound equal to
the optimum); chosen are those with the largest LP gap. The optimum is found by enumerating the at most 31 open sets.
Every candidate is logged in `tinygen_candidates.csv` (16,000 rows, column `selected_as`).

**tinyA and tinyB** come from the earlier version of the study: among 4,000 random candidates of their size, the one with
the largest LP gap, for tinyB among those on which the reduction removes no facility (Appendix of the paper). They are
kept unchanged because the hardware comparison was run on them.

Regenerating tinyC-tinyH (needs Gurobi; writes into this folder, so run it in a copy of the repository):

```
QuboUflp tinygen --candidates 4000 --seed 2026
```

## Tiny comparison

| File | Content |
|---|---|
| `tiny_angles.jsonl` | QAOA angles optimized in exact simulation for each instance, model and depth |
| `tiny_sim.csv` | the simulation results of the comparison |
| `tiny_ibm/`, `tiny_iqm/`, `tiny_piastq/` | the hardware runs on ibm_fez, EQE1 and PIAST-Q: `plan.json`, `circuits.qpy` (readable with Qiskit >= 2.4), raw counts, `analysis.csv` |
