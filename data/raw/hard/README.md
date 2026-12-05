# Generated small instances (Section 5.1, "Small hard")

60 instances, of which the paper uses the 40 with m = 12 and 16 (the experiments select them with `--maxm 17`; the 20
instances with m = 20 come from the same run and are not used). Each `<name>.txt` has a sidecar `<name>.txt.opt` with
the optimum computed by Gurobi on the integer program. The files are the reference set: every result of the paper was
computed on exactly these files.

## Families (`src/QuboUflp/Model/InstanceGenerator.cs`)

| Family | Name pattern | n | Costs |
|---|---|---|---|
| gap-A | `gapA_n{2m}_m{m}_k3_s{seed}` | 2m | every customer has 3 cheap facilities |
| gap-B | `gapB_n{m}_m{m}_k3_s{seed}` | m | every facility is cheap for 3 customers (every customer keeps at least one) |
| gap-C | `gapC_n{m}_m{m}_k3_s{seed}` | m | both: the union of 3 disjoint permutation matchings |
| uniform | `unif_n{2m}_m{m}_s{seed}` | 2m | service costs uniform on [0, 1000], rounded |

In the gap families a cheap service cost is an integer from 0 to 4 and every other service cost is 30,000; all fixed
costs are 3,000 (uniform family: 3,000 as well). These are small analogues of the Kochetov-Ivanenko classes Gap-A, Gap-B
and Gap-C (UflLib packages CLSA, CLSB, CLSC).

## Selection (`src/QuboUflp/Experiments/HardGen.cs`)

For each family and size m in {12, 16, 20}, seeded candidates (seeds 1000, 1001, ...) are drawn and classified with
Gurobi (optimum and strong LP relaxation) and the dual ascent. A candidate is kept when it is *hard*, i.e. neither the LP
relaxation nor the ascent's primal solution is optimal, with a relative LP gap of at least 1% and a relative gap of the
ascent's primal solution of at least 1%; the first 5 kept candidates per family and size are written here. The selected
instances have LP gaps of 1.8% and more.

Every candidate, kept or not, is logged with its statistics in `data/hard_candidates.csv` (277 candidates, column
`selected`), so the selection can be checked without rerunning it; the 60 selected names there are exactly the files in
this folder and in `data/bench_hard.lst`.

## Regenerating

```
QuboUflp hardgen --per 5 --tries 200 --minlpgap 0.01 --minubgap 0.01 --time 60
```

(Visual Studio launch profile "Hardgen"; needs Gurobi; writes to this folder and to `data/hard_candidates.csv`, so run
it in a copy of the repository.) The candidates are seeded, but each one is classified by Gurobi under a 60 s limit, so on
a different machine or Gurobi version a borderline candidate can be classified differently and a different set selected.
The included files, not a rerun, define the instances of the paper.
