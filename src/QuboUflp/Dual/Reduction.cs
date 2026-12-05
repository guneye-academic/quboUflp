using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Dual;

/// <summary>Which problem reduction produces the sparsified lists (Section 5.1 of the paper).</summary>
public enum ReductionMode
{
    /// <summary>Legacy configuration A: DUALOC-style dual ascent only (kept to reproduce archived results).</summary>
    Dualoc,
    /// <summary>Configuration DA (dual ascent; --reduction da, or linear as before): bound-free rule, then Koerkel's tests with
    /// the DUALOC dual; UB = ascent primal.
    /// Near-linear time. With the same dual and UB it never keeps more pairs than Dualoc (fewer pairs, larger slacks).</summary>
    Linear,
    /// <summary>Configuration LP (--reduction lp): bound-free rule, optimal dual of the reduced LP and the ascent's dual (union of
    /// certificates), upper bound from the framework (ascent primal or a primal heuristic: Gurobi on the restricted QUBO with
    /// each customer's UpperK nearest facilities).</summary>
    Lp,
}

public sealed record ReductionResult(string Mode, int[][] Allowed, double LowerBound, double UpperBound, int[] Active, double Seconds);

/// <summary>
/// Single entry point for the reduction used by every stage (sizes, exact runs, export), so that one switch
/// (--reduction linear|lp|dualoc) selects the configuration everywhere. Results are cached per instance because several
/// stages ask for the same lists.
/// </summary>
public static class Reduction
{
    public static ReductionMode Mode { get; set; } = ReductionMode.Linear;
    /// <summary>List length of the restricted QUBO whose solution may improve the upper bound in configuration LP.</summary>
    public static int UpperK { get; set; } = 3;
    public static double UpperTimeLimit { get; set; } = 30;

    private static readonly Dictionary<string, ReductionResult> Cache = new();

    public static ReductionResult Compute(UflpInstance inst, DualResult dual)
    {
        string key = $"{Mode}|{inst.Name}|{inst.N}x{inst.M}";
        if (Cache.TryGetValue(key, out var hit)) return hit;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        ReductionResult r;
        if (Mode == ReductionMode.Dualoc)
        {
            r = new ReductionResult("dualoc", dual.Allowed, dual.LowerBound, dual.UpperBound, ActiveOf(inst, dual.Allowed), 0);
        }
        else if (Mode == ReductionMode.Linear)
        {
            var rule1 = BoundFree(inst);
            var keep = PairTests.Korkel(inst, rule1, dual.V, dual.UpperBound);
            var lists = PairTests.Lists(inst, keep);
            r = new ReductionResult("linear", lists, dual.LowerBound, dual.UpperBound, ActiveOf(inst, lists), sw.Elapsed.TotalSeconds);
        }
        else
        {
            if (!GurobiSolver.Available) throw new InvalidOperationException("--reduction lp needs Gurobi for the LP dual.");
            int n = inst.N, m = inst.M;
            var rule1 = BoundFree(inst);
            // upper bound: best of the ascent's primal solution and the upper truncated model's solution
            double ub = dual.UpperBound;
            int kUp = Math.Min(UpperK, inst.M);
            if (kUp >= 2)
            {
                var up = ChainModel.Build(inst, Lists.Truncate(Lists.Full(inst), kUp), upper: true);
                var res = GurobiSolver.SolveBqm(up.Bqm, UpperTimeLimit, atLeastOneOf: up.YVar);
                var open = up.Decode(res.Sample);
                if (open != null) ub = Math.Min(ub, inst.Evaluate(open));
            }
            // optimal dual of the reduced relaxation, then Koerkel's tests with both duals (union of certificates)
            var lp = GurobiSolver.SolveReducedLp(inst, rule1, 600);
            var keep = PairTests.Korkel(inst, rule1, dual.V, ub);
            double lb = dual.LowerBound;
            if (lp.Status == "OPTIMAL")
            {
                var keepLp = PairTests.Korkel(inst, rule1, lp.V, ub);
                for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) keep[i, j] &= keepLp[i, j];
                lb = Math.Max(lb, lp.Value);
            }
            var lists = PairTests.Lists(inst, keep);
            r = new ReductionResult("lp", lists, lb, ub, ActiveOf(inst, lists), sw.Elapsed.TotalSeconds);
        }
        Cache[key] = r;
        return r;
    }

    /// <summary>Bound-free rule of Letchford and Miller (2014, Lemma 1): keep (i,j) iff c_ij &lt; D_i = min_j (c_ij + f_j),
    /// or j attains D_i. At least one optimal solution survives.</summary>
    public static bool[,] BoundFree(UflpInstance inst)
    {
        int n = inst.N, m = inst.M;
        var rule1 = new bool[n, m];
        for (int i = 0; i < n; i++)
        {
            double best = double.PositiveInfinity; int k = 0;
            for (int j = 0; j < m; j++) { double d = inst.C[i, j] + inst.F[j]; if (d < best) { best = d; k = j; } }
            for (int j = 0; j < m; j++) rule1[i, j] = j == k || inst.C[i, j] < best;
        }
        return rule1;
    }

    private static int[] ActiveOf(UflpInstance inst, int[][] lists)
    {
        var a = new bool[inst.M];
        foreach (var l in lists) foreach (var j in l) a[j] = true;
        return Enumerable.Range(0, inst.M).Where(j => a[j]).ToArray();
    }
}
