using QuboUflp.Model;

namespace QuboUflp.Dual;

/// <summary>Output of the dual ascent: dual prices, bounds, a primal solution, fixing and allowed lists.</summary>
public sealed class DualResult
{
    public required double[] V { get; init; }
    public required double[] Slack { get; init; }
    public required double LowerBound { get; init; }
    public required double UpperBound { get; init; }
    public required bool[] UbOpen { get; init; }
    /// <summary>FixedClosed[j]: facility j cannot be open in any optimal solution (Prop. fix (a)).</summary>
    public required bool[] FixedClosed { get; init; }
    /// <summary>Allowed[i]: facilities that may serve customer i in an optimal solution (Prop. fix (b)), sorted by cost.</summary>
    public required int[][] Allowed { get; init; }
    /// <summary>Fractional warm start y0_j = 1 - s_j / f_j in [0,1].</summary>
    public required double[] WarmStart { get; init; }
    public int AscentPasses { get; init; }
    public int AdjustmentAccepted { get; init; }

    public double Gap => UpperBound - LowerBound;
    public double RelativeGap => UpperBound > 0 ? Gap / UpperBound : 0;
    public int FixedClosedCount => FixedClosed.Count(b => b);
    public double MeanChainLength => Allowed.Average(a => a.Length);
    public int MaxChainLength => Allowed.Max(a => a.Length);
}

/// <summary>
/// Erlenkotter's dual ascent for the strong relaxation of the UFLP (Operations Research 1978),
/// with a simple dual adjustment phase, a DROP/ADD primal heuristic, and the fixing and
/// pair-elimination tests of the paper (Proposition "Dual fixing and pair elimination").
/// </summary>
public static class DualAscent
{
    public static DualResult Run(UflpInstance inst, bool adjustment = true, int adjustmentRounds = 2, double tol = 1e-9)
    {
        int n = inst.N, m = inst.M;
        var v = new double[n];
        var slack = (double[])inst.F.Clone();
        for (int i = 0; i < n; i++) v[i] = inst.SortedCost(i, 0);

        int passes = Ascend(inst, v, slack, tol);
        int accepted = 0;
        if (adjustment)
        {
            for (int round = 0; round < adjustmentRounds; round++)
            {
                int acceptedThisRound = 0;
                for (int i = 0; i < n; i++)
                {
                    // Lower v_i to the largest cost level strictly below it, then re-ascend; keep if LB improves.
                    double level = double.NegativeInfinity;
                    for (int k = 0; k < m; k++)
                    {
                        double ck = inst.SortedCost(i, k);
                        if (ck < v[i] - tol) level = ck; else break;
                    }
                    if (double.IsNegativeInfinity(level)) continue;

                    var vSave = (double[])v.Clone();
                    var sSave = (double[])slack.Clone();
                    double lbBefore = v.Sum();
                    // Give back the slack consumed between level and v_i.
                    for (int j = 0; j < m; j++)
                    {
                        double before = Math.Max(0, v[i] - inst.C[i, j]);
                        double after = Math.Max(0, level - inst.C[i, j]);
                        slack[j] += before - after;
                    }
                    v[i] = level;
                    passes += Ascend(inst, v, slack, tol);
                    if (v.Sum() > lbBefore + tol) { accepted++; acceptedThisRound++; }
                    else { Array.Copy(vSave, v, n); Array.Copy(sSave, slack, m); }
                }
                if (acceptedThisRound == 0) break;
            }
        }

        double lb = v.Sum();
        var ubOpen = PrimalHeuristic(inst, slack, tol);
        double ub = inst.Evaluate(ubOpen);

        var fixedClosed = new bool[m];
        for (int j = 0; j < m; j++) fixedClosed[j] = lb + slack[j] > ub + tol;

        var allowed = new int[n][];
        for (int i = 0; i < n; i++)
        {
            var list = new List<int>();
            foreach (var j in inst.Order[i])
            {
                if (fixedClosed[j]) continue;
                double bound = lb + slack[j] + Math.Max(0, inst.C[i, j] - v[i]);
                if (bound <= ub + tol) list.Add(j);
            }
            if (list.Count == 0)
            {
                // Cannot happen with a valid UB (the UB solution's server passes the test); guard against rounding.
                list.Add(inst.Server(i, ubOpen));
            }
            allowed[i] = list.ToArray();
        }

        var warm = new double[m];
        for (int j = 0; j < m; j++)
            warm[j] = inst.F[j] > 0 ? Math.Clamp(1 - slack[j] / inst.F[j], 0, 1) : 1;

        return new DualResult
        {
            V = v, Slack = slack, LowerBound = lb, UpperBound = ub, UbOpen = ubOpen,
            FixedClosed = fixedClosed, Allowed = allowed, WarmStart = warm,
            AscentPasses = passes, AdjustmentAccepted = accepted,
        };
    }

    /// <summary>Greedy ascent: raise each v_i to the next cost level or until an active facility's slack is exhausted.</summary>
    private static int Ascend(UflpInstance inst, double[] v, double[] slack, double tol)
    {
        int n = inst.N, m = inst.M;
        int passes = 0;
        bool changed = true;
        while (changed)
        {
            changed = false;
            passes++;
            for (int i = 0; i < n; i++)
            {
                double next = double.PositiveInfinity;
                double minSlack = double.PositiveInfinity;
                for (int j = 0; j < m; j++)
                {
                    double cij = inst.C[i, j];
                    if (cij <= v[i] + tol) minSlack = Math.Min(minSlack, slack[j]);
                    else next = Math.Min(next, cij);
                }
                double delta = Math.Min(next - v[i], minSlack);
                if (double.IsPositiveInfinity(delta)) continue; // every facility active and infinite slack: impossible
                if (delta <= tol) continue;
                v[i] += delta;
                for (int j = 0; j < m; j++)
                    if (inst.C[i, j] <= v[i] - delta + tol) slack[j] = Math.Max(0, slack[j] - delta);
                changed = true;
            }
            if (passes > 10 * (n + m) + 100) break; // safety net; should never trigger
        }
        return passes;
    }

    /// <summary>Open the zero-slack facilities, then DROP/ADD local search on the true cost.</summary>
    private static bool[] PrimalHeuristic(UflpInstance inst, double[] slack, double tol)
    {
        int m = inst.M;
        var open = new bool[m];
        for (int j = 0; j < m; j++) open[j] = slack[j] <= tol;
        if (!open.Any(b => b))
        {
            int best = 0; double bestVal = double.PositiveInfinity;
            for (int j = 0; j < m; j++)
            {
                var y = new bool[m]; y[j] = true;
                double val = inst.Evaluate(y);
                if (val < bestVal) { bestVal = val; best = j; }
            }
            open[best] = true;
        }
        double current = inst.Evaluate(open);
        bool improved = true;
        while (improved)
        {
            improved = false;
            // DROP
            int bestJ = -1; double bestVal = current;
            for (int j = 0; j < m; j++)
            {
                if (!open[j]) continue;
                open[j] = false;
                double val = inst.Evaluate(open);
                open[j] = true;
                if (val < bestVal - tol) { bestVal = val; bestJ = j; }
            }
            if (bestJ >= 0) { open[bestJ] = false; current = bestVal; improved = true; continue; }
            // ADD
            bestJ = -1; bestVal = current;
            for (int j = 0; j < m; j++)
            {
                if (open[j]) continue;
                open[j] = true;
                double val = inst.Evaluate(open);
                open[j] = false;
                if (val < bestVal - tol) { bestVal = val; bestJ = j; }
            }
            if (bestJ >= 0) { open[bestJ] = true; current = bestVal; improved = true; }
        }
        return open;
    }
}
