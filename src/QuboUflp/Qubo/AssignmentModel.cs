using QuboUflp.Model;

namespace QuboUflp.Qubo;

public enum AssignmentPenalty
{
    /// <summary>P = sum f + sum c + 1, the generic bound of Broesamle and Nickel (2026).</summary>
    Generic,
    /// <summary>P = fraction * UB (Li et al. 2026 use a fraction of the optimum).</summary>
    FractionOfBound,
    /// <summary>Per-customer exact weights of the paper: alpha_i = c_i^(m) + delta, beta_i = R_i + delta.</summary>
    Exact,
}

/// <summary>
/// The classical assignment QUBO H_A(x,y) = sum f y + sum c x + sum_i alpha_i (1 - sum_j x_ij)^2
/// + sum_ij beta_i x_ij (1 - y_j), with nm + m variables.
///
/// With lists (QA3-R, the assignment QUBO on the reduced lists of Section 4.1), x_ij exists only for j in A_i and y_j only
/// for the facilities in some list (the others are closed); the sums run over the lists. The exact weights stay those of
/// Theorem 3.2 (alpha_i = c_i^(m) + delta, from the customer's farthest cost over all facilities), and the model stays exact:
/// for fixed y, its minimum over x is at least F^A(y), whose terminal coefficient makes a customer whose listed facilities are
/// all closed cost c_i^(m), and F^A(y) >= F(y) >= OPT with equality at an optimal y*, at which every customer has an open
/// listed facility; the margin makes every other point strictly worse. Command qa-reduced-check verifies this by brute force.
/// </summary>
public sealed class AssignmentModel
{
    /// <summary>The assignment QUBO has Theta(n m^2) couplings (the squared assignment constraint couples every pair of
    /// facilities per customer), which, not the variable count, is what limits it: 7.8 million at 250 x 250, 62 million at
    /// 500 x 500. Models above this many couplings are not built.</summary>
    public static long MaxCouplings { get; set; } = 10_000_000;

    /// <summary>Couplings of the assignment QUBO: n m (m-1) / 2 within the assignment rows plus n m linking terms.</summary>
    public static long Couplings(UflpInstance inst) => (long)inst.N * inst.M * (inst.M - 1) / 2 + (long)inst.N * inst.M;

    /// <summary>Couplings on reduced lists: sum_i C(|A_i|, 2) + sum_i |A_i|.</summary>
    public static long Couplings(int[][] lists) => lists.Sum(l => (long)l.Length * (l.Length - 1) / 2 + l.Length);

    /// <summary>Variables on reduced lists: sum_i |A_i| + the facilities in some list.</summary>
    public static long Variables(int[][] lists) => lists.Sum(l => (long)l.Length) + lists.SelectMany(l => l).Distinct().Count();

    public UflpInstance Instance { get; }
    public Bqm Bqm { get; }
    public int[] YVar { get; }
    public int[,] XVar { get; }
    public double[] Alpha { get; }
    public double[] Beta { get; }
    public AssignmentPenalty Mode { get; }

    private AssignmentModel(UflpInstance inst, Bqm bqm, int[] y, int[,] x, double[] alpha, double[] beta, AssignmentPenalty mode)
    {
        Instance = inst; Bqm = bqm; YVar = y; XVar = x; Alpha = alpha; Beta = beta; Mode = mode;
    }

    /// <param name="bound">Upper bound used by the Exact and FractionOfBound modes; defaults to UB_1.</param>
    /// <param name="fraction">Multiplier for FractionOfBound.</param>
    /// <param name="margin">Added to the exact weights to make the inequalities strict (relative to the largest cost).</param>
    /// <param name="penaltyScale">Factor applied to all penalty weights after they are set (1 = the rule as stated; used by the lambda scan).</param>
    /// <param name="lists">Reduced per-customer lists (QA3-R); null for the full model.</param>
    public static AssignmentModel Build(UflpInstance inst, AssignmentPenalty mode, double bound = double.NaN, double fraction = 0.5, double margin = 1e-6,
                                        double penaltyScale = 1.0, int[][]? lists = null)
    {
        int n = inst.N, m = inst.M;
        if (double.IsNaN(bound)) bound = inst.Ub1();
        var alpha = new double[n];
        var beta = new double[n];
        switch (mode)
        {
            case AssignmentPenalty.Generic:
            {
                double p = inst.F.Sum() + 1;
                for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) p += inst.C[i, j];
                Array.Fill(alpha, p); Array.Fill(beta, p);
                break;
            }
            case AssignmentPenalty.FractionOfBound:
                Array.Fill(alpha, fraction * bound); Array.Fill(beta, fraction * bound);
                break;
            case AssignmentPenalty.Exact:
            {
                double delta = Math.Max(0, bound - inst.SumFarthest()) / n;
                double scale = 0;
                for (int i = 0; i < n; i++) scale = Math.Max(scale, inst.FarthestCost(i));
                double eps = margin * (1 + scale);
                for (int i = 0; i < n; i++)
                {
                    alpha[i] = inst.FarthestCost(i) + delta + eps;
                    beta[i] = inst.FarthestCost(i) - inst.SortedCost(i, 0) + delta + eps;
                }
                break;
            }
        }
        if (penaltyScale != 1.0)
            for (int i = 0; i < n; i++) { alpha[i] *= penaltyScale; beta[i] *= penaltyScale; }

        // per customer, the facilities it may be assigned to; without lists, all facilities in index order, so that the
        // variables are numbered exactly as before (y_0..y_{m-1}, then x_ij customer by customer, facility by facility)
        var L = lists ?? Enumerable.Range(0, n).Select(_ => Enumerable.Range(0, m).ToArray()).ToArray();
        var active = new bool[m];
        foreach (var l in L) foreach (var j in l) active[j] = true;
        var bqm = new Bqm();
        var y = Enumerable.Repeat(-1, m).ToArray();         // -1: facility in no list, fixed closed
        for (int j = 0; j < m; j++) if (active[j]) y[j] = bqm.AddVar($"y{j}");
        var x = new int[n, m];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) x[i, j] = -1;
        for (int i = 0; i < n; i++) foreach (int j in L[i]) x[i, j] = bqm.AddVar($"x{i}_{j}");

        for (int j = 0; j < m; j++) if (y[j] >= 0) bqm.AddLinear(y[j], inst.F[j]);
        for (int i = 0; i < n; i++)
        {
            var li = L[i];
            // objective
            foreach (int j in li) bqm.AddLinear(x[i, j], inst.C[i, j]);
            // alpha_i (1 - sum_j x_ij)^2 = alpha_i [1 - sum_j x_ij + 2 sum_{j<j'} x_ij x_ij']
            bqm.Offset += alpha[i];
            for (int a = 0; a < li.Length; a++)
            {
                bqm.AddLinear(x[i, li[a]], -alpha[i]);
                for (int b = a + 1; b < li.Length; b++) bqm.AddQuadratic(x[i, li[a]], x[i, li[b]], 2 * alpha[i]);
            }
            // beta_i x_ij (1 - y_j)
            foreach (int j in li)
            {
                bqm.AddLinear(x[i, j], beta[i]);
                bqm.AddQuadratic(x[i, j], y[j], -beta[i]);
            }
        }
        return new AssignmentModel(inst, bqm, y, x, alpha, beta, mode);
    }

    /// <summary>Feasibility and cost of a sample; cost is NaN when infeasible.</summary>
    public (bool Feasible, bool[] Open, double Cost) Decode(bool[] sample)
    {
        int n = Instance.N, m = Instance.M;
        var open = new bool[m];
        for (int j = 0; j < m; j++) open[j] = YVar[j] >= 0 && sample[YVar[j]];
        bool feasible = true;
        double cost = 0;
        for (int j = 0; j < m; j++) if (open[j]) cost += Instance.F[j];
        for (int i = 0; i < n && feasible; i++)
        {
            int count = 0;
            for (int j = 0; j < m; j++)
            {
                if (XVar[i, j] < 0 || !sample[XVar[i, j]]) continue;
                count++;
                if (!open[j]) feasible = false;
                cost += Instance.C[i, j];
            }
            if (count != 1) feasible = false;
        }
        return (feasible, open, feasible ? cost : double.NaN);
    }

    /// <summary>The feasible point (x*(y), y) for a given open set, e.g. to seed reverse annealing.</summary>
    public bool[] Embed(bool[] open)
    {
        var s = new bool[Bqm.NumVars];
        for (int j = 0; j < Instance.M; j++) if (YVar[j] >= 0) s[YVar[j]] = open[j];
        for (int i = 0; i < Instance.N; i++)
        {
            // the customer's server, as before; on reduced lists, if the server is not in its list, the cheapest open listed facility
            int best = Instance.Server(i, open);
            if (best < 0 || XVar[i, best] < 0)
            {
                best = -1;
                for (int j = 0; j < Instance.M; j++)
                    if (XVar[i, j] >= 0 && open[j] && (best < 0 || Instance.C[i, j] < Instance.C[i, best])) best = j;
            }
            if (best >= 0) s[XVar[i, best]] = true;
        }
        return s;
    }
}
