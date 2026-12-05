using QuboUflp.Model;

namespace QuboUflp.Dual;

/// <summary>The pair tests of the problem reduction (Section 4.1 of the paper): Koerkel's fixing test for a dual vector
/// and the per-customer lists that survive it.</summary>
public static class PairTests
{
    /// <summary>Koerkel's pair test on the reduced instance: keep (i,j) iff LB(v) + s_j(v) + (c_ij - v_i)^+ &lt;= UB,
    /// with the slacks computed over the pairs that are still allowed.</summary>
    public static bool[,] Korkel(UflpInstance inst, bool[,] allowed, double[] v, double ub, double tol = 1e-9)
    {
        int n = inst.N, m = inst.M;
        double lb = v.Sum();
        var s = new double[m];
        for (int j = 0; j < m; j++)
        {
            double paid = 0;
            for (int i = 0; i < n; i++) if (allowed[i, j]) paid += Math.Max(0, v[i] - inst.C[i, j]);
            s[j] = inst.F[j] - paid;
        }
        var keep = new bool[n, m];
        double slackTol = tol * (1 + Math.Abs(ub));
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                keep[i, j] = allowed[i, j] && lb + Math.Max(0, s[j]) + Math.Max(0, inst.C[i, j] - v[i]) <= ub + slackTol;
        return keep;
    }

    /// <summary>Per-customer lists in increasing cost order; a customer keeps at least its cheapest facility.</summary>
    public static int[][] Lists(UflpInstance inst, bool[,] keep)
    {
        var lists = new int[inst.N][];
        for (int i = 0; i < inst.N; i++)
        {
            var l = inst.Order[i].Where(j => keep[i, j]).ToArray();
            lists[i] = l.Length > 0 ? l : new[] { inst.Order[i][0] };
        }
        return lists;
    }
}
