namespace QuboUflp.Model;

/// <summary>
/// An uncapacitated facility location instance with n customers and m facilities,
/// together with the sorted-cost structure used by every model in this project:
/// for customer i, <see cref="Order"/>[i][k] is the facility of rank k (0-based) in
/// non-decreasing service cost, <see cref="SortedCost"/>(i,k) its cost and
/// <see cref="Increment"/>(i,k) the increment Delta_i^{(k)} = c_i^{(k+1)} - c_i^{(k)}.
/// </summary>
public sealed class UflpInstance
{
    public string Name { get; }
    /// <summary>Number of customers.</summary>
    public int N { get; }
    /// <summary>Number of facilities.</summary>
    public int M { get; }
    /// <summary>Fixed opening costs, length M.</summary>
    public double[] F { get; }
    /// <summary>Service costs, C[i, j] for customer i and facility j.</summary>
    public double[,] C { get; }
    /// <summary>Order[i][k]: facility at rank k for customer i.</summary>
    public int[][] Order { get; }
    /// <summary>Rank[i][j]: rank of facility j in customer i's sorted list.</summary>
    public int[][] Rank { get; }
    /// <summary>Published optimal value if the benchmark provides one (OR-Library uncapopt, UflLib .opt sidecar), else NaN.</summary>
    public double KnownOptimum { get; set; } = double.NaN;
    /// <summary>Best known value without proof of optimality (UflLib ".bub" sidecar), NaN if none. Not always optimal:
    /// on ga250a-1 the .bub value exceeds the proven optimum, and on ga250b-1 our own runs found a better solution.</summary>
    public double BestKnown { get; set; } = double.NaN;

    public UflpInstance(string name, double[] f, double[,] c)
    {
        Name = name;
        M = f.Length;
        N = c.GetLength(0);
        if (c.GetLength(1) != M) throw new ArgumentException("Cost matrix must be N x M.");
        F = f;
        C = c;
        Order = new int[N][];
        Rank = new int[N][];
        for (int i = 0; i < N; i++)
        {
            int row = i;
            var order = Enumerable.Range(0, M).ToArray();
            Array.Sort(order, (a, b) =>
            {
                int cmp = c[row, a].CompareTo(c[row, b]);
                return cmp != 0 ? cmp : a.CompareTo(b); // deterministic tie-break
            });
            Order[i] = order;
            Rank[i] = new int[M];
            for (int k = 0; k < M; k++) Rank[i][order[k]] = k;
        }
    }

    /// <summary>c_i^{(k)} with 0-based rank k.</summary>
    public double SortedCost(int i, int k) => C[i, Order[i][k]];

    /// <summary>Delta_i^{(k)} = c_i^{(k+1)} - c_i^{(k)} with 0-based rank k in [0, M-2].</summary>
    public double Increment(int i, int k) => SortedCost(i, k + 1) - SortedCost(i, k);

    /// <summary>Largest service cost of customer i, c_i^{(m)} in the paper.</summary>
    public double FarthestCost(int i) => SortedCost(i, M - 1);

    /// <summary>Sum over customers of the farthest cost; compare with Ub1 to decide whether the all-closed string needs a penalty.</summary>
    public double SumFarthest()
    {
        double s = 0;
        for (int i = 0; i < N; i++) s += FarthestCost(i);
        return s;
    }

    /// <summary>Cost of the best single-facility solution, the trivial upper bound UB_1.</summary>
    public double Ub1()
    {
        double best = double.PositiveInfinity;
        for (int j = 0; j < M; j++)
        {
            double v = F[j];
            for (int i = 0; i < N; i++) v += C[i, j];
            best = Math.Min(best, v);
        }
        return best;
    }

    /// <summary>
    /// Cost F(y) of an open set given as a boolean indicator: fixed costs plus nearest-open
    /// service costs. Returns +infinity when no facility is open.
    /// </summary>
    public double Evaluate(bool[] open)
    {
        if (open.Length != M) throw new ArgumentException("Indicator must have length M.");
        double total = 0;
        bool any = false;
        for (int j = 0; j < M; j++)
            if (open[j]) { total += F[j]; any = true; }
        if (!any) return double.PositiveInfinity;
        for (int i = 0; i < N; i++) total += ServiceCost(i, open);
        return total;
    }

    /// <summary>Service cost of customer i under the nearest-open rule; +infinity if nothing is open.</summary>
    public double ServiceCost(int i, bool[] open)
    {
        var order = Order[i];
        for (int k = 0; k < M; k++)
            if (open[order[k]]) return C[i, order[k]];
        return double.PositiveInfinity;
    }

    /// <summary>Index of the facility serving customer i under the nearest-open rule, or -1.</summary>
    public int Server(int i, bool[] open)
    {
        var order = Order[i];
        for (int k = 0; k < M; k++)
            if (open[order[k]]) return order[k];
        return -1;
    }

    public static bool[] Indicator(IEnumerable<int> openFacilities, int m)
    {
        var y = new bool[m];
        foreach (var j in openFacilities) y[j] = true;
        return y;
    }

    public override string ToString() => $"{Name}: {N} customers x {M} facilities";
}
