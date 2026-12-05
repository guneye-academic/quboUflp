using QuboUflp.Model;

namespace QuboUflp.Qubo;

/// <summary>Per-customer sorted facility lists: full, uniformly truncated, or dual-sparsified.</summary>
public static class Lists
{
    public static int[][] Full(UflpInstance inst) => inst.Order.Select(o => (int[])o.Clone()).ToArray();

    /// <summary>Keep the first K entries of each list (the K nearest facilities).</summary>
    public static int[][] Truncate(int[][] lists, int k) =>
        lists.Select(l => l.Take(Math.Max(1, Math.Min(k, l.Length))).ToArray()).ToArray();

    public static int MaxLength(int[][] lists) => lists.Max(l => l.Length);
    public static double MeanLength(int[][] lists) => lists.Average(l => l.Length);
    public static int SumLength(int[][] lists) => lists.Sum(l => l.Length);
}
