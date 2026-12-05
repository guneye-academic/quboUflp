using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// Generator of the tiny instances, on which every model of the paper, the assignment QUBO included, fits in 22 qubits
/// (n m + m &lt;= 20). The selection rule is the one of the paper (Section 5.8): for each size, seeded random candidates in
/// which every customer has two cheap facilities (service cost 0 to 5, otherwise 20 to 39) and fixed costs are 8 to 19;
/// kept are those with a fractional LP relaxation, an LP gap of at least 5% and at least two facilities left after the
/// strongest reduction (bound-free rule, then Koerkel's pair test with the ascent's dual and the LP dual, upper bound
/// equal to the optimum); chosen are the ones with the largest LP gap, for a size with two new instances one among the
/// candidates on which the reduction removes no facility and one among the others. The optimum is computed by
/// enumeration of the at most 31 open sets, which also counts the optimal open sets (ties).
///
/// Writes data/tiny/tiny&lt;X&gt;.txt (matrix format) and .opt for the selected instances, and
/// data/tiny/tinygen_candidates.csv with every candidate and its statistics, so the selection can be checked.
/// tinyA (3x4) and tinyB (4x4) are the two instances of the earlier version and are not regenerated.
/// </summary>
public static class TinyGen
{
    /// <summary>(customers, facilities, names of the new instances of that size)</summary>
    public static readonly (int N, int M, string[] Names)[] Plan =
    {
        (3, 4, new[] { "tinyC" }), (4, 4, new[] { "tinyD" }), (3, 5, new[] { "tinyE", "tinyF" }), (5, 3, new[] { "tinyG", "tinyH" }),
    };

    private sealed record Candidate(int N, int M, int Index, double[] F, double[,] C, double Opt, int OptimalSets, double Lp,
                                    bool Fractional, double Gap, int FacilitiesLeft)
    {
        public bool Passes => Fractional && Gap >= 0.05 - 1e-12 && FacilitiesLeft >= 2;
        public bool RemovesNone => FacilitiesLeft == M;
    }

    public static void Run(string outDir, int candidates = 4000, int seed = 2026, double timeLimit = 10)
    {
        if (!GurobiSolver.Available) throw new InvalidOperationException("tinygen needs Gurobi for the LP relaxations");
        Directory.CreateDirectory(outDir);
        using var csv = new CsvWriter(Path.Combine(outDir, "tinygen_candidates.csv"), "size", "candidate", "opt", "optimal_sets",
            "lp", "fractional", "lp_gap", "facilities_left", "passes", "selected_as");
        foreach (var (n, m, names) in Plan)
        {
            var rng = new Random(seed + 1000 * n + m);
            var pool = new List<Candidate>();
            for (int k = 0; k < candidates; k++) pool.Add(Evaluate(n, m, k, rng, timeLimit));
            var ok = pool.Where(c => c.Passes).OrderByDescending(c => c.Gap).ThenBy(c => c.Index).ToList();
            var chosen = new List<Candidate>();
            if (names.Length == 1) chosen.AddRange(ok.Take(1));
            else
            {
                var none = ok.FirstOrDefault(c => c.RemovesNone);
                var some = ok.FirstOrDefault(c => !c.RemovesNone);
                if (none != null) chosen.Add(none);
                if (some != null) chosen.Add(some);
                foreach (var c in ok) if (chosen.Count < names.Length && !chosen.Contains(c)) chosen.Add(c);   // fallback: next largest gaps
            }
            if (chosen.Count < names.Length)
                Console.WriteLine($"[tinygen] {n}x{m}: only {chosen.Count} of {names.Length} candidates pass the filter");
            var label = new Dictionary<Candidate, string>();
            for (int s = 0; s < chosen.Count; s++)
            {
                var c = chosen[s]; label[c] = names[s];
                var inst = new UflpInstance(names[s], c.F, c.C);
                InstanceReaders.WriteMatrix(inst, Path.Combine(outDir, names[s] + ".txt"));
                File.WriteAllText(Path.Combine(outDir, names[s] + ".txt.opt"), c.Opt.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "\n");
                Console.WriteLine($"[tinygen] {names[s]}: {n}x{m}, candidate {c.Index}, OPT {c.Opt} ({c.OptimalSets} optimal set(s)), " +
                                  $"LP {c.Lp:F3}, gap {100 * c.Gap:F1}%, {c.FacilitiesLeft} of {m} facilities after the strongest reduction");
            }
            foreach (var c in pool)
                csv.Row($"{n}x{m}", c.Index, c.Opt, c.OptimalSets, c.Lp, c.Fractional, c.Gap, c.FacilitiesLeft, c.Passes,
                        label.TryGetValue(c, out var nm) ? nm : "");
            csv.Flush();
            Console.WriteLine($"[tinygen] {n}x{m}: {pool.Count} candidates, {ok.Count} pass the filter");
        }
    }

    private static Candidate Evaluate(int n, int m, int index, Random rng, double timeLimit)
    {
        var f = new double[m];
        var c = new double[n, m];
        for (int j = 0; j < m; j++) f[j] = rng.Next(8, 20);
        for (int i = 0; i < n; i++)
        {
            int a = rng.Next(m), b;
            do b = rng.Next(m); while (b == a);
            for (int j = 0; j < m; j++) c[i, j] = j == a || j == b ? rng.Next(0, 6) : rng.Next(20, 40);
        }
        var inst = new UflpInstance($"cand_{n}x{m}_{index}", f, c);

        // optimum and number of optimal open sets, by enumeration
        double opt = double.PositiveInfinity; int optSets = 0;
        var values = new List<double>();
        for (int mask = 1; mask < 1 << m; mask++)
        {
            var open = new bool[m];
            for (int j = 0; j < m; j++) open[j] = (mask >> j & 1) == 1;
            values.Add(inst.Evaluate(open));
        }
        opt = values.Min();
        optSets = values.Count(v => Math.Abs(v - opt) <= 1e-9 * (1 + Math.Abs(opt)));

        // strong LP relaxation
        var lp = GurobiSolver.SolveLp(inst, timeLimit);
        bool fractional = lp.Y.Any(y => y > 1e-6 && y < 1 - 1e-6);
        double gap = (opt - lp.Value) / opt;

        // strongest reduction: bound-free rule, then Koerkel's test with the ascent's dual and the LP dual, UB = OPT (padded)
        var rule1 = Reduction.BoundFree(inst);
        var dual = DualAscent.Run(inst);
        double ub = opt + 0.01 + 1e-9 * Math.Abs(opt);
        var keep = PairTests.Korkel(inst, rule1, dual.V, ub);
        var rlp = GurobiSolver.SolveReducedLp(inst, rule1, timeLimit);
        if (rlp.Status == "OPTIMAL")
        {
            var keepLp = PairTests.Korkel(inst, rule1, rlp.V, ub);
            for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) keep[i, j] &= keepLp[i, j];
        }
        int left = 0;
        for (int j = 0; j < m; j++)
        {
            bool used = false;
            for (int i = 0; i < n && !used; i++) used = keep[i, j];
            if (used) left++;
        }
        return new Candidate(n, m, index, f, c, opt, optSets, lp.Value, fractional, gap, left);
    }
}
