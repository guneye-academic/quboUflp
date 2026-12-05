using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// Search for small UFLP instances (m &lt;= 20 facilities, simulable by QAOA) on which the classical preprocessing
/// does NOT already solve the problem, so that a quantum solver has work left. For each family and size, seeded
/// candidates are drawn and classified with Gurobi (ILP optimum, strong LP relaxation) and the dual ascent:
///   dual_closed   LB_dual = OPT              (the ascent proves optimality; nothing left to do)
///   ub_optimal    UB_dual = OPT &gt; LB_dual    (the ascent's primal is optimal; only the proof is open)
///   lp_integral   LP = OPT                    (Gurobi's root relaxation already solves it)
///   hard          LP &lt; OPT and UB_dual &gt; OPT (neither the LP nor the ascent's primal is optimal)
/// A candidate is selected when it is "hard" with relative LP gap &gt;= --minlpgap and relative gap of the ascent's
/// primal solution &gt;= --minubgap (so that a warm start from y_UB is not already optimal in all but name). Selected instances are written
/// to data/raw/hard/&lt;name&gt;.txt with a &lt;name&gt;.txt.opt sidecar holding the optimum, so every later command
/// (exact, export, the Python runners) reads the true reference. All candidates go to data/hard_candidates.csv.
/// </summary>
public static class HardGen
{
    public sealed record Family(string Name, Func<int, int, int, UflpInstance> Make, int[] Sizes);

    public static readonly string[] Header =
    {
        "name", "family", "n", "m", "seed", "opt", "lp", "lb_dual", "ub_dual", "lp_gap", "dual_gap", "ub_gap",
        "class", "selected", "mean_L", "max_L", "fixed_closed", "sparsified_vars", "ilp_seconds",
    };

    public static List<Family> DefaultFamilies() => new()
    {
        // Kochetov-Ivanenko analogues: k cheap facilities per customer (A), per facility (B), or both (C).
        new("gapA_k3", (n, m, s) => InstanceGenerator.GapClass(n, m, 3, 'A', s), new[] { 12, 16, 20 }),
        new("gapB_k3", (n, m, s) => InstanceGenerator.GapClass(n, m, 3, 'B', s), new[] { 12, 16, 20 }),
        new("gapC_k3", (n, m, s) => InstanceGenerator.GapClass(n, m, 3, 'C', s), new[] { 12, 16, 20 }),
        // Control family: uniform random costs, typically a small duality gap.
        new("unif", (n, m, s) => InstanceGenerator.UniformRandom(n, m, s), new[] { 12, 16, 20 }),
    };

    /// <param name="perSize">Instances to select per family and size.</param>
    /// <param name="maxTries">Candidates to draw per family and size before giving up.</param>
    /// <param name="customersPerFacility">n = ratio * m (classes B and C force n = m).</param>
    public static void Run(int perSize, int maxTries, double minLpGap, double minUbGap, double customersPerFacility, double timeLimit, int baseSeed = 1000)
    {
        if (!GurobiSolver.Available)
            throw new InvalidOperationException("hardgen needs Gurobi for the ILP optimum and the LP relaxation (no enumeration is used).");
        var outDir = Path.Combine(RepoPaths.RawInstances, "hard");
        Directory.CreateDirectory(outDir);
        var csvPath = Path.Combine(RepoPaths.Data, "hard_candidates.csv");
        using var csv = new CsvWriter(csvPath, Header);
        var list = new List<string>();
        foreach (var fam in DefaultFamilies())
        {
            foreach (int m in fam.Sizes)
            {
                // Classes B and C are square, as in the UflLib originals; class B with n = 2m is almost always easy.
                int n = fam.Name.StartsWith("gapB") || fam.Name.StartsWith("gapC") ? m : (int)Math.Round(customersPerFacility * m);
                int selected = 0, tries = 0;
                var classes = new Dictionary<string, int>();
                while (selected < perSize && tries < maxTries)
                {
                    int seed = baseSeed + tries++;
                    var inst = fam.Make(n, m, seed);
                    var ilp = GurobiSolver.SolveIlp(inst, timeLimit);
                    if (!ilp.Optimal) continue;
                    var lp = GurobiSolver.SolveLp(inst, timeLimit);
                    var dual = DualAscent.Run(inst);
                    double opt = ilp.Value, tol = 1e-6 * (1 + Math.Abs(opt));
                    double lpGap = (opt - lp.Value) / opt, dualGap = (opt - dual.LowerBound) / opt, ubGap = (dual.UpperBound - opt) / opt;
                    string cls = dual.LowerBound >= opt - tol ? "dual_closed"
                               : lp.Value >= opt - tol ? "lp_integral"
                               : dual.UpperBound <= opt + tol ? "ub_optimal"
                               : "hard";
                    bool pick = cls == "hard" && lpGap >= minLpGap && ubGap >= minUbGap;
                    classes[cls] = classes.GetValueOrDefault(cls) + 1;
                    int sparseVars = ChainModel.Build(inst, dual.Allowed, upper: true).Bqm.NumVars;
                    csv.Row(inst.Name, fam.Name, n, m, seed, opt, lp.Value, dual.LowerBound, dual.UpperBound, lpGap, dualGap, ubGap,
                            cls, pick, dual.MeanChainLength, dual.MaxChainLength, dual.FixedClosedCount, sparseVars, ilp.Seconds);
                    if (!pick) continue;
                    selected++;
                    var path = Path.Combine(outDir, inst.Name + ".txt");
                    InstanceReaders.WriteMatrix(inst, path);
                    File.WriteAllText(path + ".opt", opt.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + Environment.NewLine);
                    list.Add($"data/raw/hard/{inst.Name}.txt");
                    Console.WriteLine($"[hardgen] {inst.Name}: OPT={opt:F1} LP gap {lpGap:P2} dual gap {dualGap:P2} UB gap {ubGap:P2} meanL={dual.MeanChainLength:F2} -> selected ({selected}/{perSize})");
                }
                csv.Flush();
                Console.WriteLine($"[hardgen] {fam.Name} m={m} n={n}: {selected}/{perSize} selected after {tries} candidates; " +
                                  string.Join(", ", classes.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key} {kv.Value}")));
            }
        }
        var lst = Path.Combine(RepoPaths.Data, "bench_hard.lst");
        File.WriteAllLines(lst, new[] { "# Small hard instances selected by hardgen (LP gap and dual-heuristic gap both nonzero)" }.Concat(list));
        Console.WriteLine($"[hardgen] wrote {csvPath}, {list.Count} instances to {outDir}, list {lst}");
    }
}
