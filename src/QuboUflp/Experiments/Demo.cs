using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// The no-argument path: a seeded 15 x 8 Euclidean instance, the dual ascent, numerical checks of
/// the identities behind the theorems on random open sets, a few annealer-stand-in runs, and
/// sample CSV files in data/. Runs in seconds.
/// </summary>
public static class Demo
{
    public static int Run()
    {
        var inst = InstanceGenerator.Euclidean(n: 15, m: 8, seed: 1);
        Console.WriteLine($"Demo instance: {inst}");
        Console.WriteLine($"  UB_1 = {inst.Ub1():F3}, sum of farthest costs = {inst.SumFarthest():F3} " +
                          $"(all-closed penalty needed: {inst.Ub1() > inst.SumFarthest()})");

        var dual = DualAscent.Run(inst);
        Console.WriteLine($"  dual ascent: LB = {dual.LowerBound:F3}, UB = {dual.UpperBound:F3}, gap = {dual.RelativeGap:P2}, " +
                          $"passes = {dual.AscentPasses}, adjustments = {dual.AdjustmentAccepted}");
        Console.WriteLine($"  fixed closed: {dual.FixedClosedCount}/{inst.M}; chain lengths after sparsification: " +
                          $"mean {dual.MeanChainLength:F2}, max {dual.MaxChainLength} (full length {inst.M})");
        Console.WriteLine($"  UB solution opens: {string.Join(" ", Enumerable.Range(0, inst.M).Where(j => dual.UbOpen[j]))}");
        Console.WriteLine($"  warm start y0: {string.Join(" ", dual.WarmStart.Select(v => v.ToString("F2")))}");

        int failures = CheckIdentities(inst, dual);

        // Models and the annealer stand-in.
        var full = Lists.Full(inst);
        var models = new List<(string Name, Bqm Bqm, Func<bool[], bool[]?> Decode)>();
        var ex = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound);
        models.Add(("assignment_exact", ex.Bqm, s => { var (ok, o, _) = ex.Decode(s); return ok ? o : null; }));
        var chain = ChainModel.Build(inst, full, upper: false);
        models.Add(("chain_full", chain.Bqm, chain.Decode));
        var sparse = ChainModel.Build(inst, dual.Allowed, upper: true);
        models.Add(("chain_sparsified", sparse.Bqm, sparse.Decode));
        var l3 = ChainModel.Build(inst, Lists.Truncate(full, 3), upper: false);
        models.Add(("lower_K3_native", l3.Bqm, l3.Decode));
        var u2 = ChainModel.Build(inst, Lists.Truncate(full, 2), upper: true);
        models.Add(("upper_K2_native", u2.Bqm, u2.Decode));

        double reference = dual.UpperBound; string kind = "dual_ub";
        if (GurobiSolver.Available)
        {
            var r = GurobiSolver.SolveIlp(inst, 60);
            reference = r.Value; kind = r.Status;
            Console.WriteLine($"  Gurobi ILP: {r.Status} optimum = {r.Value:F3} ({r.Seconds:F2}s)");
        }
        else Console.WriteLine("  Gurobi not compiled in (set GUROBI_HOME); using the dual UB as reference.");

        var sa = new SaOptions(NumReads: 10, Sweeps: 800, Seed: 3);
        using var csv = new CsvWriter(Path.Combine(RepoPaths.Data, "demo_runs.csv"),
            "instance", "model", "vars", "couplings", "range", "reads", "decoded", "best_cost", "reference", "reference_kind", "gap_rel");
        Console.WriteLine("  annealer stand-in (simulated annealing), best decoded cost per model:");
        foreach (var (name, bqm, decode) in models)
        {
            var res = SimulatedAnnealing.Run(bqm, sa);
            int decoded = 0; double best = double.PositiveInfinity;
            foreach (var (sample, _) in res.Samples)
            {
                var open = decode(sample);
                if (open == null) continue;
                decoded++;
                best = Math.Min(best, inst.Evaluate(open));
            }
            double gap = double.IsPositiveInfinity(best) ? double.NaN : (best - reference) / reference;
            Console.WriteLine($"    {name,-18} vars {bqm.NumVars,4} couplings {bqm.NumCouplings,4} range {bqm.DynamicRange(),9:E2} " +
                              $"decoded {decoded,2}/{res.Samples.Count} best {best,9:F3} gap {gap,8:P2}");
            csv.Row(inst.Name, name, bqm.NumVars, bqm.NumCouplings, bqm.DynamicRange(), res.Samples.Count, decoded,
                    double.IsPositiveInfinity(best) ? double.NaN : best, reference, kind, gap);
        }

        // A size table on a slightly larger pair of instances, as a sample of the sweep output.
        var sizeSample = new List<UflpInstance>
        {
            InstanceGenerator.Euclidean(n: 40, m: 20, seed: 2),
            InstanceGenerator.GapLike(n: 30, m: 30, cheapPerCustomer: 5, seed: 3),
        };
        ModelSizes.Run(sizeSample, new[] { 2, 3, 5 }, Path.Combine(RepoPaths.Data, "demo_sizes.csv"));

        PolynomialModel.Build(inst, dual.Allowed, upper: true).Write(Path.Combine(RepoPaths.Data, "demo_hubo_sparsified.json"));
        sparse.Bqm.WriteQuboFile(Path.Combine(RepoPaths.Data, "demo_chain_sparsified.qubo"));
        Console.WriteLine($"  wrote demo CSV/QUBO/JSON files to {RepoPaths.Data}");
        Console.WriteLine(failures == 0 ? "  identity checks: all passed" : $"  identity checks: {failures} FAILED");
        return failures == 0 ? 0 : 1;
    }

    /// <summary>
    /// Numerical checks of the paper's identities on random open sets: Hammer--Beresnev identity,
    /// chain model at (y, w*(y)), sandwich F_L^K &lt;= F &lt;= F_U^K, sparsified model F^A &gt;= F with
    /// equality at the UB solution's servers, and the assignment QUBO at the embedded feasible point.
    /// </summary>
    public static int CheckIdentities(UflpInstance inst, DualResult dual, int trials = 300, int seed = 5)
    {
        var rng = new Random(seed);
        var full = Lists.Full(inst);
        var poly = PolynomialModel.Build(inst, full, upper: false);
        var chain = ChainModel.Build(inst, full, upper: false);
        var sparsePoly = PolynomialModel.Build(inst, dual.Allowed, upper: true);
        var sparseChain = ChainModel.Build(inst, dual.Allowed, upper: true);
        var assign = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound);
        var ks = new[] { 2, 3, Math.Min(5, inst.M) };
        var lower = ks.Select(k => PolynomialModel.Build(inst, Lists.Truncate(full, k), upper: false)).ToArray();
        var upper = ks.Select(k => PolynomialModel.Build(inst, Lists.Truncate(full, k), upper: true)).ToArray();
        var lowerChain = ks.Select(k => ChainModel.Build(inst, Lists.Truncate(full, k), upper: false)).ToArray();
        var upperChain = ks.Select(k => ChainModel.Build(inst, Lists.Truncate(full, k), upper: true)).ToArray();

        int failures = 0;
        double tol = 1e-6 * (1 + inst.Ub1());
        bool Close(double a, double b) => Math.Abs(a - b) <= tol;
        void Check(bool ok, string what) { if (!ok) { failures++; Console.WriteLine($"  CHECK FAILED: {what}"); } }

        for (int t = 0; t < trials; t++)
        {
            var open = new bool[inst.M];
            double pOpen = 0.15 + 0.7 * rng.NextDouble();
            for (int j = 0; j < inst.M; j++) open[j] = rng.NextDouble() < pOpen;
            if (!open.Any(b => b)) open[rng.Next(inst.M)] = true;
            double f = inst.Evaluate(open);

            Check(Close(poly.Evaluate(open), f), $"Hammer-Beresnev identity (poly={poly.Evaluate(open)}, F={f})");
            Check(Close(chain.ValueAt(open), f), $"chain model at (y,w*) (chain={chain.ValueAt(open)}, F={f})");
            Check(sparsePoly.Evaluate(open) >= f - tol, "sparsified polynomial >= F");
            Check(Close(sparseChain.ValueAt(open), sparsePoly.Evaluate(open)), "sparsified chain equals sparsified polynomial");
            Check(Close(assign.Bqm.Energy(assign.Embed(open)), f), "assignment QUBO at embedded feasible point");
            for (int q = 0; q < ks.Length; q++)
            {
                double lo = lower[q].Evaluate(open), up = upper[q].Evaluate(open);
                Check(lo <= f + tol && f <= up + tol, $"sandwich K={ks[q]} ({lo} <= {f} <= {up})");
                Check(Close(lowerChain[q].ValueAt(open), lo), $"lower chain K={ks[q]} equals polynomial");
                Check(Close(upperChain[q].ValueAt(open), up), $"upper chain K={ks[q]} equals polynomial");
            }
        }
        // Equality of the sparsified model at the UB solution (its servers are all allowed).
        Check(Close(sparsePoly.Evaluate(dual.UbOpen), inst.Evaluate(dual.UbOpen)), "sparsified model equals F at the UB solution");
        // Chain penalty exactness spot check: a false zero at rank 2 must not pay off.
        Check(chain.Penalty.All(p => p >= 0), "nonnegative chain penalties");
        Console.WriteLine($"  identity checks on {trials} random open sets: {(failures == 0 ? "passed" : failures + " failures")}");
        return failures;
    }
}
