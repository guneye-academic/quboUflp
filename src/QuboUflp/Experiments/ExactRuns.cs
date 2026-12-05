using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// Gurobi on the integer program (reference optimum) and on each QUBO model, to certify the
/// exactness theorems numerically: every model's minimum must equal the ILP optimum, and the
/// truncated models must bracket it.
/// </summary>
public static class ExactRuns
{
    public static readonly string[] Header =
    {
        "instance", "n", "m", "model", "kind", "status", "value", "bound", "true_cost_of_argmin", "seconds", "check_passed", "value_matches_opt", "published_optimum",
    };

    /// <summary>
    /// What a model must satisfy against the ILP optimum: an exact model's minimum equals it; a lower
    /// truncated model's minimum is at most it (and its argmin's true cost at least it); an upper
    /// truncated model's minimum is at least it, and the true cost of its argmin lies between the
    /// optimum and the model value (Prop. sandwich: F(y) <= F_U^K(y), with equality only when every
    /// customer is served within its K nearest facilities).
    /// </summary>
    private static bool Check(string kind, double opt, double value, double trueCost, bool optimal)
    {
        double tol = 1e-5 * (1 + Math.Abs(opt)); // Gurobi's linearization leaves QUBO objective values off by ~1e-5 relative
        if (!optimal || double.IsNaN(value)) return false;
        return kind switch
        {
            "exact" => Math.Abs(value - opt) <= tol,
            "lower" => value <= opt + tol && (double.IsNaN(trueCost) || trueCost >= opt - tol),
            "upper" => value >= opt - tol && !double.IsNaN(trueCost) && trueCost <= value + tol && trueCost >= opt - tol,
            _ => false,
        };
    }

    /// <param name="maxVars">Models with more binary variables than this are skipped (the assignment QUBO at 500x500 has 250,500 variables and 62 million couplings).</param>
    /// <summary>Optional filter (--exact-models): only models whose name starts with one of these are solved. The ILP and
    /// the reduction rows always run. Null = all models. Used when a run only needs the models a configuration changes.</summary>
    public static string[]? Models { get; set; }

    public static void Run(IEnumerable<UflpInstance> instances, int[] truncationLevels, string csvPath, double timeLimit = 600, int maxVars = 20000)
    {
        if (!GurobiSolver.Available)
        {
            Console.WriteLine("[exact] Gurobi not compiled in; skipping. Set GUROBI_HOME and rebuild.");
            return;
        }
        using var csv = new CsvWriter(csvPath, Header);
        foreach (var inst in instances)
        {
            var ilp = GurobiSolver.SolveIlp(inst, timeLimit);
            string pub = double.IsNaN(inst.KnownOptimum) ? "" :
                (Math.Abs(inst.KnownOptimum - ilp.Value) <= 1e-6 * (1 + Math.Abs(ilp.Value)) ? " = published" : $" != published {inst.KnownOptimum:F3}");
            Console.WriteLine($"[exact] {inst.Name} ILP {ilp.Status} opt={ilp.Value:F3} in {ilp.Seconds:F2}s{pub}");
            csv.Row(inst.Name, inst.N, inst.M, "ilp", "reference", ilp.Status, ilp.Value, ilp.Bound, ilp.Value, ilp.Seconds, ilp.Optimal, true, inst.KnownOptimum);
            double opt = ilp.Value;
            var dsw = System.Diagnostics.Stopwatch.StartNew();
            var dual = DualAscent.Run(inst);
            dsw.Stop();
            Console.WriteLine($"[exact] {inst.Name} dual_ascent          LB={dual.LowerBound:F3} UB={dual.UpperBound:F3} gap={dual.RelativeGap:P2} " +
                              $"LB/opt={dual.LowerBound / opt:F4} fixed={dual.FixedClosedCount}/{inst.M} meanL={dual.MeanChainLength:F2} maxL={dual.MaxChainLength} {dsw.Elapsed.TotalSeconds:F3}s");
            // value = UB (feasible cost), bound = LB, true cost = UB; check = LB <= opt <= UB.
            csv.Row(inst.Name, inst.N, inst.M, "dual_ascent", "preprocessing", $"fixed={dual.FixedClosedCount};meanL={dual.MeanChainLength:F2};maxL={dual.MaxChainLength}",
                    dual.UpperBound, dual.LowerBound, dual.UpperBound, dsw.Elapsed.TotalSeconds,
                    dual.LowerBound <= opt + 1e-6 * (1 + Math.Abs(opt)) && dual.UpperBound >= opt - 1e-6 * (1 + Math.Abs(opt)),
                    Math.Abs(dual.UpperBound - opt) <= 1e-6 * (1 + Math.Abs(opt)), inst.KnownOptimum);

            void RunBqm(string name, string kind, Bqm bqm, Func<bool[], bool[]?> decode, int[] facilityVars)
            {
                if (Models != null && !Models.Any(mdl => name.StartsWith(mdl, StringComparison.Ordinal))) return;
                var r = GurobiSolver.SolveBqm(bqm, timeLimit, atLeastOneOf: facilityVars);
                bool hasSolution = !double.IsNaN(r.Value);
                var open = hasSolution ? decode(r.Sample) : null;
                double trueCost = open == null || !open.Any(b => b) ? double.NaN : inst.Evaluate(open);
                bool passed = Check(kind, opt, r.Value, trueCost, r.Optimal);
                bool valueMatches = hasSolution && Math.Abs(r.Value - opt) <= 1e-6 * (1 + Math.Abs(opt));
                // FAILED only when the model claims optimality and the check fails; a time limit is not a failure
                string verdict = passed ? "ok"
                    : !hasSolution ? r.Status
                    : !r.Optimal ? $"{r.Status} (incumbent {(valueMatches ? "matches opt" : "above opt")}, no proof)"
                    : "FAILED";
                Console.WriteLine($"[exact] {inst.Name} {name,-20} {r.Status} value={r.Value:F3} trueCost={trueCost:F3} {r.Seconds:F2}s check={verdict}");
                csv.Row(inst.Name, inst.N, inst.M, name, kind, r.Status, r.Value, r.Bound, trueCost, r.Seconds, passed, valueMatches, inst.KnownOptimum);
            }

            void Skip(string name, long vars)
            {
                Console.WriteLine($"[exact] {inst.Name} {name,-20} skipped ({vars} variables > --maxvars {maxVars})");
                csv.Row(inst.Name, inst.N, inst.M, name, "exact", "SKIPPED", double.NaN, double.NaN, double.NaN, 0.0, false, false, inst.KnownOptimum);
            }
            long assignVars = (long)inst.N * inst.M + inst.M, chainVars = inst.M + (long)inst.N * Math.Max(0, inst.M - 3);
            // QA1, QA2 and H-Q-Ros are built only when --exact-models names them, so the profiles of the earlier runs
            // (without a filter) still reproduce their archived outputs; some of these builds take seconds.
            bool Wanted(string name) => Models != null && Models.Any(mdl => name.StartsWith(mdl, StringComparison.Ordinal));
            if (assignVars <= maxVars && AssignmentModel.Couplings(inst) <= AssignmentModel.MaxCouplings)
            {
                var exactA = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound);
                RunBqm("assignment_exact", "exact", exactA.Bqm, s => { var (ok, open, _) = exactA.Decode(s); return ok ? open : null; }, exactA.YVar);
                // QA1 and QA2: the literature's weights, the generic bound of Broesamle and Nickel and 0.5 OPT of Li et al.
                if (Wanted("assignment_generic"))
                {
                    var g = AssignmentModel.Build(inst, AssignmentPenalty.Generic);
                    RunBqm("assignment_generic", "exact", g.Bqm, s => { var (ok, open, _) = g.Decode(s); return ok ? open : null; }, g.YVar);
                }
                if (Wanted("assignment_half_opt"))
                {
                    var h = AssignmentModel.Build(inst, AssignmentPenalty.FractionOfBound, bound: opt, fraction: 0.5);
                    RunBqm("assignment_half_opt", "exact", h.Bqm, s => { var (ok, open, _) = h.Decode(s); return ok ? open : null; }, h.YVar);
                }
            }
            else
            {
                Console.WriteLine($"[exact] {inst.Name} assignment_exact     {AssignmentModel.Couplings(inst)} couplings > {AssignmentModel.MaxCouplings}");
                Skip("assignment_exact", assignVars);
                if (Wanted("assignment_generic")) Skip("assignment_generic", assignVars);
                if (Wanted("assignment_half_opt")) Skip("assignment_half_opt", assignVars);
            }
            if (chainVars <= maxVars)
            {
                var chainFull = ChainModel.Build(inst, Lists.Full(inst), upper: false);
                RunBqm("chain_full", "exact", chainFull.Bqm, chainFull.Decode, chainFull.YVar);
            }
            else Skip("chain_full", chainVars);
            // H-Q-Ros: Rosenberg's quadratization of the same polynomial, skipped where the greedy reduction is intractable.
            if (Wanted("rosenberg_full"))
            {
                var fullLists = Lists.Full(inst);
                double work = RosenbergModel.PairWork(inst, fullLists, upper: false);
                if (chainVars <= maxVars && work <= RosenbergModel.MaxPairWork)
                {
                    var ros = RosenbergModel.Build(inst, fullLists, upper: false);
                    RunBqm("rosenberg_full", "exact", ros.Bqm, ros.Decode, ros.YVar);
                }
                else
                {
                    Console.WriteLine($"[exact] {inst.Name} rosenberg_full       pair work {work:G3} > {RosenbergModel.MaxPairWork:G1}, skipped");
                    Skip("rosenberg_full", chainVars);
                }
            }
            var red = Reduction.Compute(inst, dual);
            if (red.Mode != "dualoc")
            {
                Console.WriteLine($"[exact] {inst.Name} reduction_{red.Mode}       LB={red.LowerBound:F3} UB={red.UpperBound:F3} facilities={red.Active.Length}/{inst.M} " +
                                  $"meanL={red.Allowed.Average(l => l.Length):F2} maxL={red.Allowed.Max(l => l.Length)} {red.Seconds:F2}s");
                csv.Row(inst.Name, inst.N, inst.M, $"reduction_{red.Mode}", "preprocessing",
                        $"facilities={red.Active.Length};meanL={red.Allowed.Average(l => l.Length):F2};maxL={red.Allowed.Max(l => l.Length)}",
                        red.UpperBound, red.LowerBound, red.UpperBound, red.Seconds,
                        red.LowerBound <= opt + 1e-6 * (1 + Math.Abs(opt)) && red.UpperBound >= opt - 1e-6 * (1 + Math.Abs(opt)),
                        Math.Abs(red.UpperBound - opt) <= 1e-6 * (1 + Math.Abs(opt)), inst.KnownOptimum);
            }
            var chainSparse = ChainModel.Build(inst, red.Allowed, upper: true);
            RunBqm("chain_sparsified", "exact", chainSparse.Bqm, chainSparse.Decode, chainSparse.YVar);
            // QA3-R, the assignment QUBO with the exact weights on the same reduced lists; built only when --exact-models
            // names it exactly (a prefix such as "assignment_exact" does not select it)
            if (Models != null && Models.Contains("assignment_exact_reduced"))
            {
                long rv = AssignmentModel.Variables(red.Allowed);
                if (rv <= maxVars && AssignmentModel.Couplings(red.Allowed) <= AssignmentModel.MaxCouplings)
                {
                    var qar = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound, lists: red.Allowed);
                    RunBqm("assignment_exact_reduced", "exact", qar.Bqm, s => { var (ok, open, _) = qar.Decode(s); return ok ? open : null; }, qar.YVar);
                }
                else Skip("assignment_exact_reduced", rv);
            }
            foreach (int k in truncationLevels)
            {
                if (k < 2 || k > inst.M) continue;
                var tl = Lists.Truncate(Lists.Full(inst), k);
                var lo = ChainModel.Build(inst, tl, upper: false);
                RunBqm($"lower_K{k}", "lower", lo.Bqm, lo.Decode, lo.YVar);
                var up = ChainModel.Build(inst, tl, upper: true);
                RunBqm($"upper_K{k}", "upper", up.Bqm, up.Decode, up.YVar);
            }
            csv.Flush();
        }
        Console.WriteLine($"[exact] wrote {csvPath}");
    }
}
