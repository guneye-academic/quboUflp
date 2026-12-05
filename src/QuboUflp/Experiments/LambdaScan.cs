using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// Two penalty experiments for the manuscript.
///
/// lambda-check: does UB_1 &lt;= sum_i c_i^(m) hold, so that the assignment-free model needs no exclusion term
/// (Theorem 4.3: Lambda &gt; UB_1 - sum_i c_i^(m) suffices, and Lambda = 0 when that is negative)? Pure arithmetic.
///
/// lambda-scan: the penalty weights of Theorem 4.1 (assignment QUBO) and Theorem 4.6 (quadratized model) scaled by
/// lambda, each QUBO solved to optimality with Gurobi. A scaled model is exact on an instance when its minimum equals
/// OPT and its minimizer decodes to an optimal solution; the smallest exact lambda on the grid is the empirical
/// threshold. The quadratized model excludes y = 0 by a constraint, as in the exact runs, so only the gadget
/// penalties are scanned; the assignment model is solved as a plain QUBO.
/// </summary>
public static class LambdaScan
{
    public static readonly double[] Grid = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25 };

    public static void Check(IEnumerable<UflpInstance> instances, string csvPath)
    {
        using var csv = new CsvWriter(csvPath, new[] { "instance", "family", "n", "m", "ub1", "sum_farthest", "holds", "margin_rel" });
        int total = 0, holds = 0;
        var byFamily = new SortedDictionary<string, (int Total, int Holds, double MinMargin)>();
        foreach (var inst in instances)
        {
            double ub1 = inst.Ub1(), far = inst.SumFarthest();
            bool ok = ub1 <= far;
            double margin = (far - ub1) / far;
            string fam = FamilyOf(inst.Name);
            csv.Row(inst.Name, fam, inst.N, inst.M, ub1, far, ok ? 1 : 0, margin);
            total++; if (ok) holds++;
            var f = byFamily.TryGetValue(fam, out var prev) ? prev : (Total: 0, Holds: 0, MinMargin: double.PositiveInfinity);
            byFamily[fam] = (f.Total + 1, f.Holds + (ok ? 1 : 0), Math.Min(f.MinMargin, margin));
        }
        Console.WriteLine($"[lambda-check] UB_1 <= sum_i c_i^(m) on {holds} of {total} instances -> {csvPath}");
        foreach (var (fam, f) in byFamily)
            Console.WriteLine($"  {fam,-14} {f.Holds}/{f.Total}   smallest relative margin (sum far - UB_1)/sum far = {f.MinMargin:P1}");
    }

    public static void Scan(IEnumerable<UflpInstance> instances, string csvPath, double timeLimit = 120, int maxAssignmentVars = 600)
    {
        if (!GurobiSolver.Available) { Console.WriteLine("[lambda-scan] Gurobi not compiled in; skipping."); return; }
        using var csv = new CsvWriter(csvPath, new[] {
            "instance", "family", "n", "m", "model", "lambda", "opt", "qubo_min", "status", "minimizer_feasible",
            "minimizer_cost", "exact", "seconds" });
        foreach (var inst in instances)
        {
            var ilp = GurobiSolver.SolveIlp(inst, timeLimit);
            if (!ilp.Optimal) { Console.WriteLine($"[lambda-scan] {inst.Name}: ILP not closed, skipped"); continue; }
            double opt = ilp.Value, tol = 1e-5 * (1 + Math.Abs(opt));
            string fam = FamilyOf(inst.Name);
            bool doAssign = inst.N * inst.M + inst.M <= maxAssignmentVars;
            foreach (double lam in Grid)
            {
                if (doAssign)
                {
                    var am = AssignmentModel.Build(inst, AssignmentPenalty.Exact, inst.Ub1(), penaltyScale: lam);
                    var r = GurobiSolver.SolveBqm(am.Bqm, timeLimit);
                    var (feas, _, cost) = am.Decode(r.Sample);
                    bool exact = r.Optimal && Math.Abs(r.Value - opt) <= tol && feas && Math.Abs(cost - opt) <= tol;
                    csv.Row(inst.Name, fam, inst.N, inst.M, "assignment", lam, opt, r.Value, r.Status, feas ? 1 : 0,
                            feas ? cost : double.NaN, exact ? 1 : 0, r.Seconds);
                    Console.WriteLine($"[lambda-scan] {inst.Name,-28} assignment  lambda {lam,4:0.##}  min {r.Value,12:F2} vs opt {opt,12:F2}  feasible {feas}  exact {exact}");
                }
                var cm = ChainModel.Build(inst, Lists.Full(inst), upper: false, penaltyScale: lam);
                var rc = GurobiSolver.SolveBqm(cm.Bqm, timeLimit, atLeastOneOf: cm.YVar.Where(v => v >= 0).ToArray());
                var open = cm.Decode(rc.Sample);
                double ccost = open is null ? double.NaN : inst.Evaluate(open);
                bool cexact = rc.Optimal && Math.Abs(rc.Value - opt) <= tol && open is not null && Math.Abs(ccost - opt) <= tol;
                csv.Row(inst.Name, fam, inst.N, inst.M, "quadratized", lam, opt, rc.Value, rc.Status, open is null ? 0 : 1,
                        ccost, cexact ? 1 : 0, rc.Seconds);
                Console.WriteLine($"[lambda-scan] {inst.Name,-28} quadratized lambda {lam,4:0.##}  min {rc.Value,12:F2} vs opt {opt,12:F2}  exact {cexact}");
            }
            csv.Flush();
        }
        Console.WriteLine($"[lambda-scan] wrote {csvPath}");
    }

    public static string FamilyOf(string name)
    {
        var n = name.ToLowerInvariant();
        System.Text.RegularExpressions.Match g;
        if (n.StartsWith("cap7")) return "ORLIB-16";
        if (n.StartsWith("cap10")) return "ORLIB-25";
        if (n.StartsWith("cap13")) return "ORLIB-50";
        if (n.StartsWith("cap")) return "ORLIB";
        if ((g = System.Text.RegularExpressions.Regex.Match(n, @"^ga(\d+)([abc])")).Success) return $"KG-{g.Groups[1].Value}{g.Groups[2].Value}";
        if ((g = System.Text.RegularExpressions.Regex.Match(n, @"^\d+gap([abc])")).Success) return $"Gap-{g.Groups[1].Value.ToUpperInvariant()}";
        if ((g = System.Text.RegularExpressions.Regex.Match(n, @"^(gap[abc]|unif)_n\d+_m(\d+)")).Success) return $"{g.Groups[1].Value}-m{g.Groups[2].Value}";
        if (n.StartsWith("tiny")) return "tiny";
        return n;
    }
}
