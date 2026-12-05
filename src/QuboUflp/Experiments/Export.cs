using System.Text.Json;
using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;

namespace QuboUflp.Experiments;

/// <summary>
/// Writes everything the Python quantum runners (quantum/qaoa_hubo.py, quantum/anneal_qubo.py) need,
/// one folder per instance under data/export/&lt;instance&gt;/:
///   instance.json            f, c, published optimum, dual LB/UB, y_UB, dual-guided warm start y0
///   hubo_full.json           the assignment-free polynomial F in z (monomials with nonnegative coefficients)
///   hubo_sparsified.json     the same on the dual-sparsified lists (F^A)
///   assignment_exact.qubo    the assignment QUBO with the exact weights of Theorem 4.1
///   chain_full.qubo          chain quadratization of F
///   chain_sparsified.qubo    chain quadratization of F^A
///   assignment_exact_reduced.qubo   QA3-R, the assignment QUBO with the exact weights on the same reduced lists
///   warm_start.json          the bit vector (y_UB, w*(y_UB)) resp. (x*(y_UB), y_UB) for each .qubo model
/// </summary>
public static class Export
{
    /// <summary>HUBO files are written only up to this many facilities: they are inputs of the QAOA simulator, whose
    /// state vector has 2^m entries, and the full polynomial of a 500 x 500 instance would take hundreds of MB.</summary>
    public const int MaxHuboFacilities = 30;

    /// <summary>Multiple of the Theorem 4.5 threshold used as zero-exclusion weight in exported models (--lambda-factor).</summary>
    public static double LambdaFactor { get; set; } = 2.0;

    public static void Run(IEnumerable<UflpInstance> instances, int[] truncationLevels, string exportRoot, int maxVars = 20000)
    {
        foreach (var inst in instances)
        {
            var dir = Path.Combine(exportRoot, inst.Name);
            Directory.CreateDirectory(dir);
            var dual = DualAscent.Run(inst);
            var red = Reduction.Compute(inst, dual);
            // Theorem (exactness of the assignment-free model): Lambda > UB - sum_i c_i^(m) is needed for every minimizer to
            // be nonzero; with equality the all-closed string ties with the optimum, so the strict margin applies then too.
            // Theorem 4.5 gives the threshold; exact solvers need nothing more, but a single-flip annealer at the threshold is
            // trapped at y = 0 (the all-closed string then sits barely above the optimum behind gadget penalties). Exported
            // models therefore use LambdaFactor times the threshold (default 2, --lambda-factor).
            // The weights are computed in AnnealModels, which PSA uses too, so both annealers see the same models.
            double lambda = AnnealModels.Lambda(inst);

            var warm = new Dictionary<string, int[]>();
            var full = Lists.Full(inst);

            bool hubo = inst.M <= MaxHuboFacilities;
            if (hubo)
            {
                PolynomialModel.Build(inst, full, upper: false, zeroExclusion: lambda).Write(Path.Combine(dir, "hubo_full.json"));
                PolynomialModel.Build(inst, red.Allowed, upper: true, zeroExclusion: lambda).Write(Path.Combine(dir, "hubo_sparsified.json"));
            }

            long assignVars = (long)inst.N * inst.M + inst.M, chainVars = inst.M + (long)inst.N * Math.Max(0, inst.M - 3);
            if (assignVars <= maxVars && AssignmentModel.Couplings(inst) <= AssignmentModel.MaxCouplings)
            {
                var a = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound);
                a.Bqm.WriteQuboFile(Path.Combine(dir, "assignment_exact.qubo"));
                warm["assignment_exact"] = a.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();
                // QA1 and QA2, the literature's weights (generic bound; 0.5 times the reference value)
                double reference = AnnealModels.Reference(inst, 60).Value;
                foreach (var name in new[] { "assignment_generic", "assignment_half_opt" })
                {
                    var q = AnnealModels.Build(name, inst, dual, red, reference, maxVars).Model!;
                    q.Qubo!.WriteQuboFile(Path.Combine(dir, name + ".qubo"));
                }
            }
            if (chainVars <= maxVars)
            {
                var c = ChainModel.Build(inst, full, upper: false, zeroExclusion: lambda);
                c.Bqm.WriteQuboFile(Path.Combine(dir, "chain_full.qubo"));
                warm["chain_full"] = c.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();
            }
            // QA3-R: the assignment QUBO with the exact weights on the reduced lists of this run's configuration
            var (qar, qarWhy) = AnnealModels.Build("assignment_exact_reduced", inst, dual, red, double.NaN, maxVars);
            if (qar != null)
            {
                qar.Qubo!.WriteQuboFile(Path.Combine(dir, "assignment_exact_reduced.qubo"));
                var qa = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound, lists: red.Allowed);
                warm["assignment_exact_reduced"] = qa.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();
            }
            else Console.WriteLine($"[export] {inst.Name}: assignment_exact_reduced not exported ({qarWhy})");
            // H-Q-Ros: Rosenberg's quadratization of the same polynomial (skipped where the greedy reduction is intractable)
            var (ros, rosWhy) = AnnealModels.Build("rosenberg_full", inst, dual, red, double.NaN, maxVars);
            if (ros != null) ros.Qubo!.WriteQuboFile(Path.Combine(dir, "rosenberg_full.qubo"));
            else Console.WriteLine($"[export] {inst.Name}: rosenberg_full not exported ({rosWhy})");
            var s = ChainModel.Build(inst, red.Allowed, upper: true, zeroExclusion: lambda);
            s.Bqm.WriteQuboFile(Path.Combine(dir, "chain_sparsified.qubo"));
            warm["chain_sparsified"] = s.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();

            foreach (int k in truncationLevels)
            {
                if (k < 2 || k > inst.M) continue;
                var tl = Lists.Truncate(full, k);
                // Zero exclusion (Theorem 4.5) for the truncated models. The upper model prices y = 0 at sum_i c_i^(m), like
                // the full model, so it needs the same weight; the lower model prices y = 0 at sum_i c_i^(K), lower, so it needs
                // a larger one. Without it, on instances with large fixed costs (Koerkel-Ghosh class c) y = 0 is the global
                // minimizer of these QUBOs and an annealer returns it on every read.
                double lambdaLow = AnnealModels.LambdaLow(inst, k);
                var lo = ChainModel.Build(inst, tl, upper: false, zeroExclusion: lambdaLow);
                lo.Bqm.WriteQuboFile(Path.Combine(dir, $"lower_K{k}.qubo"));
                warm[$"lower_K{k}"] = lo.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();
                // Upper truncated models need more: truncation flattens the saving of opening a single facility (only the
                // customers that rank it among their K cheapest benefit), so for a single-flip annealer y = 0 can be a strict
                // local minimum even where Theorem 4.5 requires no exclusion at all (Koerkel-Ghosh class c). A weight of at
                // least one mean fixed cost makes leaving y = 0 energetically neutral; any positive weight keeps the model exact.
                double lambdaUp = AnnealModels.LambdaUp(inst);
                var up = ChainModel.Build(inst, tl, upper: true, zeroExclusion: lambdaUp);
                up.Bqm.WriteQuboFile(Path.Combine(dir, $"upper_K{k}.qubo"));
                warm[$"upper_K{k}"] = up.Embed(dual.UbOpen).Select(b => b ? 1 : 0).ToArray();
                if (hubo)
                {
                    PolynomialModel.Build(inst, tl, upper: false, zeroExclusion: lambdaLow).Write(Path.Combine(dir, $"hubo_lower_K{k}.json"));
                    PolynomialModel.Build(inst, tl, upper: true, zeroExclusion: lambdaUp).Write(Path.Combine(dir, $"hubo_upper_K{k}.json"));
                }
            }

            var c2 = new double[inst.N][];
            for (int i = 0; i < inst.N; i++) { c2[i] = new double[inst.M]; for (int j = 0; j < inst.M; j++) c2[i][j] = inst.C[i, j]; }
            var bundle = new
            {
                name = inst.Name, n = inst.N, m = inst.M, f = inst.F, c = c2,
                known_optimum = double.IsNaN(inst.KnownOptimum) ? (double?)null : inst.KnownOptimum,
                best_known = double.IsNaN(inst.BestKnown) ? (double?)null : inst.BestKnown,
                dual_lb = dual.LowerBound, dual_ub = dual.UpperBound,
                y_ub = dual.UbOpen.Select(b => b ? 1 : 0).ToArray(),
                y0 = dual.WarmStart,
                fixed_closed = dual.FixedClosed.Select(b => b ? 1 : 0).ToArray(),
                allowed_lengths = red.Allowed.Select(a => a.Length).ToArray(),
                // configuration B bundles carry the reduction; the Python runners then restrict the circuit to "active"
                reduction = red.Mode == "dualoc" ? null : new
                {
                    mode = red.Mode, lb = red.LowerBound, ub = red.UpperBound, active = red.Active, lists = red.Allowed,
                },
                zero_exclusion = lambda,
                sum_farthest = inst.SumFarthest(), ub1 = inst.Ub1(),
            };
            var opts = new JsonSerializerOptions { WriteIndented = false };
            File.WriteAllText(Path.Combine(dir, "instance.json"), JsonSerializer.Serialize(bundle, opts));
            File.WriteAllText(Path.Combine(dir, "warm_start.json"), JsonSerializer.Serialize(warm, opts));
            Console.WriteLine($"[export] {inst.Name}: {Directory.GetFiles(dir).Length} files -> {dir} (reduction {red.Mode}: LB={red.LowerBound:F1} UB={red.UpperBound:F1} facilities={red.Active.Length}/{inst.M} meanL={red.Allowed.Average(l => l.Length):F2})");
        }
    }
}
