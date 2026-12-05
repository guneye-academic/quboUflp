using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;

namespace QuboUflp.Experiments;

/// <summary>Logical sizes, coefficient ranges and degrees of every model on every instance (Table "sizes" of the paper).</summary>
public static class ModelSizes
{
    public static readonly string[] Header =
    {
        "instance", "n", "m", "lb", "ub", "rel_gap", "fixed_closed", "mean_L", "max_L",
        "model", "vars", "couplings", "max_coef", "min_coef", "range", "degree", "monomials",
        "facility_vars", "auxiliary_vars", "ising_max_h", "ising_max_j", "ising_min", "ising_range",
        "resolution", "precision_ratio",
    };

    /// <summary>
    /// Smallest positive difference the objective must resolve: the smallest positive cost increment between two
    /// sorted service costs of a customer, or the smallest positive fixed cost. On integer data this is at least 1.
    /// </summary>
    public static double Resolution(UflpInstance inst)
    {
        double r = double.PositiveInfinity;
        for (int i = 0; i < inst.N; i++)
            for (int k = 0; k + 1 < inst.M; k++)
            {
                double d = inst.Increment(i, k);
                if (d > 1e-12) r = Math.Min(r, d);
            }
        foreach (var f in inst.F) if (f > 1e-12) r = Math.Min(r, f);
        return double.IsPositiveInfinity(r) ? 1 : r;
    }

    public static void Run(IEnumerable<UflpInstance> instances, int[] truncationLevels, string csvPath, int maxVars = 20000)
    {
        using var csv = new CsvWriter(csvPath, Header);
        foreach (var inst in instances)
        {
            var dual = DualAscent.Run(inst);
            double resolution = Resolution(inst);
            Console.WriteLine($"[sizes] {inst}  LB={dual.LowerBound:F3} UB={dual.UpperBound:F3} gap={dual.RelativeGap:P2} fixed={dual.FixedClosedCount} meanL={dual.MeanChainLength:F2} maxL={dual.MaxChainLength}");
            void Row(string model, Bqm? bqm, PolynomialModel? poly, int? facilityVars = null)
            {
                var ising = bqm?.IsingStats();
                int? fv = facilityVars ?? (bqm != null ? bqm.Names.Count(nm => nm.StartsWith("y")) : null);
                csv.Row(inst.Name, inst.N, inst.M, dual.LowerBound, dual.UpperBound, dual.RelativeGap, dual.FixedClosedCount,
                        dual.MeanChainLength, dual.MaxChainLength, model,
                        bqm?.NumVars, bqm?.NumCouplings, bqm?.MaxAbsCoefficient(), bqm?.MinAbsNonzeroCoefficient(), bqm?.DynamicRange(),
                        poly?.Degree, poly?.MonomialCount,
                        fv, bqm != null && fv != null ? bqm.NumVars - fv : null,
                        ising?.MaxH, ising?.MaxJ, ising?.MinNonzero, ising?.Range,
                        resolution, ising != null ? Math.Max(ising.Value.MaxH, ising.Value.MaxJ) / resolution : null);
            }

            long assignVars = (long)inst.N * inst.M + inst.M, chainVars = inst.M + (long)inst.N * Math.Max(0, inst.M - 3);
            if (assignVars <= maxVars && AssignmentModel.Couplings(inst) <= AssignmentModel.MaxCouplings)
            {
                Row("assignment_generic", AssignmentModel.Build(inst, AssignmentPenalty.Generic).Bqm, null);
                Row("assignment_fraction50", AssignmentModel.Build(inst, AssignmentPenalty.FractionOfBound, dual.UpperBound, 0.5).Bqm, null);
                Row("assignment_exact", AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound).Bqm, null);
            }
            else Console.WriteLine($"[sizes] {inst.Name}: assignment models skipped (limits: {maxVars} variables, {AssignmentModel.MaxCouplings} couplings); analytic size is {assignVars} variables, {(long)inst.N * inst.M * (inst.M - 1) / 2 + (long)inst.N * inst.M} couplings");

            var full = Lists.Full(inst);
            // The full polynomial has up to n(m-1) prefix monomials of length up to m; above 200,000 customer-facility
            // pairs (e.g. 500 x 500) it is not built, and its size is known analytically: degree m-1, n(m-1) monomials.
            if ((long)inst.N * inst.M <= 200000) Row("hubo_full", null, PolynomialModel.Build(inst, full, upper: false));
            else Console.WriteLine($"[sizes] {inst.Name}: hubo_full not built (n*m > 200000); at most {(long)inst.N * (inst.M - 1)} monomials of degree <= {inst.M - 1}");
            var red = Reduction.Compute(inst, dual);
            Row("hubo_sparsified", null, PolynomialModel.Build(inst, red.Allowed, upper: true));
            if (chainVars <= maxVars) Row("chain_full", ChainModel.Build(inst, full, upper: false).Bqm, null);
            else Console.WriteLine($"[sizes] {inst.Name}: chain_full skipped ({chainVars} variables > --maxvars {maxVars}); analytic size is at most {chainVars} variables, {(long)inst.N * (3 * (inst.M - 3) + 1)} couplings");
            Row("chain_sparsified", ChainModel.Build(inst, red.Allowed, upper: true).Bqm, null);
            foreach (int k in truncationLevels)
            {
                if (k < 2 || k > inst.M) continue;
                var tl = Lists.Truncate(full, k);
                Row($"chain_lower_K{k}", ChainModel.Build(inst, tl, upper: false).Bqm, PolynomialModel.Build(inst, tl, upper: false));
                Row($"chain_upper_K{k}", ChainModel.Build(inst, tl, upper: true).Bqm, PolynomialModel.Build(inst, tl, upper: true));
            }
            csv.Flush();
        }
        Console.WriteLine($"[sizes] wrote {csvPath}");
    }
}
