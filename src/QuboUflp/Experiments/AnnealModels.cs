using QuboUflp.Dual;
using QuboUflp.Model;
using QuboUflp.Qubo;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// The models as they are sampled (annealing), built in one place so that the files exported for D-Wave's annealer
/// (<see cref="Export"/>) and the models PSA samples in process (<see cref="Pipeline"/>) are identical by construction.
///
/// Sampled models carry the exclusion term for the all-closed string at the working weights of the paper's remark on
/// sufficient versus working weights: LambdaFactor times the threshold UB_1 - sum_i c_i^(m) of the exactness theorem
/// (exact solvers need nothing more, a single-flip annealer at the threshold is trapped at y = 0); for the lower
/// truncated model the threshold UB_1 - sum_i c_i^(K); for the upper truncated model at least one mean fixed cost.
///
/// Names (paper names in brackets): assignment_generic (QA1), assignment_half_opt (QA2), assignment_exact (QA3),
/// hubo_full (H), hubo_sparsified (H-R with --reduction lp), rosenberg_full (H-Q-Ros), chain_full (H-Q-Chain),
/// chain_sparsified (H-RQ-DA with --reduction linear, H-RQ-LP with --reduction lp), lower_K{k} and upper_K{k}
/// (H-TQ-L, H-TQ-U).
/// </summary>
public static class AnnealModels
{
    /// <summary>Largest total degree (sum over the monomials of their degree) of a HUBO that PSA samples.</summary>
    public const double MaxHuboWork = 2e8;

    public static double Lambda(UflpInstance inst)
    {
        double raw = inst.Ub1() - inst.SumFarthest();
        return raw >= 0 ? Export.LambdaFactor * raw + 1e-6 * (1 + Math.Abs(inst.Ub1())) : 0;
    }

    public static double LambdaLow(UflpInstance inst, int k)
    {
        double sumK = 0;
        for (int i = 0; i < inst.N; i++) sumK += inst.C[i, inst.Order[i][k - 1]];
        double raw = inst.Ub1() - sumK;
        return raw >= 0 ? Export.LambdaFactor * raw + 1e-6 * (1 + Math.Abs(inst.Ub1())) : 0;
    }

    public static double LambdaUp(UflpInstance inst) => Math.Max(Lambda(inst), inst.F.Average());

    /// <summary>Reference value: published optimum, else best known value, else Gurobi's ILP value, else the dual UB.</summary>
    public static (double Value, string Kind) Reference(UflpInstance inst, double gurobiTime)
    {
        if (!double.IsNaN(inst.KnownOptimum)) return (inst.KnownOptimum, "published");
        if (!double.IsNaN(inst.BestKnown)) return (inst.BestKnown, "best_known");
        if (GurobiSolver.Available) return (GurobiSolver.SolveIlp(inst, gurobiTime).Value, "gurobi");
        return (DualAscent.Run(inst).UpperBound, "dual_ub");
    }

    /// <summary>A sampled model: its problem for PSA, its QUBO (null for the HUBOs), and its decoder to (feasible, cost).</summary>
    public sealed record Sampled(string Name, PsaProblem Problem, Bqm? Qubo, Func<bool[], (bool Feasible, double Cost)> Score)
    {
        /// <summary>Variable of facility j (y_j), or -1 if j is fixed closed. Set for every model.</summary>
        public int[] FacilityVar { get; init; } = Array.Empty<int>();
        /// <summary>Variable of x_ij for the assignment QUBOs (decoding checks each customer is assigned once, to an open facility).</summary>
        public int[,]? AssignVar { get; init; }
        /// <summary>The full bit string (facilities and auxiliaries) of an open set, for the quadratized models; null otherwise.
        /// Every auxiliary of these models is a product of facility-closed indicators, which the QAOA export reads off it.</summary>
        public Func<bool[], bool[]>? Embed { get; init; }
    }

    /// <summary>
    /// Builds the named model, or returns null with a reason when it is not built (size guards, unknown name).
    /// </summary>
    /// <param name="exclusion">Include the exclusion term for the all-closed string (annealing). QAOA discards that string
    /// when decoding and builds its models without it, which saves the m - 2 auxiliaries of its quadratization.</param>
    public static (Sampled? Model, string Reason) Build(string name, UflpInstance inst, DualResult dual, ReductionResult red,
                                                        double reference, int maxVars, bool exclusion = true)
    {
        double lam = exclusion ? Lambda(inst) : 0;
        var full = Lists.Full(inst);
        long assignVars = (long)inst.N * inst.M + inst.M, chainVars = inst.M + (long)inst.N * Math.Max(0, inst.M - 3);
        Func<bool[], (bool, double)> ByFacilities(Func<bool[], bool[]?> decode) =>
            s => { var o = decode(s); return o == null ? (false, double.NaN) : (true, inst.Evaluate(o)); };

        if (name == "assignment_exact_reduced")
        {
            // QA3-R: the assignment QUBO with the exact weights on the reduced lists of the pipeline's configuration
            long vars = AssignmentModel.Variables(red.Allowed);
            if (vars > maxVars || AssignmentModel.Couplings(red.Allowed) > AssignmentModel.MaxCouplings)
                return (null, $"reduced assignment model too large ({vars} variables)");
            var ar = AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound, lists: red.Allowed);
            return (new Sampled(name, PsaProblem.FromBqm(ar.Bqm), ar.Bqm, s => { var (ok, _, cost) = ar.Decode(s); return (ok, cost); })
                    { FacilityVar = ar.YVar, AssignVar = ar.XVar }, "");
        }

        if (name.StartsWith("assignment_"))
        {
            if (assignVars > maxVars || AssignmentModel.Couplings(inst) > AssignmentModel.MaxCouplings)
                return (null, $"assignment model too large ({assignVars} variables)");
            AssignmentModel a = name switch
            {
                "assignment_exact" => AssignmentModel.Build(inst, AssignmentPenalty.Exact, dual.UpperBound),
                "assignment_generic" => AssignmentModel.Build(inst, AssignmentPenalty.Generic),
                "assignment_half_opt" => AssignmentModel.Build(inst, AssignmentPenalty.FractionOfBound, bound: reference, fraction: 0.5),
                _ => throw new ArgumentException($"unknown model {name}")
            };
            return (new Sampled(name, PsaProblem.FromBqm(a.Bqm), a.Bqm, s => { var (ok, _, cost) = a.Decode(s); return (ok, cost); })
                    { FacilityVar = a.YVar, AssignVar = a.XVar }, "");
        }
        if (name == "hubo_full" || name == "hubo_sparsified")
        {
            var poly = name == "hubo_full"
                ? PolynomialModel.Build(inst, full, upper: false, zeroExclusion: lam)
                : PolynomialModel.Build(inst, red.Allowed, upper: true, zeroExclusion: lam);
            double work = poly.Monomials.Sum(t => (double)t.Facilities.Length);
            if (work > MaxHuboWork) return (null, $"HUBO too large (total degree {work:G3})");
            return (new Sampled(name, PsaProblem.FromPolynomial(poly), null,
                                s => s.Any(b => b) ? (true, inst.Evaluate(s)) : (false, double.NaN))
                    { FacilityVar = Enumerable.Range(0, inst.M).ToArray() }, "");
        }
        if (name == "chain_full")
        {
            if (chainVars > maxVars) return (null, $"chain model too large ({chainVars} variables)");
            var c = ChainModel.Build(inst, full, upper: false, zeroExclusion: lam);
            return (new Sampled(name, PsaProblem.FromBqm(c.Bqm), c.Bqm, ByFacilities(c.Decode)) { FacilityVar = c.YVar, Embed = c.Embed }, "");
        }
        if (name == "rosenberg_full")
        {
            if (chainVars > maxVars) return (null, $"model too large ({chainVars} variables)");
            double work = RosenbergModel.PairWork(inst, full, upper: false);
            if (work > RosenbergModel.MaxPairWork) return (null, $"pair work {work:G3} > {RosenbergModel.MaxPairWork:G1}");
            var r = RosenbergModel.Build(inst, full, upper: false, zeroExclusion: lam);
            return (new Sampled(name, PsaProblem.FromBqm(r.Bqm), r.Bqm, ByFacilities(r.Decode)) { FacilityVar = r.YVar, Embed = r.Embed }, "");
        }
        if (name == "chain_sparsified")
        {
            var c = ChainModel.Build(inst, red.Allowed, upper: true, zeroExclusion: lam);
            return (new Sampled(name, PsaProblem.FromBqm(c.Bqm), c.Bqm, ByFacilities(c.Decode)) { FacilityVar = c.YVar, Embed = c.Embed }, "");
        }
        if ((name.StartsWith("lower_K") || name.StartsWith("upper_K")) && int.TryParse(name[7..], out int k))
        {
            if (k < 2 || k > inst.M) return (null, $"K = {k} outside 2..m");
            var tl = Lists.Truncate(full, k);
            var c = name.StartsWith("lower")
                ? ChainModel.Build(inst, tl, upper: false, zeroExclusion: exclusion ? LambdaLow(inst, k) : 0)
                : ChainModel.Build(inst, tl, upper: true, zeroExclusion: exclusion ? LambdaUp(inst) : 0);
            return (new Sampled(name, PsaProblem.FromBqm(c.Bqm), c.Bqm, ByFacilities(c.Decode)) { FacilityVar = c.YVar }, "");
        }
        return (null, "unknown model name");
    }
}
