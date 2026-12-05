using System.Text.Json;
using QuboUflp.Dual;
using QuboUflp.Model;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>
/// Writes every model that fits in --max-qubits qubits as a generic polynomial for quantum/qaoa_models.py:
/// data/qaoa_models/&lt;instance&gt;/&lt;model&gt;.json with the instance data (f, c, reference), the polynomial
/// offset + sum_t c_t prod lit (literal = 2 var + negated), and the decoding map (facility variables; assignment
/// variables for the assignment QUBOs). Models are built by AnnealModels without the exclusion term (QAOA discards the
/// all-closed string when decoding). H-R keeps only the facilities its LP-reduced lists contain: the others are fixed
/// closed (y_j = 0) and substituted out, as in the configuration-P register of the paper.
/// Model names (paper names): assignment_generic (QA1), assignment_half_opt (QA2), assignment_exact (QA3), hubo_full (H),
/// hubo_sparsified (H-R), rosenberg_full (H-Q-Ros), chain_full (H-Q-Chain), chain_sparsified_da (H-RQ-DA),
/// chain_sparsified_lp (H-RQ-LP), lower_K{k} (H-TQ-L, k >= 3; K = 2 is linear), upper_K{k} (H-TQ-U).
/// </summary>
public static class QaoaExport
{
    public static void Run(IEnumerable<UflpInstance> instances, string outDir, int maxQubits, int[] ks)
    {
        var saved = Reduction.Mode;
        int written = 0;
        try
        {
            foreach (var inst in instances)
            {
                var dual = DualAscent.Run(inst);
                Reduction.Mode = ReductionMode.Linear;
                var redDa = Reduction.Compute(inst, dual);
                ReductionResult? redLp = null;
                try { Reduction.Mode = ReductionMode.Lp; redLp = Reduction.Compute(inst, dual); }
                catch (Exception e) { Console.WriteLine($"[qaoa-export] {inst.Name}: LP reduction unavailable ({e.Message})"); }
                Reduction.Mode = saved;
                var (reference, kind) = AnnealModels.Reference(inst, 60);
                var dir = Path.Combine(outDir, inst.Name);

                var plan = new List<(string File, string Code, string Paper, int? K, ReductionResult? Red)>
                {
                    ("assignment_generic", "assignment_generic", "QA1", null, redDa),
                    ("assignment_half_opt", "assignment_half_opt", "QA2", null, redDa),
                    ("assignment_exact", "assignment_exact", "QA3", null, redDa),
                    ("hubo_full", "hubo_full", "H", null, redDa),
                    ("hubo_sparsified", "hubo_sparsified", "H-R", null, redLp),
                    ("rosenberg_full", "rosenberg_full", "H-Q-Ros", null, redDa),
                    ("chain_full", "chain_full", "H-Q-Chain", null, redDa),
                    ("chain_sparsified_da", "chain_sparsified", "H-RQ-DA", null, redDa),
                    ("chain_sparsified_lp", "chain_sparsified", "H-RQ-LP", null, redLp),
                    ("assignment_exact_reduced", "assignment_exact_reduced", "QA3-R", null, redLp),
                };
                foreach (int k in ks.Where(k => k <= inst.M))
                {
                    if (k >= 3) plan.Add(($"lower_K{k}", $"lower_K{k}", "H-TQ-L", k, redDa));
                    if (k >= 2) plan.Add(($"upper_K{k}", $"upper_K{k}", "H-TQ-U", k, redDa));
                }

                foreach (var (file, code, paper, k, red) in plan)
                {
                    if (red == null) continue;
                    // the assignment QUBOs are too large beyond the tiny instances: test the count before building
                    if (code == "assignment_exact_reduced") { if (Qubo.AssignmentModel.Variables(red.Allowed) > maxQubits) continue; }
                    else if (code.StartsWith("assignment_") && (long)inst.N * inst.M + inst.M > maxQubits) continue;
                    var (s, _) = AnnealModels.Build(code, inst, dual, red, reference, maxVars: int.MaxValue, exclusion: false);
                    if (s == null) continue;
                    var (offset, terms, facVar, nVars) = paper == "H-R" ? Restrict(s, red) : (s.Problem.Offset, Terms(s.Problem), s.FacilityVar, s.Problem.NumVars);
                    if (nVars > maxQubits) continue;
                    int[][]? assign = null;
                    if (s.AssignVar != null)
                    {
                        assign = new int[inst.N][];
                        for (int i = 0; i < inst.N; i++) { assign[i] = new int[inst.M]; for (int j = 0; j < inst.M; j++) assign[i][j] = s.AssignVar[i, j]; }
                    }
                    bool reduced = code is "hubo_sparsified" or "chain_sparsified";
                    var doc = new
                    {
                        instance = inst.Name, model = file, paper, k, n = inst.N, m = inst.M,
                        f = inst.F, c = Enumerable.Range(0, inst.N).Select(i => Enumerable.Range(0, inst.M).Select(j => inst.C[i, j]).ToArray()).ToArray(),
                        reference, reference_kind = kind, num_vars = nVars, offset, terms, facility_var = facVar, assign_var = assign,
                        // inputs of the warm starts (quantum/qaoa_warm_sweep.py): the dual-guided y0, the bounds and lists of the
                        // model's own reduction, and the facility set of every auxiliary (an auxiliary is 1 iff all of them are closed)
                        y0 = dual.WarmStart, lb = reduced ? red.LowerBound : dual.LowerBound, ub = reduced ? red.UpperBound : dual.UpperBound,
                        allowed = reduced ? red.Allowed : null,
                        aux_sets = paper == "H-R" ? null : AuxSets(s, inst, file)
                    };
                    Directory.CreateDirectory(dir);
                    File.WriteAllText(Path.Combine(dir, file + ".json"), JsonSerializer.Serialize(doc));
                    written++;
                    Console.WriteLine($"[qaoa-export] {inst.Name} {file,-20} ({paper}): {nVars} qubits, {terms.Count} terms");
                }
            }
        }
        finally { Reduction.Mode = saved; }
        Console.WriteLine($"[qaoa-export] {written} models written to {outDir}");
    }

    /// <summary>Facility set S_v of every auxiliary v of a quadratized model: with Embed, v is 1 at the all-closed set and 0 with
    /// only facility j open exactly when j is in S_v. Checked on 64 random open sets that v equals "all of S_v closed"; null for
    /// models without auxiliaries or if the check fails (then the warm starts of the sweep skip the model).</summary>
    private static Dictionary<string, int[]>? AuxSets(AnnealModels.Sampled s, UflpInstance inst, string file)
    {
        if (s.Embed == null || s.AssignVar != null) return null;
        int m = inst.M, nv = s.Problem.NumVars;
        var isFac = new bool[nv];
        foreach (int v in s.FacilityVar) if (v >= 0) isFac[v] = true;
        var none = s.Embed(new bool[m]);
        var probes = Enumerable.Range(0, m).Select(j => { var o = new bool[m]; o[j] = true; return s.Embed(o); }).ToArray();
        var sets = new Dictionary<string, int[]>();
        for (int v = 0; v < nv; v++)
        {
            if (isFac[v]) continue;
            if (!none[v]) { Console.WriteLine($"[qaoa-export] {inst.Name} {file}: auxiliary {v} is 0 at the all-closed set"); return null; }
            sets[v.ToString(System.Globalization.CultureInfo.InvariantCulture)] = Enumerable.Range(0, m).Where(j => !probes[j][v]).ToArray();
        }
        var rng = new Random(1);
        for (int t = 0; t < 64; t++)
        {
            var open = Enumerable.Range(0, m).Select(_ => rng.NextDouble() < 0.4).ToArray();
            var e = s.Embed(open);
            foreach (var (key, set) in sets)
                if (e[int.Parse(key, System.Globalization.CultureInfo.InvariantCulture)] != set.All(j => !open[j]))
                { Console.WriteLine($"[qaoa-export] {inst.Name} {file}: auxiliary {key} is not a product of closed indicators"); return null; }
        }
        return sets;
    }

    private static List<object[]> Terms(PsaProblem p)
    {
        var list = new List<object[]>(p.NumTerms);
        for (int t = 0; t < p.NumTerms; t++)
            list.Add(new object[] { p.Coef[t], p.Lits[p.TermStart[t]..p.TermStart[t + 1]] });
        return list;
    }

    /// <summary>
    /// The HUBO on the facilities of the reduced lists only: a facility in no list is fixed closed (y_j = 0, z_j = 1), so a
    /// literal z_j becomes 1 (dropped) and a term with a literal y_j vanishes; the remaining facilities are renumbered.
    /// </summary>
    private static (double Offset, List<object[]> Terms, int[] FacilityVar, int NumVars) Restrict(AnnealModels.Sampled s, ReductionResult red)
    {
        var p = s.Problem;
        int m = s.FacilityVar.Length;
        var active = new bool[m];
        foreach (var l in red.Allowed) foreach (var j in l) active[j] = true;
        var newVar = new int[m];
        int nv = 0;
        for (int j = 0; j < m; j++) newVar[j] = active[j] ? nv++ : -1;
        double offset = p.Offset;
        var terms = new List<object[]>();
        for (int t = 0; t < p.NumTerms; t++)
        {
            var lits = new List<int>();
            bool zero = false;
            for (int q = p.TermStart[t]; q < p.TermStart[t + 1]; q++)
            {
                int v = p.Lits[q] >> 1; bool neg = (p.Lits[q] & 1) == 1;
                if (newVar[v] >= 0) lits.Add(2 * newVar[v] + (neg ? 1 : 0));
                else if (!neg) { zero = true; break; }     // y_j = 0 kills the term; z_j = 1 drops out
            }
            if (zero) continue;
            if (lits.Count == 0) offset += p.Coef[t]; else terms.Add(new object[] { p.Coef[t], lits.ToArray() });
        }
        return (offset, terms, newVar, nv);
    }
}
