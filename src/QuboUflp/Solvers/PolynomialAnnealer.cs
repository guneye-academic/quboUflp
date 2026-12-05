using QuboUflp.Qubo;

namespace QuboUflp.Solvers;

/// <summary>
/// A pseudo-Boolean polynomial offset + sum_t c_t prod_{l in t} lit_l over binary variables, where a literal is a
/// variable or its complement. QUBOs are the special case of degree at most two; the assignment-free HUBOs keep their
/// products of complemented facility variables. Stored in compressed form for <see cref="PolynomialAnnealer"/>.
/// </summary>
public sealed class PsaProblem
{
    public int NumVars { get; }
    public double Offset { get; }
    internal readonly int[] TermStart;    // literals of term t: Lits[TermStart[t] .. TermStart[t+1])
    internal readonly int[] Lits;         // literal = 2 * var + (negated ? 1 : 0)
    internal readonly double[] Coef;
    internal readonly int[] OccStart;     // occurrences of variable v: OccTerm/OccNeg[OccStart[v] .. OccStart[v+1])
    internal readonly int[] OccTerm;
    internal readonly bool[] OccNeg;

    public int NumTerms => Coef.Length;
    /// <summary>True for a QUBO (every term of degree at most two, positive literals), built by <see cref="FromBqm"/>.</summary>
    public bool IsQuadratic { get; private init; }
    /// <summary>Number of terms of degree at least two (the couplings of a QUBO).</summary>
    public int NumInteractions { get; }

    private PsaProblem(int numVars, double offset, List<(double Coef, int[] Lits)> terms)
    {
        NumVars = numVars; Offset = offset;
        Coef = terms.Select(t => t.Coef).ToArray();
        TermStart = new int[terms.Count + 1];
        for (int t = 0; t < terms.Count; t++) TermStart[t + 1] = TermStart[t] + terms[t].Lits.Length;
        Lits = new int[TermStart[^1]];
        for (int t = 0; t < terms.Count; t++) Array.Copy(terms[t].Lits, 0, Lits, TermStart[t], terms[t].Lits.Length);
        NumInteractions = terms.Count(t => t.Lits.Length >= 2);
        var count = new int[numVars];
        foreach (var l in Lits) count[l >> 1]++;
        OccStart = new int[numVars + 1];
        for (int v = 0; v < numVars; v++) OccStart[v + 1] = OccStart[v] + count[v];
        OccTerm = new int[Lits.Length]; OccNeg = new bool[Lits.Length];
        var fill = (int[])OccStart.Clone();
        for (int t = 0; t < terms.Count; t++)
            for (int k = TermStart[t]; k < TermStart[t + 1]; k++)
            {
                int v = Lits[k] >> 1, at = fill[v]++;
                OccTerm[at] = t; OccNeg[at] = (Lits[k] & 1) == 1;
            }
    }

    /// <summary>A QUBO as a polynomial of degree at most two (positive literals).</summary>
    public static PsaProblem FromBqm(Bqm bqm)
    {
        var terms = new List<(double, int[])>();
        foreach (var (i, a) in bqm.Linear) if (a != 0) terms.Add((a, new[] { 2 * i }));
        foreach (var ((i, j), b) in bqm.Quadratic) if (b != 0) terms.Add((b, new[] { 2 * i, 2 * j }));
        return new PsaProblem(bqm.NumVars, bqm.Offset, terms) { IsQuadratic = true };
    }

    /// <summary>
    /// The assignment-free HUBO in the complemented facility variables: variable j is y_j, and every monomial is a
    /// product of complements z_j = 1 - y_j (the linear part -f_j z_j included).
    /// </summary>
    public static PsaProblem FromPolynomial(PolynomialModel poly)
    {
        int m = poly.Instance.M;
        var terms = new List<(double, int[])>();
        for (int j = 0; j < m; j++) if (poly.LinearZ[j] != 0) terms.Add((poly.LinearZ[j], new[] { 2 * j + 1 }));
        foreach (var (c, facs) in poly.Monomials) if (c != 0) terms.Add((c, facs.Select(j => 2 * j + 1).ToArray()));
        return new PsaProblem(m, poly.Offset, terms);
    }

    public double Energy(bool[] x)
    {
        double e = Offset;
        for (int t = 0; t < Coef.Length; t++)
        {
            bool on = true;
            for (int k = TermStart[t]; k < TermStart[t + 1] && on; k++) on = x[Lits[k] >> 1] ^ ((Lits[k] & 1) == 1);
            if (on) e += Coef[t];
        }
        return e;
    }
}

/// <summary>
/// Polynomial simulated annealing (PSA): single-variable Metropolis updates on any pseudo-Boolean polynomial, the one
/// annealer of the study that runs on every model, quadratic or not, with one schedule and one budget.
///
/// Each term keeps the number of its literals that are currently 0; flipping a variable changes that number by one in
/// the terms that contain it, and the energy changes only where it crosses zero, so an update costs as many operations
/// as the variable has occurrences, whatever the degree. The settings follow dwave-samplers' SimulatedAnnealingSampler
/// as run by quantum/anneal_qubo.py (randomize_order=True): every read starts from a uniformly random state, a sweep is
/// NumVars updates of uniformly random variables, and the inverse temperature runs geometrically over the range of
/// <see cref="BetaRange"/> (D-Wave's default rule for QUBOs, its binary-coefficient form for the HUBOs). Every read
/// is seeded (seed, read index), so results are reproducible. Like D-Wave's sampler, PSA reports the final state of each
/// read, not the best state visited.
/// </summary>
public static class PolynomialAnnealer
{
    /// <summary>
    /// Inverse-temperature range. For a QUBO this is dwave-samplers' default rule (_default_ising_beta_range), applied to
    /// the Ising form h_i = a_i/2 + sum_j b_ij/4, J_ij = b_ij/4 exactly as D-Wave's sampler applies it: with
    /// S_i = |h_i| + sum_j |J_ij| and m_i the smallest nonzero |h_i| or |J_ij|, beta_hot = ln 2 / (2 max_i S_i) and
    /// beta_cold = ln(N_min / 0.01) / (2 min_i m_i), N_min the number of spins attaining the minimum. A HUBO's Ising form has
    /// exponentially many terms, so for the HUBOs the same rule is applied to the binary coefficients: beta_hot =
    /// ln 2 / (largest bound sum_t |c_t| on a single-flip change), beta_cold = ln 100 / (smallest nonzero |c_t|).
    /// </summary>
    public static (double BetaHot, double BetaCold) BetaRange(PsaProblem p)
    {
        if (p.IsQuadratic) return IsingBetaRange(p);
        double maxField = 0, maxAbs = 0;
        for (int v = 0; v < p.NumVars; v++)
        {
            double s = 0;
            for (int k = p.OccStart[v]; k < p.OccStart[v + 1]; k++) s += Math.Abs(p.Coef[p.OccTerm[k]]);
            maxField = Math.Max(maxField, s);
        }
        foreach (var c in p.Coef) maxAbs = Math.Max(maxAbs, Math.Abs(c));
        double minAbs = double.PositiveInfinity, tiny = 1e-9 * maxAbs;
        foreach (var c in p.Coef) if (Math.Abs(c) > tiny) minAbs = Math.Min(minAbs, Math.Abs(c));
        if (maxField <= 0 || double.IsPositiveInfinity(minAbs)) return (1, 1);
        return (Math.Log(2) / maxField, Math.Log(100) / minAbs);
    }

    private static (double, double) IsingBetaRange(PsaProblem p)
    {
        int n = p.NumVars;
        var h = new double[n];
        var sumAbs = new double[n];
        var minAbs = Enumerable.Repeat(double.PositiveInfinity, n).ToArray();
        var couplings = new List<(int, int, double)>();
        for (int t = 0; t < p.NumTerms; t++)
        {
            int a = p.TermStart[t], len = p.TermStart[t + 1] - a;
            if (len == 1) h[p.Lits[a] >> 1] += p.Coef[t] / 2;
            else
            {
                int i = p.Lits[a] >> 1, j = p.Lits[a + 1] >> 1;
                h[i] += p.Coef[t] / 4; h[j] += p.Coef[t] / 4;
                couplings.Add((i, j, p.Coef[t] / 4));
            }
        }
        for (int i = 0; i < n; i++) { sumAbs[i] = Math.Abs(h[i]); if (h[i] != 0) minAbs[i] = Math.Abs(h[i]); }
        foreach (var (i, j, J) in couplings)
        {
            if (J == 0) continue;
            double a = Math.Abs(J);
            sumAbs[i] += a; sumAbs[j] += a;
            minAbs[i] = Math.Min(minAbs[i], a); minAbs[j] = Math.Min(minAbs[j], a);
        }
        double maxField = sumAbs.DefaultIfEmpty(0).Max();
        var finite = minAbs.Where(v => !double.IsPositiveInfinity(v)).ToArray();
        if (finite.Length == 0) return (0.1, 1.0);
        double hot = maxField == 0 ? 1 : Math.Log(2) / (2 * maxField);
        double minField = finite.Min();
        int nMin = finite.Count(v => v == minField);
        double cold = Math.Log(nMin / 0.01) / (2 * minField);
        return (hot, cold);
    }

    /// <summary>Final states of <paramref name="reads"/> independent annealing runs.</summary>
    public static List<bool[]> Sample(PsaProblem p, int reads, int sweeps, int seed)
    {
        var (bHot, bCold) = BetaRange(p);
        if (Environment.GetEnvironmentVariable("QUBOUFLP_PSA_DEBUG") == "1")
            Console.WriteLine($"[psa] {p.NumVars} vars, {(p.IsQuadratic ? "QUBO, Ising rule" : "HUBO, binary rule")}: beta range [{bHot:G6}, {bCold:G6}]");
        var betas = new double[Math.Max(sweeps, 1)];
        for (int s = 0; s < betas.Length; s++)
            betas[s] = betas.Length == 1 ? bCold : bHot * Math.Pow(bCold / bHot, (double)s / (betas.Length - 1));
        int n = p.NumVars;
        var result = new List<bool[]>(reads);
        var falseCount = new int[p.NumTerms];
        for (int r = 0; r < reads; r++)
        {
            var rng = new XorShift((ulong)(uint)seed * 0x9E3779B97F4A7C15UL ^ (ulong)(r + 1) * 0xD1B54A32D192ED03UL);
            var x = new bool[n];
            for (int v = 0; v < n; v++) x[v] = rng.NextBit();
            for (int t = 0; t < p.NumTerms; t++)
            {
                int f = 0;
                for (int k = p.TermStart[t]; k < p.TermStart[t + 1]; k++) if (!(x[p.Lits[k] >> 1] ^ ((p.Lits[k] & 1) == 1))) f++;
                falseCount[t] = f;
            }
            if (n == 0) { result.Add(x); continue; }
            foreach (double beta in betas)
            {
                for (int u = 0; u < n; u++)
                {
                    int v = rng.NextInt(n);
                    double delta = 0;
                    bool xv = x[v];
                    for (int k = p.OccStart[v]; k < p.OccStart[v + 1]; k++)
                    {
                        int t = p.OccTerm[k];
                        if (xv ^ p.OccNeg[k]) { if (falseCount[t] == 0) delta -= p.Coef[t]; }   // literal 1 -> 0
                        else if (falseCount[t] == 1) delta += p.Coef[t];                       // literal 0 -> 1
                    }
                    if (delta > 0 && rng.NextDouble() >= Math.Exp(-beta * delta)) continue;
                    for (int k = p.OccStart[v]; k < p.OccStart[v + 1]; k++)
                    {
                        int t = p.OccTerm[k];
                        if (xv ^ p.OccNeg[k]) falseCount[t]++; else falseCount[t]--;
                    }
                    x[v] = !xv;
                }
            }
            result.Add(x);
        }
        return result;
    }

    /// <summary>
    /// Self-test on random small instances: (1) the HUBO's energy equals F(y) on every nonempty open set, and the
    /// chain QUBO's energy as a PsaProblem equals its Bqm energy; (2) PSA with 50 reads of 200 sweeps reaches the
    /// brute-force optimum on the HUBO and on the chain QUBO. Returns the number of failures of (1); prints (2).
    /// </summary>
    public static int SelfTest(int instances = 100, int seed = 1)
    {
        var rng = new Random(seed);
        int energyFail = 0, hubOk = 0, chainOk = 0, tried = 0;
        for (int r = 0; r < instances; r++)
        {
            int n = rng.Next(2, 9), m = rng.Next(3, 9);
            var f = new double[m]; var c = new double[n, m];
            for (int j = 0; j < m; j++) f[j] = rng.Next(1, 40);
            for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) c[i, j] = rng.Next(0, 60);
            var inst = new Model.UflpInstance($"psa{r}", f, c);
            var full = Lists.Full(inst);
            var hubo = PsaProblem.FromPolynomial(PolynomialModel.Build(inst, full, upper: false));
            var chain = ChainModel.Build(inst, full, upper: false);
            var chainP = PsaProblem.FromBqm(chain.Bqm);
            double opt = double.PositiveInfinity;
            for (int mask = 1; mask < 1 << m; mask++)
            {
                var open = new bool[m];
                for (int j = 0; j < m; j++) open[j] = (mask >> j & 1) == 1;
                double fy = inst.Evaluate(open);
                opt = Math.Min(opt, fy);
                if (Math.Abs(hubo.Energy(open) - fy) > 1e-9) energyFail++;
                var s = chain.Embed(open);
                if (Math.Abs(chainP.Energy(s) - chain.Bqm.Energy(s)) > 1e-9) energyFail++;
            }
            tried++;
            double Best(PsaProblem pr, Func<bool[], bool[]?> decode) =>
                Sample(pr, 50, 200, seed + r).Select(decode).Where(o => o != null).Select(o => inst.Evaluate(o!)).DefaultIfEmpty(double.PositiveInfinity).Min();
            if (Math.Abs(Best(hubo, x => x.Any(b => b) ? x : null) - opt) <= 1e-9) hubOk++;
            if (Math.Abs(Best(chainP, chain.Decode) - opt) <= 1e-9) chainOk++;
        }
        Console.WriteLine($"[psa-check] energy mismatches: {energyFail}; optimum reached on {hubOk}/{tried} (HUBO) and {chainOk}/{tried} (chain QUBO) random instances");
        return energyFail;
    }

    /// <summary>xorshift64*: fast, seedable, good enough for Metropolis acceptance.</summary>
    private struct XorShift
    {
        private ulong _s;
        public XorShift(ulong seed) { _s = seed == 0 ? 0x2545F4914F6CDD1DUL : seed; for (int i = 0; i < 4; i++) Next(); }
        private ulong Next() { _s ^= _s >> 12; _s ^= _s << 25; _s ^= _s >> 27; return _s * 0x2545F4914F6CDD1DUL; }
        public bool NextBit() => (Next() >> 63) == 1;
        public int NextInt(int n) => (int)((Next() >> 33) % (ulong)n);
        public double NextDouble() => (Next() >> 11) * (1.0 / (1UL << 53));
    }
}
