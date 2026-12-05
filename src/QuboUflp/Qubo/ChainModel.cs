using QuboUflp.Model;

namespace QuboUflp.Qubo;

/// <summary>
/// Chain quadratization of the assignment-free model: facility variables y_j plus, per customer, auxiliaries
/// w_ik for ranks 2..k_max-1 that represent "the k nearest facilities of the list are all closed", enforced by
/// one-sided AND gadgets with the local penalty of the paper (P_i = sum of the chain coefficients from rank 2 on).
/// The highest monomial of a chain is written as the product of the last auxiliary and one z (reduced
/// construction), so a chain with k_max monomials needs k_max - 2 auxiliaries. Facilities that appear in no list
/// get no variable (they are fixed closed).
/// </summary>
public sealed class ChainModel
{
    public UflpInstance Instance { get; }
    public Bqm Bqm { get; }
    public int[] YVar { get; }
    /// <summary>WVar[i][k] is the auxiliary of customer i at rank k (0-based rank index k >= 1), or -1 if none.</summary>
    public int[][] WVar { get; }
    public int[][] Lists { get; }
    public bool Upper { get; }
    public double[] Penalty { get; }
    public int[] ZeroExclusionWVar { get; }
    public double ZeroExclusion { get; }

    private ChainModel(UflpInstance inst, Bqm bqm, int[] y, int[][] w, int[][] lists, bool upper, double[] pen, int[] zeroW, double zeroExclusion)
    {
        Instance = inst; Bqm = bqm; YVar = y; WVar = w; Lists = lists; Upper = upper; Penalty = pen;
        ZeroExclusionWVar = zeroW; ZeroExclusion = zeroExclusion;
    }

    public int AuxiliaryCount => WVar.Sum(w => w.Count(v => v >= 0)) + ZeroExclusionWVar.Count(v => v >= 0);

    /// <param name="lists">Per-customer sorted facility lists (full, truncated, or dual-sparsified).</param>
    /// <param name="upper">Upper-type coefficients (last term charges c_i^(m) - c_i^(L)); false for lower-type.</param>
    /// <param name="margin">Relative margin added to the exact penalty weights.</param>
    /// <param name="zeroExclusion">Weight Lambda on the all-closed monomial prod_j z_j; 0 to omit.</param>
    /// <param name="penaltyScale">Factor applied to the gadget penalties P_i (1 = Theorem 4.6; used by the lambda scan).</param>
    public static ChainModel Build(UflpInstance inst, int[][] lists, bool upper, double margin = 0, double zeroExclusion = 0, double penaltyScale = 1.0)
    {
        int n = inst.N, m = inst.M;
        var bqm = new Bqm();
        // Only facilities that appear in some customer's list get a variable. A facility in no list (e.g. fixed
        // closed by the dual test, or outside every truncated list) only adds its fixed cost f_j >= 0 when opened,
        // so closing it is optimal and the variable is removed; YVar[j] = -1 marks it as fixed closed.
        var active = new bool[m];
        foreach (var l in lists) foreach (var j in l) active[j] = true;
        var y = Enumerable.Repeat(-1, m).ToArray();
        for (int j = 0; j < m; j++)
            if (active[j]) { y[j] = bqm.AddVar($"y{j}"); bqm.AddLinear(y[j], inst.F[j]); }

        var wvar = new int[n][];
        var pen = new double[n];
        double scale = 0;
        for (int i = 0; i < n; i++) scale = Math.Max(scale, inst.FarthestCost(i));
        double eps = margin * (1 + scale);

        for (int i = 0; i < n; i++)
        {
            var list = lists[i];
            var coefs = TrimTrailingZeros(PolynomialModel.ChainCoefficients(inst, i, list, upper));
            bqm.Offset += inst.C[i, list[0]];
            double p = 0;
            for (int k = 1; k < coefs.Length; k++) p += coefs[k];
            pen[i] = coefs.Length >= 3 ? penaltyScale * (p + eps) : 0;
            wvar[i] = AddPrefixChain(bqm, y, list, coefs, pen[i], $"w{i}_");
        }

        var zeroW = Array.Empty<int>();
        if (zeroExclusion > 0)
        {
            var all = Enumerable.Range(0, m).Where(j => active[j]).ToArray();
            var coefs = new double[all.Length];
            coefs[all.Length - 1] = zeroExclusion;
            zeroW = AddPrefixChain(bqm, y, all, coefs, zeroExclusion + eps, "wZ_");
        }
        return new ChainModel(inst, bqm, y, wvar, lists, upper, pen, zeroW, zeroExclusion);
    }

    /// <summary>
    /// Ties at the tail of a sorted list give zero increments; the corresponding monomials vanish and
    /// their auxiliaries are not needed. Dropping them is exact and shortens the chain to the last rank
    /// with a nonzero coefficient (e.g. the Kochetov--Ivanenko instances: ten cheap facilities, then
    /// ninety identical "infinite" costs, so the chain stops at rank 11 instead of 100).
    /// </summary>
    private static double[] TrimTrailingZeros(double[] coefs)
    {
        int last = coefs.Length - 1;
        while (last >= 0 && coefs[last] == 0) last--;
        return last + 1 == coefs.Length ? coefs : coefs.Take(last + 1).ToArray();
    }

    /// <summary>
    /// Adds sum_k coefs[k] * prod_{l<=k} z_{list[l]} (0-based k) to the model. Ranks 0 and 1 are
    /// written directly (linear and quadratic in the z literals); ranks 2..k_max-2 (0-based) get an auxiliary and
    /// a gadget of weight <paramref name="penalty"/>; the last rank is a quadratic term on the last auxiliary.
    /// Returns the auxiliary indices (-1 where none).
    /// </summary>
    private static int[] AddPrefixChain(Bqm bqm, int[] y, int[] list, double[] coefs, double penalty, string tag)
    {
        int kmax = coefs.Length; // number of monomials, ranks 1..kmax in paper notation
        var aux = Enumerable.Repeat(-1, Math.Max(kmax, 1)).ToArray();
        if (kmax >= 1) bqm.AddTerm(Literal.Not(y[list[0]]), coefs[0]);
        if (kmax == 2)
        {
            bqm.AddTerm(Literal.Not(y[list[0]]), Literal.Not(y[list[1]]), coefs[1]);
            return aux;
        }
        if (kmax < 3) return aux;
        // rank 2 auxiliary: w2 >= z1 z2
        int w2 = bqm.AddVar($"{tag}2");
        aux[1] = w2;
        bqm.AddAndGadget(Literal.Not(y[list[0]]), Literal.Not(y[list[1]]), Literal.Of(w2), penalty);
        bqm.AddTerm(Literal.Of(w2), coefs[1]);
        int prev = w2;
        for (int k = 2; k < kmax - 1; k++) // rank k+1 in paper notation, all but the last
        {
            int wk = bqm.AddVar($"{tag}{k + 1}");
            aux[k] = wk;
            bqm.AddAndGadget(Literal.Of(prev), Literal.Not(y[list[k]]), Literal.Of(wk), penalty);
            bqm.AddTerm(Literal.Of(wk), coefs[k]);
            prev = wk;
        }
        // The highest monomial needs no auxiliary of its own: it is the product of the last auxiliary and one z,
        // a quadratic term with a nonnegative coefficient (reduced construction: kmax - 2 auxiliaries per chain).
        bqm.AddTerm(Literal.Of(prev), Literal.Not(y[list[kmax - 1]]), coefs[kmax - 1]);
        return aux;
    }

    /// <summary>Open set from a sample (facility bits only). Null if all facilities are closed.</summary>
    public bool[]? Decode(bool[] sample)
    {
        var open = new bool[Instance.M];
        bool any = false;
        for (int j = 0; j < Instance.M; j++) { open[j] = YVar[j] >= 0 && sample[YVar[j]]; any |= open[j]; }
        return any ? open : null;
    }

    /// <summary>Number of facility variables actually in the model (facilities in no list are fixed closed).</summary>
    public int ActiveFacilityCount => YVar.Count(v => v >= 0);

    /// <summary>The point (y, w*(y)) with the true prefix indicators, e.g. to seed reverse annealing or to verify exactness.</summary>
    public bool[] Embed(bool[] open)
    {
        var s = new bool[Bqm.NumVars];
        for (int j = 0; j < Instance.M; j++) if (YVar[j] >= 0) s[YVar[j]] = open[j];
        for (int i = 0; i < Instance.N; i++)
            FillChain(s, open, Lists[i], WVar[i]);
        if (ZeroExclusionWVar.Length > 0)
            FillChain(s, open, Enumerable.Range(0, Instance.M).Where(j => YVar[j] >= 0).ToArray(), ZeroExclusionWVar);
        return s;
    }

    private static void FillChain(bool[] s, bool[] open, int[] list, int[] aux)
    {
        bool allClosed = true;
        for (int k = 0; k < aux.Length; k++)
        {
            allClosed &= !open[list[k]];
            if (aux[k] >= 0) s[aux[k]] = allClosed;
        }
    }

    /// <summary>Value of the underlying polynomial at y: the chain model energy at (y, w*(y)).</summary>
    /// <remarks>
    /// Facilities without a variable are fixed closed in the model; if <paramref name="open"/> opens one anyway, its
    /// fixed cost is added, so that ValueAt extends the polynomial to every open set (used by the identity checks).
    /// </remarks>
    public double ValueAt(bool[] open)
    {
        double extra = 0;
        for (int j = 0; j < Instance.M; j++) if (YVar[j] < 0 && open[j]) extra += Instance.F[j];
        return Bqm.Energy(Embed(open)) + extra;
    }
}
