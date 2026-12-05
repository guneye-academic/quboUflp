using System.Globalization;
using System.Text;
using QuboUflp.Model;

namespace QuboUflp.Qubo;

/// <summary>
/// The assignment-free higher-order model in the closed-facility variables z = 1 - y:
/// offset + sum_j (-f_j) z_j + sum over monomials coef * prod_{j in S} z_j, with all monomial
/// coefficients nonnegative. This is what a gate-based phase separator implements directly.
/// </summary>
public sealed class PolynomialModel
{
    public UflpInstance Instance { get; }
    public double Offset { get; private set; }
    /// <summary>Linear coefficients on z_j (negative fixed costs).</summary>
    public double[] LinearZ { get; }
    /// <summary>Monomials (coefficient, facilities whose z appear). Sorted prefix chains per customer.</summary>
    public List<(double Coef, int[] Facilities)> Monomials { get; } = new();

    public int Degree => Monomials.Count == 0 ? 1 : Monomials.Max(t => t.Facilities.Length);
    public int MonomialCount => Monomials.Count;

    private PolynomialModel(UflpInstance inst)
    {
        Instance = inst;
        LinearZ = new double[inst.M];
    }

    /// <summary>
    /// Build the model from per-customer sorted lists (full, truncated or dual-sparsified) and the
    /// coefficient rule: lower-type (increments only) or upper-type (last term charges c_i^{(m)} - c_i^{(L)}).
    /// With full lists both types coincide with the exact Hammer--Beresnev function.
    /// </summary>
    public static PolynomialModel Build(UflpInstance inst, int[][] lists, bool upper, double zeroExclusion = 0)
    {
        var p = new PolynomialModel(inst);
        for (int j = 0; j < inst.M; j++)
        {
            p.Offset += inst.F[j];
            p.LinearZ[j] -= inst.F[j];
        }
        for (int i = 0; i < inst.N; i++)
        {
            var coefs = ChainCoefficients(inst, i, lists[i], upper);
            p.Offset += inst.C[i, lists[i][0]];
            for (int k = 0; k < coefs.Length; k++)
            {
                if (coefs[k] == 0) continue;
                p.Monomials.Add((coefs[k], lists[i].Take(k + 1).ToArray()));
            }
        }
        if (zeroExclusion > 0)
            p.Monomials.Add((zeroExclusion, Enumerable.Range(0, inst.M).ToArray()));
        return p;
    }

    /// <summary>
    /// Coefficients coef[k] (k = 0-based rank index) of the prefix monomials of customer i on the
    /// given sorted list: coef[k] = c(list[k+1]) - c(list[k]) for k &lt; L-1, and for the upper type
    /// additionally coef[L-1] = c_i^{(m)} - c(list[L-1]).
    /// </summary>
    public static double[] ChainCoefficients(UflpInstance inst, int i, int[] list, bool upper)
    {
        int len = list.Length;
        var coefs = new double[upper ? len : len - 1];
        for (int k = 0; k + 1 < len; k++)
            coefs[k] = inst.C[i, list[k + 1]] - inst.C[i, list[k]];
        if (upper) coefs[len - 1] = inst.FarthestCost(i) - inst.C[i, list[len - 1]];
        return coefs;
    }

    public double Evaluate(bool[] open)
    {
        double e = Offset;
        for (int j = 0; j < Instance.M; j++) if (!open[j]) e += LinearZ[j];
        foreach (var (coef, facs) in Monomials)
        {
            bool allClosed = true;
            foreach (var j in facs) if (open[j]) { allClosed = false; break; }
            if (allClosed) e += coef;
        }
        return e;
    }

    /// <summary>Export as JSON-like text for gate-based tooling (one monomial per line).</summary>
    public void Write(string path)
    {
        var ci = CultureInfo.InvariantCulture;
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.WriteLine("{");
        w.WriteLine($"  \"instance\": \"{Instance.Name}\", \"m\": {Instance.M}, \"n\": {Instance.N},");
        w.WriteLine($"  \"offset\": {Offset.ToString("R", ci)},");
        w.WriteLine("  \"linear_z\": [" + string.Join(", ", LinearZ.Select(v => v.ToString("R", ci))) + "],");
        w.WriteLine("  \"monomials_z\": [");
        for (int t = 0; t < Monomials.Count; t++)
        {
            var (coef, facs) = Monomials[t];
            w.Write($"    {{\"coef\": {coef.ToString("R", ci)}, \"z\": [{string.Join(",", facs)}]}}");
            w.WriteLine(t + 1 < Monomials.Count ? "," : "");
        }
        w.WriteLine("  ]");
        w.WriteLine("}");
    }
}
