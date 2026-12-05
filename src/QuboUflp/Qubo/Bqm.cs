using System.Globalization;
using System.Text;

namespace QuboUflp.Qubo;

/// <summary>A literal is a variable or its complement: value = negated ? 1 - x : x.</summary>
public readonly record struct Literal(int Var, bool Negated)
{
    public static Literal Of(int var) => new(var, false);
    public static Literal Not(int var) => new(var, true);
}

/// <summary>
/// Binary quadratic model: offset + sum_i a_i x_i + sum_{i&lt;j} b_ij x_i x_j over x in {0,1}^N.
/// Products of literals are expanded on the fly, so models can be written in the complemented
/// variables z = 1 - y without ever expanding products of complements symbolically.
/// </summary>
public sealed class Bqm
{
    private readonly List<string> _names = new();
    private readonly Dictionary<int, double> _linear = new();
    private readonly Dictionary<(int, int), double> _quadratic = new();

    public double Offset { get; set; }
    public int NumVars => _names.Count;
    public IReadOnlyList<string> Names => _names;
    public IReadOnlyDictionary<int, double> Linear => _linear;
    public IReadOnlyDictionary<(int, int), double> Quadratic => _quadratic;
    /// <summary>Coefficients below this fraction of the largest one are floating-point residue (e.g. c_ij - c_i^(1) for the nearest facility) and are ignored in counts and ranges.</summary>
    private const double RelativeZero = 1e-9;

    private double Threshold() => RelativeZero * MaxAbsCoefficient();

    public int NumCouplings
    {
        get { double t = Threshold(); return _quadratic.Count(kv => Math.Abs(kv.Value) > t); }
    }

    public int AddVar(string name)
    {
        _names.Add(name);
        return _names.Count - 1;
    }

    public void AddLinear(int var, double coef)
    {
        if (coef == 0) return;
        _linear[var] = _linear.GetValueOrDefault(var) + coef;
    }

    public void AddQuadratic(int a, int b, double coef)
    {
        if (coef == 0) return;
        if (a == b) { AddLinear(a, coef); return; } // x^2 = x
        var key = a < b ? (a, b) : (b, a);
        _quadratic[key] = _quadratic.GetValueOrDefault(key) + coef;
    }

    /// <summary>Add coef * literal.</summary>
    public void AddTerm(Literal l, double coef)
    {
        if (l.Negated) { Offset += coef; AddLinear(l.Var, -coef); }
        else AddLinear(l.Var, coef);
    }

    /// <summary>Add coef * l1 * l2, expanding complements: (1-x)(1-y) = 1 - x - y + xy etc.</summary>
    public void AddTerm(Literal l1, Literal l2, double coef)
    {
        if (coef == 0) return;
        switch (l1.Negated, l2.Negated)
        {
            case (false, false):
                AddQuadratic(l1.Var, l2.Var, coef);
                break;
            case (true, false):
                AddLinear(l2.Var, coef);
                AddQuadratic(l1.Var, l2.Var, -coef);
                break;
            case (false, true):
                AddLinear(l1.Var, coef);
                AddQuadratic(l1.Var, l2.Var, -coef);
                break;
            case (true, true):
                Offset += coef;
                AddLinear(l1.Var, -coef);
                AddLinear(l2.Var, -coef);
                AddQuadratic(l1.Var, l2.Var, coef);
                break;
        }
    }

    /// <summary>
    /// The one-sided AND gadget E(u,v,w) = uv - uw - vw + w, which is nonnegative and vanishes
    /// unless (u,v,w) is (1,1,0) or (0,0,1). Adds weight * E(u,v,w).
    /// </summary>
    public void AddAndGadget(Literal u, Literal v, Literal w, double weight)
    {
        AddTerm(u, v, weight);
        AddTerm(u, w, -weight);
        AddTerm(v, w, -weight);
        AddTerm(w, weight);
    }

    public double Energy(bool[] x)
    {
        double e = Offset;
        foreach (var (i, a) in _linear) if (x[i]) e += a;
        foreach (var ((i, j), b) in _quadratic) if (x[i] && x[j]) e += b;
        return e;
    }

    /// <summary>Energy change when flipping variable i from its value in x.</summary>
    public double FlipDelta(bool[] x, int i, List<(int Other, double Coef)>[] adjacency)
    {
        double contribution = _linear.GetValueOrDefault(i);
        foreach (var (other, coef) in adjacency[i]) if (x[other]) contribution += coef;
        return x[i] ? -contribution : contribution;
    }

    public List<(int Other, double Coef)>[] BuildAdjacency()
    {
        var adj = new List<(int, double)>[NumVars];
        for (int i = 0; i < NumVars; i++) adj[i] = new List<(int, double)>();
        foreach (var ((i, j), b) in _quadratic)
        {
            if (b == 0) continue;
            adj[i].Add((j, b));
            adj[j].Add((i, b));
        }
        return adj;
    }

    public double MaxAbsCoefficient()
    {
        double mx = 0;
        foreach (var a in _linear.Values) mx = Math.Max(mx, Math.Abs(a));
        foreach (var b in _quadratic.Values) mx = Math.Max(mx, Math.Abs(b));
        return mx;
    }

    public double MinAbsNonzeroCoefficient()
    {
        double t = Threshold();
        double mn = double.PositiveInfinity;
        foreach (var a in _linear.Values) if (Math.Abs(a) > t) mn = Math.Min(mn, Math.Abs(a));
        foreach (var b in _quadratic.Values) if (Math.Abs(b) > t) mn = Math.Min(mn, Math.Abs(b));
        return double.IsPositiveInfinity(mn) ? 0 : mn;
    }

    /// <summary>Dynamic range max|coef| / min nonzero |coef|; this is what limits analog hardware.</summary>
    public double DynamicRange()
    {
        double mn = MinAbsNonzeroCoefficient();
        return mn > 0 ? MaxAbsCoefficient() / mn : double.PositiveInfinity;
    }

    /// <summary>
    /// Coefficients of the equivalent Ising model under x = (1 + s)/2: J_ij = b_ij / 4 and h_i = a_i / 2 + sum_j b_ij / 4.
    /// Returns (max |h|, max |J|, min nonzero |h| or |J|, range = max / min nonzero). This is what an annealer is programmed with.
    /// </summary>
    public (double MaxH, double MaxJ, double MinNonzero, double Range) IsingStats()
    {
        var h = new double[NumVars];
        foreach (var (i, a) in _linear) h[i] += a / 2;
        double maxJ = 0, mn = double.PositiveInfinity;
        foreach (var ((i, j), b) in _quadratic)
        {
            h[i] += b / 4; h[j] += b / 4;
            double J = Math.Abs(b / 4);
            if (J > 0) { maxJ = Math.Max(maxJ, J); mn = Math.Min(mn, J); }
        }
        double maxH = 0;
        foreach (var v in h) { double a = Math.Abs(v); maxH = Math.Max(maxH, a); }
        double t = RelativeZero * Math.Max(maxH, maxJ);
        foreach (var v in h) { double a = Math.Abs(v); if (a > t) mn = Math.Min(mn, a); }
        if (mn < t) mn = double.PositiveInfinity;
        double mx = Math.Max(maxH, maxJ);
        return (maxH, maxJ, double.IsPositiveInfinity(mn) ? 0 : mn, double.IsPositiveInfinity(mn) ? double.PositiveInfinity : mx / mn);
    }

    /// <summary>Export in the simple "QUBO file" text format: header, then "i j coef" lines (i==j for linear).</summary>
    public void WriteQuboFile(string path)
    {
        var ci = CultureInfo.InvariantCulture;
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.WriteLine($"# QuboUflp binary quadratic model: {NumVars} variables, {NumCouplings} couplings, offset {Offset.ToString("R", ci)}");
        for (int i = 0; i < NumVars; i++) w.WriteLine($"# var {i} {_names[i]}");
        foreach (var (i, a) in _linear.OrderBy(kv => kv.Key)) if (a != 0) w.WriteLine($"{i} {i} {a.ToString("R", ci)}");
        foreach (var ((i, j), b) in _quadratic.OrderBy(kv => kv.Key)) if (b != 0) w.WriteLine($"{i} {j} {b.ToString("R", ci)}");
    }
}
