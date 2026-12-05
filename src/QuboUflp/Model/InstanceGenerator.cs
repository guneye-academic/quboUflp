namespace QuboUflp.Model;

/// <summary>Seeded random instance families used for demos and controlled experiments.</summary>
public static class InstanceGenerator
{
    /// <summary>
    /// Euclidean instance: customers and facilities uniform in the unit square, service cost
    /// = demand * distance * costScale, fixed costs uniform in [fixedMin, fixedMax].
    /// </summary>
    public static UflpInstance Euclidean(int n, int m, int seed, double fixedMin = 2.0, double fixedMax = 4.0, double costScale = 10.0)
    {
        var rng = new Random(seed);
        var cx = new double[n]; var cy = new double[n];
        var fx = new double[m]; var fy = new double[m];
        for (int i = 0; i < n; i++) { cx[i] = rng.NextDouble(); cy[i] = rng.NextDouble(); }
        for (int j = 0; j < m; j++) { fx[j] = rng.NextDouble(); fy[j] = rng.NextDouble(); }
        var f = new double[m];
        for (int j = 0; j < m; j++) f[j] = Math.Round(fixedMin + (fixedMax - fixedMin) * rng.NextDouble(), 3);
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
        {
            double demand = 1 + rng.Next(0, 3); // 1..3
            for (int j = 0; j < m; j++)
            {
                double d = Math.Sqrt((cx[i] - fx[j]) * (cx[i] - fx[j]) + (cy[i] - fy[j]) * (cy[i] - fy[j]));
                c[i, j] = Math.Round(demand * d * costScale, 3);
            }
        }
        return new UflpInstance($"euclid_n{n}_m{m}_s{seed}", f, c);
    }

    /// <summary>
    /// Small-scale analogue of the Kochetov--Ivanenko gap classes (UflLib CLSA/CLSB/CLSC), for instances that a
    /// statevector simulator can hold (m up to about 20). Every customer has a few "cheap" facilities with cost
    /// 0..4 and all others cost <paramref name="big"/>; all fixed costs equal <paramref name="fixedCost"/>.
    /// Class A: each customer gets exactly k cheap facilities. Class B: each facility is cheap for exactly k
    /// customers (every customer keeps at least one). Class C: both, as a union of k disjoint permutation matchings
    /// (requires n == m). These are the structures that make the strong LP relaxation weak.
    /// </summary>
    public static UflpInstance GapClass(int n, int m, int k, char cls, int seed, double fixedCost = 3000, double big = 30000)
    {
        var rng = new Random(seed);
        var cheap = new bool[n, m];
        switch (char.ToUpperInvariant(cls))
        {
            case 'A':
                for (int i = 0; i < n; i++)
                    foreach (var j in Enumerable.Range(0, m).OrderBy(_ => rng.Next()).Take(k)) cheap[i, j] = true;
                break;
            case 'B':
                for (int j = 0; j < m; j++)
                    foreach (var i in Enumerable.Range(0, n).OrderBy(_ => rng.Next()).Take(k)) cheap[i, j] = true;
                for (int i = 0; i < n; i++)
                {
                    bool any = false;
                    for (int j = 0; j < m; j++) any |= cheap[i, j];
                    if (!any) cheap[i, rng.Next(m)] = true;
                }
                break;
            case 'C':
                if (n != m) throw new ArgumentException("class C needs n == m");
                for (int attempt = 0; ; attempt++)
                {
                    Array.Clear(cheap);
                    bool ok = true;
                    for (int r = 0; r < k && ok; r++)
                    {
                        var perm = Enumerable.Range(0, m).OrderBy(_ => rng.Next()).ToArray();
                        for (int i = 0; i < n; i++)
                        {
                            if (cheap[i, perm[i]]) { ok = false; break; }
                            cheap[i, perm[i]] = true;
                        }
                    }
                    if (ok) break;
                    if (attempt > 10000) throw new InvalidOperationException("could not draw disjoint matchings");
                }
                break;
            default:
                throw new ArgumentException("class must be A, B or C");
        }
        var f = Enumerable.Repeat(fixedCost, m).ToArray();
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                c[i, j] = cheap[i, j] ? rng.Next(0, 5) : big;
        return new UflpInstance($"gap{char.ToUpperInvariant(cls)}_n{n}_m{m}_k{k}_s{seed}", f, c);
    }

    /// <summary>
    /// Uniform random costs, the small analogue of the UflLib "Uniform" class: c_ij uniform in [0, cmax],
    /// equal fixed costs. Serves as a control family; it usually has a small duality gap.
    /// </summary>
    public static UflpInstance UniformRandom(int n, int m, int seed, double fixedCost = 3000, double cmax = 1000)
    {
        var rng = new Random(seed);
        var f = Enumerable.Repeat(fixedCost, m).ToArray();
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++) c[i, j] = Math.Round(cmax * rng.NextDouble());
        return new UflpInstance($"unif_n{n}_m{m}_s{seed}", f, c);
    }

    /// <summary>
    /// Kochetov--Ivanenko style instance with a large duality gap: every customer has a small
    /// random set of "cheap" facilities (cost 0) and all other facilities cost <paramref name="big"/>;
    /// all fixed costs are equal. See Kochetov and Ivanenko (2005) for the exact families Gap-A/B/C;
    /// this generator reproduces the flavour, not the published files.
    /// </summary>
    public static UflpInstance GapLike(int n, int m, int cheapPerCustomer, int seed, double fixedCost = 3000, double big = 3000)
    {
        var rng = new Random(seed);
        var f = Enumerable.Repeat(fixedCost, m).ToArray();
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < m; j++) c[i, j] = big;
            var cheap = Enumerable.Range(0, m).OrderBy(_ => rng.Next()).Take(cheapPerCustomer);
            foreach (var j in cheap) c[i, j] = 0;
        }
        return new UflpInstance($"gaplike_n{n}_m{m}_k{cheapPerCustomer}_s{seed}", f, c);
    }
}
