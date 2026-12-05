using QuboUflp.Model;

namespace QuboUflp.Solvers;

/// <summary>
/// M0, the classical baseline that works in the same m-dimensional space as the assignment-free models: no QUBO,
/// no auxiliaries, every candidate y != 0 evaluated by the nearest-open rule F(y). Two methods, both seeded:
///   LocalSearch      multi-start first-improvement FLIP/SWAP descent from random open sets;
///   Anneal           Metropolis simulated annealing with single flips on F(y), geometric schedule, the same
///                    reads x sweeps budget as the D-Wave sampler on the QUBO models.
/// Each start (read) yields one final solution, so the per-read statistics are directly comparable with the
/// per-read statistics of the annealer and with the per-shot statistics of QAOA.
/// </summary>
public static class FacilitySearch
{
    public sealed class RunStats
    {
        public required string Method { get; init; }
        public required int Reads { get; init; }
        public required double[] Costs { get; init; }
        public required double Seconds { get; init; }
        public required long Evaluations { get; init; }

        public double Best => Costs.Min();
        public double Fraction(Func<double, bool> pred) => Costs.Count(pred) / (double)Costs.Length;
    }

    /// <summary>Above this many facilities the SWAP neighbourhood (m^2 moves, each an O(nm) evaluation) is skipped.</summary>
    public const int SwapLimit = 100;

    public static RunStats LocalSearch(UflpInstance inst, int reads, int seed)
    {
        bool useSwap = inst.M <= SwapLimit;
        var rng = new Random(seed);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var costs = new double[reads];
        long evals = 0;
        for (int r = 0; r < reads; r++)
        {
            var y = RandomNonzero(inst.M, rng);
            double cur = inst.Evaluate(y); evals++;
            bool improved = true;
            while (improved)
            {
                improved = false;
                // FLIP moves in random order
                foreach (int j in Shuffled(inst.M, rng))
                {
                    y[j] = !y[j];
                    double v = inst.Evaluate(y); evals++;
                    if (v < cur - 1e-9) { cur = v; improved = true; break; }
                    y[j] = !y[j];
                }
                if (improved || !useSwap) continue;
                // SWAP moves: close one open facility, open one closed facility
                var open = Enumerable.Range(0, inst.M).Where(j => y[j]).OrderBy(_ => rng.Next()).ToArray();
                var closed = Enumerable.Range(0, inst.M).Where(j => !y[j]).OrderBy(_ => rng.Next()).ToArray();
                foreach (int a in open)
                {
                    foreach (int b in closed)
                    {
                        y[a] = false; y[b] = true;
                        double v = inst.Evaluate(y); evals++;
                        if (v < cur - 1e-9) { cur = v; improved = true; break; }
                        y[a] = true; y[b] = false;
                    }
                    if (improved) break;
                }
            }
            costs[r] = cur;
        }
        sw.Stop();
        return new RunStats { Method = useSwap ? "m0_local_search" : "m0_local_search_flip", Reads = reads, Costs = costs, Seconds = sw.Elapsed.TotalSeconds, Evaluations = evals };
    }

    /// <summary>
    /// Simulated annealing on F(y). With <paramref name="finalState"/> false (method m0_anneal) each read reports the best
    /// state it visited; with true (m0_anneal_final) the state it ends in, as D-Wave's sampler and the QUBO annealing rows
    /// do. Both use the same seeded trajectory, so the two rows of one instance come from the same runs.
    /// </summary>
    public static RunStats Anneal(UflpInstance inst, int reads, int sweeps, int seed, bool finalState = false)
    {
        var rng = new Random(seed);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        // Temperature scale from the typical size of a single-flip change at random points.
        double scale = 0; int samples = 0;
        for (int t = 0; t < 50; t++)
        {
            var y = RandomNonzero(inst.M, rng);
            double v = inst.Evaluate(y);
            int j = rng.Next(inst.M);
            y[j] = !y[j];
            double w = inst.Evaluate(y);
            if (!double.IsInfinity(w)) { scale += Math.Abs(w - v); samples++; }
        }
        scale = samples > 0 ? scale / samples : 1;
        double tStart = Math.Max(1e-9, scale), tEnd = Math.Max(1e-9, scale * 1e-3);
        double ratio = Math.Pow(tEnd / tStart, 1.0 / Math.Max(1, sweeps - 1));
        var costs = new double[reads];
        long evals = 0;
        for (int r = 0; r < reads; r++)
        {
            var y = RandomNonzero(inst.M, rng);
            double cur = inst.Evaluate(y), best = cur; evals++;
            double t = tStart;
            for (int s = 0; s < sweeps; s++)
            {
                for (int k = 0; k < inst.M; k++)
                {
                    int j = rng.Next(inst.M);
                    y[j] = !y[j];
                    double v = inst.Evaluate(y); evals++;
                    double d = v - cur;
                    if (!double.IsInfinity(v) && (d <= 0 || rng.NextDouble() < Math.Exp(-d / t)))
                    {
                        cur = v;
                        if (cur < best) best = cur;
                    }
                    else y[j] = !y[j];
                }
                t *= ratio;
            }
            costs[r] = finalState ? cur : best;
        }
        sw.Stop();
        return new RunStats { Method = finalState ? "m0_anneal_final" : "m0_anneal", Reads = reads, Costs = costs, Seconds = sw.Elapsed.TotalSeconds, Evaluations = evals };
    }

    private static bool[] RandomNonzero(int m, Random rng)
    {
        var y = new bool[m];
        double p = 0.15 + 0.5 * rng.NextDouble();
        for (int j = 0; j < m; j++) y[j] = rng.NextDouble() < p;
        if (!y.Any(b => b)) y[rng.Next(m)] = true;
        return y;
    }

    private static int[] Shuffled(int m, Random rng) => Enumerable.Range(0, m).OrderBy(_ => rng.Next()).ToArray();
}
