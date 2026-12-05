using QuboUflp.Qubo;

namespace QuboUflp.Solvers;

public sealed record SaOptions(int NumReads = 20, int Sweeps = 2000, int Seed = 1, double? TStart = null, double? TEnd = null);

public sealed class SaResult
{
    public required bool[] Best { get; init; }
    public required double BestEnergy { get; init; }
    public required List<(bool[] Sample, double Energy)> Samples { get; init; }
}

/// <summary>
/// Seeded single-flip Metropolis annealing on a binary quadratic model with a geometric schedule.
/// A classical stand-in for the annealer so that models can be exercised without hardware; it is a
/// heuristic and makes no optimality claim (exact values come from Gurobi).
/// </summary>
public static class SimulatedAnnealing
{
    public static SaResult Run(Bqm bqm, SaOptions opt, bool[]? initial = null)
    {
        int nv = bqm.NumVars;
        var adj = bqm.BuildAdjacency();
        double tStart = opt.TStart ?? Math.Max(1e-9, 0.5 * bqm.MaxAbsCoefficient());
        double tEnd = opt.TEnd ?? Math.Max(1e-12, 0.05 * bqm.MinAbsNonzeroCoefficient());
        if (tEnd >= tStart) tEnd = tStart / 100;
        double ratio = Math.Pow(tEnd / tStart, 1.0 / Math.Max(1, opt.Sweeps - 1));

        var rng = new Random(opt.Seed);
        var samples = new List<(bool[], double)>(opt.NumReads);
        bool[]? best = null;
        double bestE = double.PositiveInfinity;
        var order = Enumerable.Range(0, nv).ToArray();

        for (int read = 0; read < opt.NumReads; read++)
        {
            var x = new bool[nv];
            if (initial != null && initial.Length == nv) Array.Copy(initial, x, nv);
            else for (int i = 0; i < nv; i++) x[i] = rng.NextDouble() < 0.5;
            double e = bqm.Energy(x);
            double localBestE = e;
            var localBest = (bool[])x.Clone();
            double t = tStart;
            for (int sweep = 0; sweep < opt.Sweeps; sweep++)
            {
                Shuffle(order, rng);
                foreach (int i in order)
                {
                    double d = bqm.FlipDelta(x, i, adj);
                    if (d <= 0 || rng.NextDouble() < Math.Exp(-d / t))
                    {
                        x[i] = !x[i];
                        e += d;
                        if (e < localBestE - 1e-12) { localBestE = e; Array.Copy(x, localBest, nv); }
                    }
                }
                t *= ratio;
            }
            samples.Add((localBest, localBestE));
            if (localBestE < bestE) { bestE = localBestE; best = localBest; }
        }
        return new SaResult { Best = best!, BestEnergy = bestE, Samples = samples };
    }

    private static void Shuffle(int[] a, Random rng)
    {
        for (int i = a.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (a[i], a[j]) = (a[j], a[i]);
        }
    }
}
