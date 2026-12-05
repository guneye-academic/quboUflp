using QuboUflp.Dual;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Qubo;

namespace QuboUflp.Experiments;

/// <summary>
/// Sizes of the assignment QUBO (QA), the HUBO (H) and its chain quadratization (H-Q-Chain) on the same lists: the full
/// lists (no reduction), the lists of configuration DA and those of configuration LP. Every model is sized on exactly the
/// lists of its configuration, so the three column groups of a row differ only in the reduction.
///
///   QA         variables sum_i |A_i| + m' (x_ij for the surviving pairs, y_j for the facilities in some list) and couplings
///              sum_i C(|A_i|, 2) from the assignment penalty plus sum_i |A_i| from the linking penalty (analytic: the
///              model is not built, which matters at 500 facilities, where it has 62.6 million couplings);
///   H          variables m' and interaction terms = distinct monomials of degree at least two (a monomial shared by
///              several customers counts once), from the built polynomial;
///   H-Q-Chain  variables and couplings of the built quadratic model.
/// The all-closed exclusion term is not counted (Lambda = 0 on every instance of the paper).
/// Writes data/size_table.csv; scripts/size_table.py pools it per family.
/// </summary>
public static class SizeTable
{
    public static readonly string[] Header =
    {
        "instance", "n", "m", "config", "m_prime", "pairs", "mean_L", "max_L",
        "qa_vars", "qa_couplings", "h_vars", "h_terms", "h_degree", "chain_vars", "chain_couplings", "seconds",
    };

    public static void Run(IEnumerable<UflpInstance> instances, string csvPath, bool withLp)
    {
        using var csv = new CsvWriter(csvPath, Header);
        var keepMode = Reduction.Mode;
        try
        {
            foreach (var inst in instances)
            {
                var dual = DualAscent.Run(inst);
                var configs = new List<(string Name, int[][] Lists, bool Upper)> { ("none", Lists.Full(inst), false) };
                Reduction.Mode = ReductionMode.Linear;
                configs.Add(("da", Reduction.Compute(inst, dual).Allowed, true));
                if (withLp)
                {
                    Reduction.Mode = ReductionMode.Lp;
                    configs.Add(("lp", Reduction.Compute(inst, dual).Allowed, true));
                }
                foreach (var (name, lists, upper) in configs)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    int mPrime = lists.SelectMany(l => l).Distinct().Count();
                    long pairs = lists.Sum(l => (long)l.Length);
                    long qaCouplings = lists.Sum(l => (long)l.Length * (l.Length - 1) / 2) + pairs;
                    var poly = PolynomialModel.Build(inst, lists, upper);
                    long hTerms = poly.Monomials.Where(t => t.Coef != 0 && t.Facilities.Length >= 2)
                                                .Select(t => string.Join(",", t.Facilities.OrderBy(j => j)))
                                                .Distinct().LongCount();
                    var chain = ChainModel.Build(inst, lists, upper);
                    csv.Row(inst.Name, inst.N, inst.M, name, mPrime, pairs, (double)pairs / inst.N, lists.Max(l => l.Length),
                            pairs + mPrime, qaCouplings, mPrime, hTerms, poly.Degree, chain.Bqm.NumVars, chain.Bqm.NumCouplings,
                            sw.Elapsed.TotalSeconds);
                    Console.WriteLine($"[size-table] {inst.Name,-26} {name,-4}: QA {pairs + mPrime}/{qaCouplings}, H {mPrime}/{hTerms}, " +
                                      $"H-Q-Chain {chain.Bqm.NumVars}/{chain.Bqm.NumCouplings}");
                }
                csv.Flush();
            }
        }
        finally { Reduction.Mode = keepMode; }
    }
}
