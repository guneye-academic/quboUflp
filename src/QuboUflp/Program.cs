using QuboUflp.Experiments;
using QuboUflp.Io;
using QuboUflp.Model;

namespace QuboUflp;

public static class Program
{
    private const string Usage = """
        QuboUflp - assignment-free quantum optimization models of the UFLP

        usage:
          QuboUflp                          run the demo (seeded 15x8 instance, checks, sample CSVs)
          QuboUflp gen                      write the generated benchmark set to data/raw/
          QuboUflp fetch                    download OR-Library cap71-cap134 into data/raw/orlib/ (+ data/optima.csv) and the UflLib
                                            packages CLSA/CLSB/CLSC (Kochetov-Ivanenko), Euklid, Uniform into data/raw/ufllib/
          QuboUflp sizes    [--K 2,3,5] FILES...   model sizes / ranges / degrees  -> data/model_sizes.csv
          QuboUflp exact    [--K 2,3,5] [--time S] FILES...  Gurobi on ILP and on every model -> data/exact_runs.csv
          QuboUflp export   [--K ...] FILES...               write data/export/<instance>/ bundles for the Python quantum runners
          QuboUflp lambda-check <files|@list>            UB_1 <= sum_i c_i^(m) per instance (no exclusion term needed?)
          QuboUflp lambda-scan <files|@list> [--time s]   penalty weights scaled by lambda, QUBOs solved exactly with Gurobi
          QuboUflp hardware <angles|devices|dry|probe|plan|run|analyze|status> [--python PATH] [options]
                                                    IBM / IQM hardware campaign via quantum/hardware_campaign.py
          QuboUflp pipeline [--maxm 17] [--K 3] [--time 120] [--reads 500] [--sweeps 1000] [--p "1 2 3 4 5"] [--restarts 16]
                            [--shots 2000] [--nowarm] [--warm-modes "dual samples dicke"] [--qaoa-models "sparsified full"] [--anneal-models "chain_full ..."]
                            [--python PATH] [--python-qaoa PATH] [--python-dwave PATH]
                            [--skip exact,m0,qaoa,anneal] FILES...
                                                    everything on instances with at most --maxm facilities: Gurobi + dual ascent,
                                                    M0 (classical search on F(y)), export, QAOA/WS-QAOA, D-Wave SA -> data/pipeline/
          QuboUflp hardgen  [--per 5] [--tries 200] [--minlpgap 0.01] [--minubgap 0.01] [--ratio 2] [--time S]
                                                    search small (m <= 20) instances with nonzero LP and dual-heuristic gaps
                                                    -> data/raw/hard/, data/hard_candidates.csv, data/bench_hard.lst

        --K    truncation levels (default 2,3,5);  --time  Gurobi time limit in seconds per model (default 600);
        --maxvars N  skip the assignment and full-chain models when they would exceed N binary variables (default 20000).
        --qlinearize N  (any command) Gurobi's PreQLinearize for all QUBO solves: -1 automatic (default), 0 keep quadratic,
                     1 linearize for a strong LP relaxation, 2 linearize compactly.
        FILES are OR-Library cap files, UflLib simple-format files ("FILE:" header) or plain matrix files; an argument
        @LIST reads one path per line from LIST (blank lines and lines starting with # ignored), e.g. @data/bench_tier1.lst.
        """;

    public static int Main(string[] args)
    {
        try
        {
            // --qlinearize N, valid for every command: Gurobi's PreQLinearize for all QUBO solves. Removed here, so that the
            // command parsers (pipeline, lambda-scan, ...) never see it.
            int qi = Array.IndexOf(args, "--qlinearize");
            if (qi >= 0 && qi + 1 < args.Length)
            {
                QuboUflp.Solvers.GurobiSolver.QLinearize = int.Parse(args[qi + 1], System.Globalization.CultureInfo.InvariantCulture);
                args = args.Where((_, k) => k != qi && k != qi + 1).ToArray();
                Console.WriteLine($"[gurobi] PreQLinearize = {QuboUflp.Solvers.GurobiSolver.QLinearize} for all QUBO solves");
            }
            if (args.Length == 0) return Demo.Run();
            var cmd = args[0].ToLowerInvariant();
            var (ks, time, maxVars, files) = ParseOptions(args.Skip(1).ToArray());
            switch (cmd)
            {
                case "gen":
                    return Generate();
                case "fetch":
                {
                    int a = OrlibDownloader.RunAsync(Path.Combine(RepoPaths.RawInstances, "orlib")).GetAwaiter().GetResult();
                    int b = OrlibDownloader.FetchUflLibAsync(Path.Combine(RepoPaths.RawInstances, "ufllib")).GetAwaiter().GetResult();
                    return Math.Max(a, b);
                }
                case "sizes":
                    ModelSizes.Run(Load(files), ks, Path.Combine(RepoPaths.Data, "model_sizes.csv"), maxVars);
                    return 0;
                case "qaoa-export":
                    {
                        // qaoa-export [--max-qubits 22] [--K list] FILES...  every model within the qubit cap -> data/qaoa_models/
                        // (truncated models only when --K is given; the paper's campaign does not use them)
                        int mi = Array.IndexOf(args, "--max-qubits");
                        int maxQ = mi >= 0 && mi + 1 < args.Length ? int.Parse(args[mi + 1], System.Globalization.CultureInfo.InvariantCulture) : 22;
                        var expK = args.Contains("--K") ? ks : Array.Empty<int>();
                        QaoaExport.Run(Load(files), Path.Combine(RepoPaths.Data, "qaoa_models"), maxQ, expK);
                        return 0;
                    }
                case "qa-reduced-check":
                    {
                        // qa-reduced-check FILES...  QA3 on full and reduced lists (QA3-R): layout of the full model, its energy
                        // against the formula, and exactness by brute force (every minimizer feasible at the optimum).
                        int ok = 0, total = 0;
                        foreach (var inst in Load(files))
                        {
                            int n = inst.N, m = inst.M;
                            var dual = Dual.DualAscent.Run(inst);
                            double opt = double.PositiveInfinity;                         // optimum by enumerating the open sets
                            for (int mask = 1; mask < (1 << m); mask++)
                            {
                                var o = new bool[m]; for (int j = 0; j < m; j++) o[j] = ((mask >> j) & 1) == 1;
                                opt = Math.Min(opt, inst.Evaluate(o));
                            }
                            double tol = 1e-6 * (1 + Math.Abs(opt));
                            var full = Qubo.AssignmentModel.Build(inst, Qubo.AssignmentPenalty.Exact, dual.UpperBound);
                            bool layout = Enumerable.Range(0, m).All(j => full.YVar[j] == j)
                                && Enumerable.Range(0, n).All(i => Enumerable.Range(0, m).All(j => full.XVar[i, j] == m + i * m + j));
                            var rng = new Random(1); bool energy = true;
                            for (int r = 0; r < 200; r++)
                            {
                                var smp = new bool[full.Bqm.NumVars]; for (int v = 0; v < smp.Length; v++) smp[v] = rng.Next(2) == 1;
                                double e = 0;
                                for (int j = 0; j < m; j++) if (smp[full.YVar[j]]) e += inst.F[j];
                                for (int i = 0; i < n; i++)
                                {
                                    int cnt = 0;
                                    for (int j = 0; j < m; j++) if (smp[full.XVar[i, j]]) { cnt++; e += inst.C[i, j] + (smp[full.YVar[j]] ? 0 : full.Beta[i]); }
                                    e += full.Alpha[i] * (1 - cnt) * (1 - cnt);
                                }
                                if (Math.Abs(e - full.Bqm.Energy(smp)) > 1e-6 * (1 + Math.Abs(e))) energy = false;
                            }
                            (bool exact, double min, int minimizers) Brute(Qubo.AssignmentModel a)
                            {
                                int nv = a.Bqm.NumVars; double best = double.PositiveInfinity; var argmins = new List<long>();
                                var smp = new bool[nv];
                                for (long mask = 0; mask < (1L << nv); mask++)
                                {
                                    for (int v = 0; v < nv; v++) smp[v] = ((mask >> v) & 1) == 1;
                                    double e = a.Bqm.Energy(smp);
                                    if (e < best - tol) { best = e; argmins.Clear(); argmins.Add(mask); }
                                    else if (Math.Abs(e - best) <= tol) argmins.Add(mask);
                                }
                                bool allOk = Math.Abs(best - opt) <= tol && argmins.All(mask =>
                                {
                                    for (int v = 0; v < nv; v++) smp[v] = ((mask >> v) & 1) == 1;
                                    var (feas, _, cost) = a.Decode(smp); return feas && Math.Abs(cost - opt) <= tol;
                                });
                                return (allOk, best, argmins.Count);
                            }
                            string fullTxt = "not enumerated";
                            bool fullOk = true;
                            if (full.Bqm.NumVars <= 22) { var (e1, mn1, k1) = Brute(full); fullOk = e1; fullTxt = $"{full.Bqm.NumVars} vars, exact {e1} ({k1} minimizers)"; }
                            var red = Dual.Reduction.Compute(inst, dual);
                            var qar = Qubo.AssignmentModel.Build(inst, Qubo.AssignmentPenalty.Exact, dual.UpperBound, lists: red.Allowed);
                            var (e2, mn2, k2) = qar.Bqm.NumVars <= 26 ? Brute(qar) : (true, double.NaN, 0);
                            bool all = layout && energy && fullOk && e2;
                            total++; if (all) ok++;
                            Console.WriteLine($"[qa-reduced-check] {inst.Name,-8} opt {opt,8:F1} | full: layout {layout}, energy {energy}, {fullTxt} | " +
                                              $"reduced ({red.Mode}): {qar.Bqm.NumVars} vars, {qar.Bqm.NumCouplings} couplings, exact {e2} ({k2} minimizers)");
                        }
                        Console.WriteLine($"[qa-reduced-check] passed on {ok} of {total} instances");
                        return ok == total ? 0 : 1;
                    }
                case "ros-equiv":
                    {
                        // ros-equiv FILES...  the Rosenberg builder with heap compaction against the original one (without): identical models?
                        int same = 0, total = 0;
                        foreach (var inst in Load(files))
                        {
                            var lists = Qubo.Lists.Full(inst);
                            var t0 = System.Diagnostics.Stopwatch.StartNew();
                            var fast = Qubo.RosenbergModel.Build(inst, lists, upper: false);
                            double tf = t0.Elapsed.TotalSeconds; t0.Restart();
                            var slow = Qubo.RosenbergModel.Build(inst, lists, upper: false, compact: false);
                            double ts = t0.Elapsed.TotalSeconds;
                            var (f, l) = (fast.Bqm, slow.Bqm);
                            bool eq = f.NumVars == l.NumVars && Math.Abs(f.Offset - l.Offset) < 1e-9 * (1 + Math.Abs(l.Offset))
                                && f.Linear.Count == l.Linear.Count && f.Quadratic.Count == l.Quadratic.Count
                                && f.Linear.All(kv => l.Linear.TryGetValue(kv.Key, out var c) && Math.Abs(c - kv.Value) < 1e-9 * (1 + Math.Abs(c)))
                                && f.Quadratic.All(kv => l.Quadratic.TryGetValue(kv.Key, out var c) && Math.Abs(c - kv.Value) < 1e-9 * (1 + Math.Abs(c)))
                                && fast.Substitutions.Select(x => (x.A, x.B)).SequenceEqual(slow.Substitutions.Select(x => (x.A, x.B)));
                            total++; if (eq) same++;
                            Console.WriteLine($"[ros-equiv] {inst.Name,-26} {f.NumVars,7} vars {f.NumCouplings,8} couplings  identical: {eq}  " +
                                              $"(compacted {tf:F2} s, original {ts:F2} s)");
                        }
                        Console.WriteLine($"[ros-equiv] identical models on {same} of {total} instances");
                        return same == total ? 0 : 1;
                    }
                case "size-table":
                    {
                        // size-table [--no-lp] FILES...  QA, H and H-Q-Chain on the full, DA and LP lists -> data/size_table.csv
                        SizeTable.Run(Load(files), Path.Combine(RepoPaths.Data, "size_table.csv"), withLp: !args.Contains("--no-lp"));
                        return 0;
                    }
                case "tinygen":
                    {
                        // tinygen [--candidates 4000] [--seed 2026]  the tiny instances (all models within 22 qubits) -> data/tiny/
                        int ci = Array.IndexOf(args, "--candidates"), si = Array.IndexOf(args, "--seed");
                        int cand = ci >= 0 && ci + 1 < args.Length ? int.Parse(args[ci + 1], System.Globalization.CultureInfo.InvariantCulture) : 4000;
                        int sd = si >= 0 && si + 1 < args.Length ? int.Parse(args[si + 1], System.Globalization.CultureInfo.InvariantCulture) : 2026;
                        TinyGen.Run(Path.Combine(RepoPaths.Data, "tiny"), cand, sd);
                        return 0;
                    }
                case "psa-check":
                    return Solvers.PolynomialAnnealer.SelfTest() == 0 ? 0 : 1;
                case "ros-check":
                    // ros-check            brute-force exactness test of H-Q-Ros on random small instances
                    // ros-check FILES...   size and build time of H-Q-Ros next to H-Q-Chain on the given instances
                    if (args.Length > 1) { Qubo.RosenbergModel.Compare(Load(args.Skip(1).ToArray())); return 0; }
                    return Qubo.RosenbergModel.SelfTest() == 0 ? 0 : 1;
                case "exact":
                    ExactRuns.Run(Load(files), ks, Path.Combine(RepoPaths.Data, "exact_runs.csv"), timeLimit: time, maxVars: maxVars);
                    return 0;
                case "hardgen":
                {
                    int per = 5, tries = 200; double minLpGap = 0.01, minUbGap = 0.01, ratio = 2.0;
                    var rest = args.Skip(1).ToArray();
                    for (int i = 0; i + 1 < rest.Length; i++)
                    {
                        var ci = System.Globalization.CultureInfo.InvariantCulture;
                        if (rest[i] == "--per") per = int.Parse(rest[i + 1], ci);
                        else if (rest[i] == "--tries") tries = int.Parse(rest[i + 1], ci);
                        else if (rest[i] == "--minlpgap") minLpGap = double.Parse(rest[i + 1], ci);
                        else if (rest[i] == "--minubgap") minUbGap = double.Parse(rest[i + 1], ci);
                        else if (rest[i] == "--ratio") ratio = double.Parse(rest[i + 1], ci);
                    }
                    HardGen.Run(per, tries, minLpGap, minUbGap, ratio, time);
                    return 0;
                }
                case "hardware":
                    return Hardware.Run(args);
                case "lambda-check":
                    LambdaScan.Check(Load(files), Path.Combine(RepoPaths.Data, "lambda_check.csv"));
                    return 0;
                case "lambda-scan":
                    LambdaScan.Scan(Load(files), Path.Combine(RepoPaths.Data, "lambda_scan.csv"), time);
                    return 0;
                case "export":
                {
                    int ri = Array.IndexOf(args, "--reduction");     // same switch as the pipeline: linear (default) | lp | dualoc
                    if (ri >= 0 && ri + 1 < args.Length)
                        Dual.Reduction.Mode = args[ri + 1] switch { "ndgr" or "lp" => Dual.ReductionMode.Lp, "dualoc" => Dual.ReductionMode.Dualoc, "ndgr-fast" or "da" or "linear" => Dual.ReductionMode.Linear,
                            var bad => throw new ArgumentException($"--reduction: unknown value '{bad}' (ndgr, ndgr-fast; also lp, da, dualoc)") };
                    Export.Run(Load(files), ks, Path.Combine(RepoPaths.Data, "export"), maxVars);
                    return 0;
                }
                case "pipeline":
                {
                    var o = new PipelineOptions { GurobiTime = time, MaxVars = maxVars };
                    if (args.Contains("--K")) o.Ks = ks;
                    var rest = args.Skip(1).ToArray();
                    var ci = System.Globalization.CultureInfo.InvariantCulture;
                    for (int i = 0; i < rest.Length; i++)
                    {
                        string v = i + 1 < rest.Length ? rest[i + 1] : "";
                        switch (rest[i])
                        {
                            case "--maxm": o.MaxM = int.Parse(v, ci); break;
                            case "--tag": o.Tag = v; break;
                            case "--reads": o.Reads = int.Parse(v, ci); break;
                            case "--ros-max-work": Qubo.RosenbergModel.MaxPairWork = double.Parse(v, ci); break;
                            case "--sweeps": o.Sweeps = int.Parse(v, ci); break;
                            case "--seed": o.Seed = int.Parse(v, ci); break;
                            case "--p": o.QaoaP = v; break;
                            case "--restarts": o.QaoaRestarts = int.Parse(v, ci); break;
                            case "--shots": o.QaoaShots = int.Parse(v, ci); break;
                            case "--nowarm": o.QaoaWarm = false; break;
                            case "--warm-modes": o.QaoaWarmModes = v; break;
                            case "--qaoa-extra": o.QaoaExtra = v; break;
                            case "--reduction": Dual.Reduction.Mode = v switch { "ndgr" or "lp" => Dual.ReductionMode.Lp, "dualoc" => Dual.ReductionMode.Dualoc, "ndgr-fast" or "da" or "linear" => Dual.ReductionMode.Linear,
                                var bad => throw new ArgumentException($"--reduction: unknown value '{bad}' (ndgr, ndgr-fast; also lp, da, dualoc)") }; break;
                            case "--exact-models": Experiments.ExactRuns.Models = v.Split(new[] { ' ', ',' }, StringSplitOptions.RemoveEmptyEntries); break;
                            case "--lambda-factor": Experiments.Export.LambdaFactor = double.Parse(v, System.Globalization.CultureInfo.InvariantCulture); break;
                            case "--upper-k": Dual.Reduction.UpperK = int.Parse(v, System.Globalization.CultureInfo.InvariantCulture); break;
                            case "--qaoa-models": o.QaoaModels = v; break;
                            case "--anneal-models": o.AnnealModels = v; break;
                            case "--psa-models": o.PsaModels = v; break;
                            case "--python": o.PythonQaoa = o.PythonDwave = v; break;
                            case "--python-qaoa": o.PythonQaoa = v; break;
                            case "--python-dwave": o.PythonDwave = v; break;
                            case "--skip":
                                foreach (var stage in v.Split(','))
                                    switch (stage.Trim().ToLowerInvariant())
                                    {
                                        case "exact": o.RunExact = false; break;
                                        case "m0": o.RunM0 = false; break;
                                        case "qaoa": o.RunQaoa = false; break;
                                        case "anneal": o.RunAnneal = false; break;
                                        case "psa": o.RunPsa = false; break;
                                    }
                                break;
                        }
                    }
                    return Pipeline.Run(Load(files), o);
                }
                default:
                    Console.WriteLine(Usage);
                    return 1;
            }
        }
        catch (Exception ex)
        {
            if (System.Diagnostics.Debugger.IsAttached) throw; // let Visual Studio break at the fault under F5
            Console.Error.WriteLine($"error: {ex.Message}");
            return 2;
        }
    }

    private static (int[] Ks, double Time, int MaxVars, string[] Files) ParseOptions(string[] rest)
    {
        var ks = new[] { 2, 3, 5 };
        double time = 600;
        int maxVars = 260000;
        var files = new List<string>();
        for (int i = 0; i < rest.Length; i++)
        {
            if (rest[i] == "--K" && i + 1 < rest.Length)
            {
                ks = rest[++i].Split(',').Select(int.Parse).ToArray();
                continue;
            }
            if (rest[i] == "--time" && i + 1 < rest.Length)
            {
                time = double.Parse(rest[++i], System.Globalization.CultureInfo.InvariantCulture);
                continue;
            }
            if (rest[i] == "--maxvars" && i + 1 < rest.Length)
            {
                maxVars = int.Parse(rest[++i], System.Globalization.CultureInfo.InvariantCulture);
                continue;
            }
            if (rest[i] == "--nowarm" || rest[i] == "--verify" || rest[i] == "--no-start" || rest[i] == "--no-lp") continue;
            if (rest[i].StartsWith("--"))   // option of a specific command (pipeline, hardgen): skip it and its value
            {
                i++;
                continue;
            }
            if (rest[i].StartsWith('@'))
            {
                var list = Resolve(rest[i][1..]);
                foreach (var line in File.ReadAllLines(list))
                {
                    var t = line.Trim();
                    if (t.Length == 0 || t.StartsWith('#')) continue;
                    files.Add(t);
                }
                continue;
            }
            files.Add(rest[i]);
        }
        return (ks, time, maxVars, files.ToArray());
    }

    private static IEnumerable<UflpInstance> Load(string[] files)
    {
        if (files.Length == 0) throw new ArgumentException("no instance files given");
        foreach (var f in files)
        {
            var path = Resolve(f);
            Console.WriteLine($"reading {path}");
            yield return InstanceReaders.Read(path);
        }
    }

    /// <summary>
    /// A path that does not exist relative to the working directory is tried relative to the
    /// repository root, so launch profiles can say data/raw/orlib/cap71.txt whatever the working directory is.
    /// </summary>
    private static string Resolve(string path)
    {
        if (File.Exists(path) || Directory.Exists(path)) return Path.GetFullPath(path);
        var fromRoot = Path.Combine(RepoPaths.Root, path);
        if (File.Exists(fromRoot) || Directory.Exists(fromRoot)) return fromRoot;
        throw new FileNotFoundException($"instance path not found: {path} (also tried {fromRoot})");
    }

    /// <summary>Seeded generated set, written in the matrix format so that every experiment can read it.</summary>
    private static int Generate()
    {
        var dir = RepoPaths.RawInstances;
        var set = new List<UflpInstance>();
        foreach (var (n, m) in new[] { (15, 8), (30, 15), (50, 16), (50, 25), (50, 50) })
            for (int seed = 1; seed <= 3; seed++) set.Add(InstanceGenerator.Euclidean(n, m, seed));
        foreach (var (n, m, k) in new[] { (30, 30, 5), (50, 50, 8), (100, 100, 10) })
            for (int seed = 1; seed <= 3; seed++) set.Add(InstanceGenerator.GapLike(n, m, k, seed));
        foreach (var inst in set)
            InstanceReaders.WriteMatrix(inst, Path.Combine(dir, inst.Name + ".txt"));
        File.WriteAllText(Path.Combine(dir, "README.md"),
            "Generated instances in the plain matrix format (first line \"n m\", then the m fixed costs, then n rows of m service costs).\n" +
            "Download the public benchmarks here as well: OR-Library cap71-cap134, Kochetov-Ivanenko Gap-A/B/C, Koerkel-Ghosh ga250/ga500.\n");
        Console.WriteLine($"wrote {set.Count} instances to {dir}");
        return 0;
    }
}
