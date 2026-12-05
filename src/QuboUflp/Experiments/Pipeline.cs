using System.Diagnostics;
using QuboUflp.Io;
using QuboUflp.Model;
using QuboUflp.Solvers;

namespace QuboUflp.Experiments;

/// <summary>Settings of the full pipeline; every field has a command-line flag (see Program.cs usage).</summary>
public sealed class PipelineOptions
{
    /// <summary>Instances with more facilities than this are skipped entirely (m = number of QAOA qubits).</summary>
    public int MaxM { get; set; } = 17;
    /// <summary>Optional subfolder of data/pipeline/ so that reruns do not overwrite earlier results.</summary>
    public string Tag { get; set; } = "";
    public int[] Ks { get; set; } = { 3 };
    public double GurobiTime { get; set; } = 120;
    public int MaxVars { get; set; } = 260000;
    // classical facility-space baselines (M0) and D-Wave SA share the reads x sweeps budget
    public int Reads { get; set; } = 500;
    public int Sweeps { get; set; } = 1000;
    public int Seed { get; set; } = 1;
    // QAOA
    public string QaoaP { get; set; } = "1 2 3 4 5";
    public int QaoaRestarts { get; set; } = 16;
    public int QaoaShots { get; set; } = 2000;
    public bool QaoaWarm { get; set; } = true;
    /// <summary>Warm-start variants passed to qaoa_hubo.py (plain QAOA always runs). Final pool of the paper: dual, samples,
    /// dicke (Dicke-1, single shell) and dicke_range_eq (Dicke-R, equal-weight shells); dicke_lp and dicke_range remain
    /// available for reproducing the shell study.</summary>
    public string QaoaWarmModes { get; set; } = "dual samples dicke dicke_range_eq";
    /// <summary>Extra arguments passed verbatim to qaoa_hubo.py (e.g. "--no-plain --dicke-width 1").</summary>
    public string QaoaExtra { get; set; } = "";
    public string QaoaModels { get; set; } = "sparsified full";
    public string AnnealModels { get; set; } = "chain_full chain_sparsified assignment_exact";
    /// <summary>Models sampled by PSA (in process, see <see cref="QuboUflp.Experiments.AnnealModels"/>); empty: no PSA stage.</summary>
    public string PsaModels { get; set; } = "";
    // stages
    public bool RunExact { get; set; } = true;
    public bool RunM0 { get; set; } = true;
    public bool RunQaoa { get; set; } = true;
    public bool RunAnneal { get; set; } = true;
    public bool RunPsa { get; set; } = true;
    /// <summary>Python interpreters; default: environment variable QUBOUFLP_PYTHON, else "python".</summary>
    public string PythonQaoa { get; set; } = Environment.GetEnvironmentVariable("QUBOUFLP_PYTHON") ?? "python";
    public string PythonDwave { get; set; } = Environment.GetEnvironmentVariable("QUBOUFLP_PYTHON") ?? "python";
}

/// <summary>
/// One command for the whole experiment on a list of instances: Gurobi exact rows and dual ascent (ExactRuns),
/// the classical facility-space baselines M0 (local search and SA on F(y)), the export bundles, then QAOA/WS-QAOA
/// (quantum/qaoa_hubo.py) and D-Wave simulated annealing (quantum/anneal_qubo.py) as Python subprocesses.
/// Every output goes to data/pipeline/: model_sizes.csv, exact_runs.csv, m0_runs.csv, qaoa_runs.csv, anneal_runs.csv.
/// </summary>
public static class Pipeline
{
    public static int Run(IEnumerable<UflpInstance> all, PipelineOptions o)
    {
        var outDir = string.IsNullOrWhiteSpace(o.Tag) ? Path.Combine(RepoPaths.Data, "pipeline") : Path.Combine(RepoPaths.Data, "pipeline", o.Tag);
        Directory.CreateDirectory(outDir);
        var instances = new List<UflpInstance>();
        foreach (var inst in all)
        {
            if (inst.M > o.MaxM) { Console.WriteLine($"[pipeline] {inst.Name}: m={inst.M} > --maxm {o.MaxM}, skipped"); continue; }
            instances.Add(inst);
        }
        Console.WriteLine($"[pipeline] {instances.Count} instances with m <= {o.MaxM}; output in {outDir}");
        if (instances.Count == 0) return 1;

        Console.WriteLine("[pipeline] stage 0/5: model sizes, coupling counts, coefficient ranges, HUBO degrees");
        ModelSizes.Run(instances, o.Ks, Path.Combine(outDir, "model_sizes.csv"), o.MaxVars);
        if (o.RunExact)
        {
            Console.WriteLine("[pipeline] stage 1/5: Gurobi (ILP, assignment QUBO, chain QUBOs, truncated models) and dual ascent");
            ExactRuns.Run(instances, o.Ks, Path.Combine(outDir, "exact_runs.csv"), timeLimit: o.GurobiTime, maxVars: o.MaxVars);
        }
        if (o.RunM0)
        {
            Console.WriteLine("[pipeline] stage 2/5: M0, classical search directly on F(y)");
            RunM0(instances, o, Path.Combine(outDir, "m0_runs.csv"));
        }
        if (o.RunPsa && !string.IsNullOrWhiteSpace(o.PsaModels))
        {
            Console.WriteLine("[pipeline] stage 2b: PSA, polynomial simulated annealing on every listed model");
            RunPsa(instances, o, Path.Combine(outDir, "psa_runs.csv"));
        }
        Console.WriteLine("[pipeline] stage 3/5: export bundles for the quantum runners");
        var exportRoot = Path.Combine(RepoPaths.Data, "export");
        Export.Run(instances, o.Ks, exportRoot, o.MaxVars);
        var bundles = instances.Select(i => Quote(Path.Combine(exportRoot, i.Name))).ToArray();
        int rc = 0;
        if (o.RunQaoa)
        {
            Console.WriteLine("[pipeline] stage 4/5: QAOA / WS-QAOA (Qiskit circuits, exact simulation)");
            var qaoaOut = Path.Combine(outDir, "qaoa_runs.csv");
            if (File.Exists(qaoaOut)) File.Delete(qaoaOut);
            var qaoaArgs = $" --models {o.QaoaModels} --p {o.QaoaP} --restarts {o.QaoaRestarts} --shots {o.QaoaShots}" +
                (o.QaoaWarm ? $" --warm-modes {o.QaoaWarmModes}" : "") + $" --seed {o.Seed} --max-qubits {o.MaxM} --validate --out {Quote(qaoaOut)}" +
                (string.IsNullOrWhiteSpace(o.QaoaExtra) ? "" : " " + o.QaoaExtra);
            // One Python process per instance, so the instance loop is here in C#: a breakpoint on the RunPython line
            // pauses the run cleanly between two instances (no Python process alive), and rows are appended to qaoa_runs.csv.
            for (int k = 0; k < bundles.Length; k++)
            {
                Console.WriteLine($"[pipeline] QAOA instance {k + 1}/{bundles.Length}: {instances[k].Name}");
                rc |= RunPython(o.PythonQaoa, "quantum/qaoa_hubo.py", bundles[k] + qaoaArgs);
            }
        }
        if (o.RunAnneal)
        {
            Console.WriteLine("[pipeline] stage 5/5: D-Wave simulated annealing on the QUBO models (cold and warm start)");
            var annOut = Path.Combine(outDir, "anneal_runs.csv");
            if (File.Exists(annOut)) File.Delete(annOut);
            var annArgs = $" --models {o.AnnealModels} --reads {o.Reads} --sweeps {o.Sweeps} --seed {o.Seed} --out {Quote(annOut)}";
            for (int k = 0; k < bundles.Length; k++)
            {
                Console.WriteLine($"[pipeline] annealing instance {k + 1}/{bundles.Length}: {instances[k].Name}");
                rc |= RunPython(o.PythonDwave, "quantum/anneal_qubo.py", bundles[k] + annArgs);
                // Warm-started annealing (from (y_UB, w*(y_UB))) changed no result measurably in any earlier run and is no
                // longer part of the study; anneal_qubo.py --warm still supports it for reproduction.
            }
        }
        Console.WriteLine(rc == 0 ? $"[pipeline] done; results in {outDir}" : $"[pipeline] finished with errors (exit code {rc}); results so far in {outDir}");
        return rc;
    }

    /// <summary>
    /// PSA on every model of --psa-models, built in process by AnnealModels (the same construction as the exported files
    /// that D-Wave's annealer reads). Rows have the columns of anneal_runs.csv, with sampler = psa.
    /// </summary>
    public static void RunPsa(IEnumerable<UflpInstance> instances, PipelineOptions o, string csvPath)
    {
        using var csv = new CsvWriter(csvPath, "instance", "model", "sampler", "warm", "vars", "couplings", "reference", "reference_kind",
            "reads", "sweeps", "feasible_rate", "p_opt", "p_within_1pct", "mean_gap", "best_cost", "best_gap", "seconds");
        var names = o.PsaModels.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        foreach (var inst in instances)
        {
            var dual = Dual.DualAscent.Run(inst);
            var red = Dual.Reduction.Compute(inst, dual);
            var (reference, kind) = AnnealModels.Reference(inst, o.GurobiTime);
            double tol = 1e-6 * (1 + Math.Abs(reference));
            foreach (var name in names)
            {
                var (model, why) = AnnealModels.Build(name, inst, dual, red, reference, o.MaxVars);
                if (model == null) { Console.WriteLine($"[psa] {inst.Name} {name,-20} skipped: {why}"); continue; }
                var sw = Stopwatch.StartNew();
                var samples = PolynomialAnnealer.Sample(model.Problem, o.Reads, o.Sweeps, o.Seed);
                double secs = sw.Elapsed.TotalSeconds;
                int feas = 0, hit = 0, near = 0;
                double gapSum = 0, best = double.PositiveInfinity;
                foreach (var x in samples)
                {
                    var (ok, cost) = model.Score(x);
                    if (!ok) continue;
                    feas++;
                    gapSum += (cost - reference) / reference;
                    best = Math.Min(best, cost);
                    if (Math.Abs(cost - reference) <= tol) hit++;
                    if (cost <= reference * 1.01 + tol) near++;
                }
                int total = samples.Count;
                double meanGap = feas > 0 ? gapSum / feas : double.NaN;
                csv.Row(inst.Name, model.Name, "psa", false, model.Problem.NumVars, model.Problem.NumInteractions, reference, kind,
                        o.Reads, o.Sweeps, (double)feas / total, (double)hit / total, (double)near / total, meanGap, best,
                        (best - reference) / reference, secs);
                csv.Flush();
                Console.WriteLine($"  {inst.Name} {name,-20} psa: {model.Problem.NumVars} vars, feasible {(double)feas / total:F3}, P(opt) {(double)hit / total:F3}, " +
                                  $"P(<=1%) {(double)near / total:F3}, mean gap {meanGap:+0.0000%;-0.0000%}, best gap {(best - reference) / reference:+0.0000%;-0.0000%} ({secs:F1}s)");
            }
        }
        Console.WriteLine($"[psa] wrote {csvPath}");
    }

    public static void RunM0(IEnumerable<UflpInstance> instances, PipelineOptions o, string csvPath)
    {
        using var csv = new CsvWriter(csvPath, "instance", "n", "m", "method", "reference", "reference_kind", "reads", "sweeps",
            "p_opt", "p_within_1pct", "mean_gap", "best_cost", "best_gap", "evaluations", "seconds");
        foreach (var inst in instances)
        {
            double reference = inst.KnownOptimum; string kind = "published";
            if (double.IsNaN(reference) && !double.IsNaN(inst.BestKnown)) { reference = inst.BestKnown; kind = "best_known"; }
            if (double.IsNaN(reference))
            {
                if (GurobiSolver.Available) { reference = GurobiSolver.SolveIlp(inst, o.GurobiTime).Value; kind = "gurobi"; }
                else { reference = Dual.DualAscent.Run(inst).UpperBound; kind = "dual_ub"; }
            }
            double tol = 1e-6 * (1 + Math.Abs(reference));
            foreach (var r in new[] { FacilitySearch.LocalSearch(inst, o.Reads, o.Seed), FacilitySearch.Anneal(inst, o.Reads, o.Sweeps, o.Seed),
                                      FacilitySearch.Anneal(inst, o.Reads, o.Sweeps, o.Seed, finalState: true) })
            {
                double pOpt = r.Fraction(c => Math.Abs(c - reference) <= tol);
                double pNear = r.Fraction(c => c <= reference * 1.01 + tol);
                double meanGap = r.Costs.Average(c => (c - reference) / reference);
                Console.WriteLine($"[m0] {inst.Name} {r.Method,-16} P(opt) {pOpt:F3}  P(<=1%) {pNear:F3}  mean gap {meanGap:P3}  best gap {(r.Best - reference) / reference:P3}  {r.Seconds:F2}s");
                csv.Row(inst.Name, inst.N, inst.M, r.Method, reference, kind, r.Reads, r.Method.StartsWith("m0_anneal") ? o.Sweeps : 0,
                        pOpt, pNear, meanGap, r.Best, (r.Best - reference) / reference, r.Evaluations, r.Seconds);
            }
            csv.Flush();
        }
        Console.WriteLine($"[m0] wrote {csvPath}");
    }

    private static string Quote(string s) => s.Contains(' ') ? "\"" + s + "\"" : s;

    /// <summary>Run a Python script from the repository root and stream its output into this console.</summary>
    internal static int RunPython(string python, string script, string args)
    {
        var psi = new ProcessStartInfo(python, $"{Quote(Path.Combine(RepoPaths.Root, script))} {args}")
        {
            WorkingDirectory = RepoPaths.Root,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        Console.WriteLine($"[pipeline] {python} {script} ...");
        try
        {
            using var p = Process.Start(psi)!;
            p.OutputDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine(e.Data); };
            p.ErrorDataReceived += (_, e) => { if (e.Data != null) Console.Error.WriteLine(e.Data); };
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            if (p.ExitCode != 0) Console.WriteLine($"[pipeline] {script} exited with code {p.ExitCode}");
            return p.ExitCode;
        }
        catch (System.ComponentModel.Win32Exception ex)
        {
            Console.WriteLine($"[pipeline] could not start '{python}' ({ex.Message}). Set --python PATH, or the QUBOUFLP_PYTHON environment variable, " +
                              "to the interpreter of an environment with quantum/requirements.txt installed.");
            return 1;
        }
    }
}
