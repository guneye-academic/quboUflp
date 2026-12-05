using QuboUflp.Model;
using QuboUflp.Qubo;
#if GUROBI
using Gurobi;
#endif

namespace QuboUflp.Solvers;

public sealed class ExactResult
{
    public required double Value { get; init; }
    public required double Bound { get; init; }
    public required bool[] Sample { get; init; }
    public required string Status { get; init; }
    public required double Seconds { get; init; }
    /// <summary>LP values of y for a relaxation solve; null otherwise.</summary>
    public double[]? Fractional { get; init; }
    public bool Optimal => Status == "OPTIMAL";
}

/// <summary>
/// Exact solvers via Gurobi: the strong integer program of the UFLP (the reference optimum) and
/// any binary quadratic model (to certify what a QUBO model itself delivers). Compiled in only when
/// the GUROBI symbol is defined by the project file, i.e. when GUROBI_HOME points at a local
/// installation; otherwise <see cref="Available"/> is false and the methods throw.
/// </summary>
public static class GurobiSolver
{
    /// <summary>
    /// Gurobi's PreQLinearize for every QUBO solve (<see cref="SolveBqm"/>): -1 automatic (Gurobi's default, used for
    /// all results of the paper unless stated), 0 keep the quadratic objective, 1 linearize for a strong LP relaxation,
    /// 2 linearize compactly. Set from the command line with --qlinearize N (any command).
    /// </summary>
    public static int QLinearize { get; set; } = -1;

#if GUROBI
    public static bool Available => true;

    /// <summary>Strong LP relaxation (y continuous in [0,1]); Sample holds y_j > 0.5 and Fractional the LP y values.</summary>
    public static (double Value, double[] Y, string Status, double Seconds) SolveLp(UflpInstance inst, double timeLimitSeconds = 600)
    {
        var r = SolveStrong(inst, timeLimitSeconds, false, relax: true);
        return (r.Value, r.Fractional!, r.Status, r.Seconds);
    }

    /// <summary>
    /// Strong relaxation restricted to the allowed customer-facility pairs, in the form of Letchford and Miller (2014):
    /// min f y + sum c x  s.t.  sum_{j allowed} x_ij >= 1 (i),  x_ij <= y_j,  x, y >= 0 (no upper bounds, which does not
    /// change the value). Its dual is exactly the condensed dual max sum v_i s.t. sum_i (v_i - c_ij)^+ <= f_j over the
    /// allowed pairs, so the duals V of the covering constraints are a dual-feasible vector for the reduction tests.
    /// </summary>
    public static (double Value, double[] V, string Status, double Seconds) SolveReducedLp(UflpInstance inst, bool[,] allowed, double timeLimitSeconds = 600, int threads = 0)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var env = new GRBEnv(true);
        env.Set(GRB.IntParam.OutputFlag, 0);
        env.Start();
        using var model = new GRBModel(env);
        model.Parameters.TimeLimit = timeLimitSeconds;
        model.Parameters.Method = 1;   // dual simplex, as recommended for this LP by Letchford and Miller
        if (threads > 0) model.Parameters.Threads = threads;
        int n = inst.N, m = inst.M;
        var y = new GRBVar[m];
        for (int j = 0; j < m; j++) y[j] = model.AddVar(0.0, GRB.INFINITY, inst.F[j], GRB.CONTINUOUS, $"y{j}");
        var cover = new GRBConstr[n];
        for (int i = 0; i < n; i++)
        {
            var expr = new GRBLinExpr();
            for (int j = 0; j < m; j++)
            {
                if (!allowed[i, j]) continue;
                var x = model.AddVar(0.0, GRB.INFINITY, inst.C[i, j], GRB.CONTINUOUS, $"x{i}_{j}");
                expr.AddTerm(1.0, x);
                model.AddConstr(x <= y[j], $"link{i}_{j}");
            }
            cover[i] = model.AddConstr(expr >= 1.0, $"cover{i}");
        }
        model.ModelSense = GRB.MINIMIZE;
        model.Optimize();
        sw.Stop();
        var v = new double[n];
        bool ok = model.Status == GRB.Status.OPTIMAL;
        if (ok) for (int i = 0; i < n; i++) v[i] = Math.Max(0.0, cover[i].Get(GRB.DoubleAttr.Pi));
        return (ok ? model.ObjVal : double.NaN, v, StatusName(model.Status), sw.Elapsed.TotalSeconds);
    }

    /// <summary>Strong formulation: binary y, continuous x in [0,1] (integral given y), sum_j x_ij = 1, x_ij &lt;= y_j.</summary>
    public static ExactResult SolveIlp(UflpInstance inst, double timeLimitSeconds = 600, bool verbose = false) =>
        SolveStrong(inst, timeLimitSeconds, verbose, relax: false);

    private static ExactResult SolveStrong(UflpInstance inst, double timeLimitSeconds, bool verbose, bool relax)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var env = new GRBEnv(true);
        env.Set(GRB.IntParam.OutputFlag, verbose ? 1 : 0);
        env.Start();
        using var model = new GRBModel(env);
        model.Parameters.TimeLimit = timeLimitSeconds;
        int n = inst.N, m = inst.M;
        var y = new GRBVar[m];
        for (int j = 0; j < m; j++) y[j] = model.AddVar(0.0, 1.0, inst.F[j], relax ? GRB.CONTINUOUS : GRB.BINARY, $"y{j}");
        var x = new GRBVar[n, m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                x[i, j] = model.AddVar(0.0, 1.0, inst.C[i, j], GRB.CONTINUOUS, $"x{i}_{j}");
        for (int i = 0; i < n; i++)
        {
            var expr = new GRBLinExpr();
            for (int j = 0; j < m; j++) expr.AddTerm(1.0, x[i, j]);
            model.AddConstr(expr == 1.0, $"assign{i}");
            for (int j = 0; j < m; j++) model.AddConstr(x[i, j] <= y[j], $"link{i}_{j}");
        }
        model.ModelSense = GRB.MINIMIZE;
        model.Optimize();
        sw.Stop();
        var open = new bool[m];
        var frac = new double[m];
        bool hasSol = model.SolCount > 0;
        if (hasSol) for (int j = 0; j < m; j++) { frac[j] = y[j].X; open[j] = frac[j] > 0.5; }
        return new ExactResult
        {
            Value = hasSol ? model.ObjVal : double.NaN,
            Bound = relax ? (hasSol ? model.ObjVal : double.NaN) : model.ObjBound,
            Sample = open,
            Fractional = frac,
            Status = StatusName(model.Status),
            Seconds = sw.Elapsed.TotalSeconds,
        };
    }

    /// <summary>
    /// Minimize a binary quadratic model exactly (Gurobi linearizes binary products internally).
    /// If <paramref name="atLeastOneOf"/> is given, the linear constraint sum of those variables >= 1 is
    /// added, so that for the assignment-free models the minimum is taken over y != 0.
    /// </summary>
    public static ExactResult SolveBqm(Bqm bqm, double timeLimitSeconds = 600, bool verbose = false, int[]? atLeastOneOf = null)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            return SolveBqmCore(bqm, timeLimitSeconds, verbose, atLeastOneOf, sw);
        }
        catch (Exception e) when (e is OutOfMemoryException || (e is GRBException g && g.ErrorCode == GRB.Error.OUT_OF_MEMORY))
        {
            // A model that does not fit in memory is a result, not a crash: report it and let the run continue.
            // (Seen on the 250 x 250 assignment QUBO, 7.8 million couplings, which Gurobi linearizes in presolve.)
            GC.Collect();
            return new ExactResult
            {
                Value = double.NaN, Bound = double.NaN, Sample = new bool[bqm.NumVars],
                Status = "OUT_OF_MEMORY", Seconds = sw.Elapsed.TotalSeconds,
            };
        }
    }

    private static ExactResult SolveBqmCore(Bqm bqm, double timeLimitSeconds, bool verbose, int[]? atLeastOneOf, System.Diagnostics.Stopwatch sw)
    {
        using var env = new GRBEnv(true);
        env.Set(GRB.IntParam.OutputFlag, verbose ? 1 : 0);
        env.Start();
        using var model = new GRBModel(env);
        model.Parameters.TimeLimit = timeLimitSeconds;
        model.Parameters.NonConvex = 2;
        model.Parameters.NodefileStart = 0.5;   // move branch-and-bound nodes to disk beyond 0.5 GB instead of exhausting RAM
        model.Parameters.MIPGap = 1e-6;   // the QUBO data are integers or exact decimals; the default 1e-4 leaves 10^-4 * OPT of slack in "OPTIMAL"
        model.Set(GRB.IntParam.PreQLinearize, QLinearize);
        int nv = bqm.NumVars;
        var v = new GRBVar[nv];
        for (int i = 0; i < nv; i++) v[i] = model.AddVar(0.0, 1.0, 0.0, GRB.BINARY, bqm.Names[i]);
        var obj = new GRBQuadExpr();
        obj.AddConstant(bqm.Offset);
        foreach (var (i, a) in bqm.Linear) obj.AddTerm(a, v[i]);
        foreach (var ((i, j), b) in bqm.Quadratic) obj.AddTerm(b, v[i], v[j]);
        model.SetObjective(obj, GRB.MINIMIZE);
        if (atLeastOneOf != null && atLeastOneOf.Length > 0)
        {
            var nonzero = new GRBLinExpr();
            foreach (var j in atLeastOneOf) if (j >= 0) nonzero.AddTerm(1.0, v[j]);
            model.AddConstr(nonzero >= 1.0, "at_least_one_open");
        }
        model.Optimize();
        sw.Stop();
        var sample = new bool[nv];
        bool hasSol = model.SolCount > 0;
        if (hasSol) for (int i = 0; i < nv; i++) sample[i] = v[i].X > 0.5;
        // Report the model's value at the ROUNDED solution, evaluated exactly. Gurobi accepts binaries within its
        // integrality tolerance (1e-5), and with coefficients of order 1e4 its floating objective can then differ from the
        // value of the rounded solution by a few units (seen on 631GapBS, upper_K5: 66065.26 reported, 66067 exact).
        double exactValue = hasSol ? bqm.Energy(sample) : double.NaN;
        return new ExactResult
        {
            Value = exactValue,
            Bound = hasSol ? Math.Min(model.ObjBound, exactValue) : model.ObjBound,
            Sample = sample,
            Status = StatusName(model.Status),
            Seconds = sw.Elapsed.TotalSeconds,
        };
    }

    public static string StatusName(int status) => status switch
    {
        GRB.Status.OPTIMAL => "OPTIMAL",
        GRB.Status.TIME_LIMIT => "TIME_LIMIT",
        GRB.Status.INFEASIBLE => "INFEASIBLE",
        GRB.Status.INTERRUPTED => "INTERRUPTED",
        _ => $"STATUS_{status}",
    };
#else
    public static bool Available => false;

    private const string Message =
        "Gurobi is not compiled in. Set GUROBI_HOME to your Gurobi installation (e.g. C:\\gurobi1200\\win64) and rebuild; see QuboUflp.csproj.";

    public static ExactResult SolveIlp(UflpInstance inst, double timeLimitSeconds = 600, bool verbose = false) =>
        throw new InvalidOperationException(Message);

    public static (double Value, double[] Y, string Status, double Seconds) SolveLp(UflpInstance inst, double timeLimitSeconds = 600) =>
        throw new InvalidOperationException(Message);

    public static (double Value, double[] V, string Status, double Seconds) SolveReducedLp(UflpInstance inst, bool[,] allowed, double timeLimitSeconds = 600, int threads = 0) =>
        throw new InvalidOperationException(Message);

    public static ExactResult SolveBqm(Bqm bqm, double timeLimitSeconds = 600, bool verbose = false, int[]? atLeastOneOf = null) =>
        throw new InvalidOperationException(Message);
#endif
}
