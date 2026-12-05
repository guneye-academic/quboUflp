using QuboUflp.Model;

namespace QuboUflp.Qubo;

/// <summary>
/// Generic quadratization of the assignment-free polynomial by Rosenberg's pairwise substitution (H-Q-Ros), the
/// baseline for the structured chain quadratization of <see cref="ChainModel"/> (H-Q-Chain).
///
/// Input is the same polynomial as for the chain model (<see cref="PolynomialModel.Build"/>), written in the
/// closed-facility variables z_j = 1 - y_j: an offset, linear terms -f_j z_j, and monomials with nonnegative
/// coefficients. The reduction is the greedy one of dimod's make_quadratic: as long as some monomial has degree
/// at least three, the pair of nodes that occurs in the most such monomials is replaced in all of them by a new
/// variable w, and the two-sided gadget M_w (ab - 2aw - 2bw + 3w) is added, which is zero iff w = ab and at
/// least 1 otherwise. Ties are broken by the smallest pair, so the construction is deterministic.
///
/// Weight. M_w = penaltyScale * (sum of the coefficients of the monomials whose reduction used w, directly or
/// through a later substitution). This is sufficient for exactness: for a fixed y, a "false one" (w = 1, ab = 0)
/// only raises the energy because every coefficient is nonnegative, and a monomial can only lose its value
/// (product of its z equal to 1, reduced product 0) if one of its gadgets is in the state (1,1,0), which costs
/// that gadget M_w, and M_w covers every monomial the gadget serves. Hence min over the auxiliaries equals F(y),
/// as for the chain model (Theorem 3.7 of the paper).
/// </summary>
public sealed class RosenbergModel
{
    public UflpInstance Instance { get; }
    public Bqm Bqm { get; }
    /// <summary>YVar[j] is the facility variable of j, or -1 if j appears in no list (fixed closed).</summary>
    public int[] YVar { get; }
    /// <summary>Substitutions in creation order: nodes A and B (node &lt; m: z of facility node; otherwise auxiliary
    /// node - m), the auxiliary's variable, and its weight M_w.</summary>
    public IReadOnlyList<(int A, int B, int Var, double Weight)> Substitutions { get; }

    private RosenbergModel(UflpInstance inst, Bqm bqm, int[] y, List<(int, int, int, double)> subs)
    {
        Instance = inst; Bqm = bqm; YVar = y; Substitutions = subs;
    }

    public int AuxiliaryCount => Substitutions.Count;

    /// <summary>
    /// Work estimate sum_t d_t^2 over the monomials of degree >= 3 of the polynomial the model would start from.
    /// The greedy reduction tracks pairs of nodes, and their number grows with this sum: about 2e6 on ORLIB 50x50
    /// (built in seconds), 1e9 on the dense Koerkel--Ghosh 250x250 instances (out of memory). The pipeline skips
    /// H-Q-Ros above <see cref="MaxPairWork"/>, as it skips the assignment QUBO above its size limit.
    /// </summary>
    public static double PairWork(UflpInstance inst, int[][] lists, bool upper)
    {
        double work = 0;
        foreach (var (coef, facs) in PolynomialModel.Build(inst, lists, upper).Monomials)
            if (coef != 0 && facs.Length >= 3) work += (double)facs.Length * facs.Length;
        return work;
    }

    /// <summary>Largest <see cref="PairWork"/> for which H-Q-Ros is built (command-line option --ros-max-work). The default
    /// admits the Koerkel--Ghosh instances with 250 facilities (about 1.1e9) since the heap is compacted, and keeps those
    /// with 500 facilities (about 1.8e10, hours per build) out of capacity. Without compaction (compact: false) the limit
    /// was 1e8: the heap ran out of memory on the 250-facility instances.</summary>
    public static double MaxPairWork { get; set; } = 5e9;

    /// <param name="lists">Per-customer sorted facility lists (the full lists for H-Q-Ros).</param>
    /// <param name="upper">Upper-type coefficients, as in <see cref="ChainModel.Build"/>.</param>
    /// <param name="zeroExclusion">Weight on the all-closed monomial; 0 to omit.</param>
    /// <param name="penaltyScale">Factor on every M_w (1 = the sufficient weight; for sensitivity runs).</param>
    /// <param name="compact">Compact the lazy heap when it holds more than twice as many entries as there are live pairs.
    /// The model is the same either way (command ros-equiv checks this); without compaction the heap gains an entry at
    /// every count increment, about 1e9 on the Koerkel--Ghosh instances with 250 facilities, and runs out of memory.</param>
    public static RosenbergModel Build(UflpInstance inst, int[][] lists, bool upper, double zeroExclusion = 0, double penaltyScale = 1.0,
                                       bool compact = true)
    {
        int m = inst.M;
        var poly = PolynomialModel.Build(inst, lists, upper, zeroExclusion);
        var bqm = new Bqm();
        var active = new bool[m];
        foreach (var l in lists) foreach (var j in l) active[j] = true;
        var y = Enumerable.Repeat(-1, m).ToArray();
        for (int j = 0; j < m; j++) if (active[j]) y[j] = bqm.AddVar($"y{j}");

        // Offset and linear part, identical to the chain model: F = offset - sum_j f_j z_j + monomials.
        bqm.Offset += poly.Offset;
        for (int j = 0; j < m; j++)
            if (poly.LinearZ[j] != 0)
            {
                if (y[j] >= 0) bqm.AddTerm(Literal.Not(y[j]), poly.LinearZ[j]);
                else bqm.Offset += poly.LinearZ[j];   // z_j = 1 for a facility fixed closed
            }

        // Monomials as sets of nodes (facility node j = z_j). Zero coefficients were dropped by the builder.
        var terms = new List<Term>();
        foreach (var (coef, facs) in poly.Monomials)
        {
            if (coef == 0) continue;
            terms.Add(new Term(coef, new List<int>(facs)));
        }

        // Pair counts over monomials of degree >= 3. The initial counts are built first and each distinct pair is
        // queued once; afterwards a pair is (re)queued only when its count rises. A lazy max-heap picks the next pair:
        // an entry whose stored count is no longer current is skipped or re-queued with the current count.
        var count = new Dictionary<(int, int), int>();
        var heap = new PriorityQueue<(int, int), (int, int, int)>();   // priority (-count, a, b): most frequent, then smallest
        static (int, int) Key(int a, int b) => a < b ? (a, b) : (b, a);
        void Add(int a, int b, int d, bool queue)
        {
            var k = Key(a, b);
            int c = count.GetValueOrDefault(k) + d;
            if (c <= 0) count.Remove(k); else count[k] = c;
            if (queue && d > 0) heap.Enqueue(k, (-c, k.Item1, k.Item2));
        }
        // termsOf[node] = the monomials of degree >= 3 that contain the node
        var termsOf = new Dictionary<int, HashSet<int>>();
        void Index(int t, int node) { if (!termsOf.TryGetValue(node, out var s)) termsOf[node] = s = new HashSet<int>(); s.Add(t); }
        for (int t = 0; t < terms.Count; t++)
        {
            var nodes = terms[t].Nodes;
            if (nodes.Count < 3) continue;
            for (int p = 0; p < nodes.Count; p++)
            {
                Index(t, nodes[p]);
                for (int q = p + 1; q < nodes.Count; q++) Add(nodes[p], nodes[q], 1, queue: false);
            }
        }
        foreach (var (k, c) in count) heap.Enqueue(k, (-c, k.Item1, k.Item2));

        var subs = new List<(int, int, int, double)>();
        int nextNode = m;
        while (true)
        {
            // Compaction: rebuild the heap with one entry per live pair at its current count. The selection (largest
            // current count, ties by the smallest pair) does not change, so neither does the model.
            if (compact && heap.Count > 2 * count.Count + 1_000_000)
            {
                heap.Clear();
                foreach (var (kk, cc) in count) heap.Enqueue(kk, (-cc, kk.Item1, kk.Item2));
            }
            if (!heap.TryDequeue(out var pair, out var prio)) break;
            var (a, b) = pair;
            int c = count.GetValueOrDefault(pair);
            if (c <= 0) continue;                                              // pair no longer occurs
            if (-prio.Item1 != c) { heap.Enqueue(pair, (-c, a, b)); continue; }  // stale entry: re-queue at its current count

            int w = nextNode++;
            int wVar = bqm.AddVar($"r{w - m}");
            var sa = termsOf[a]; var sb = termsOf[b];             // walk the smaller of the two sets
            var affected = sa.Count <= sb.Count ? sa.Where(sb.Contains).ToList() : sb.Where(sa.Contains).ToList();
            foreach (int t in affected)
            {
                var nodes = terms[t].Nodes;
                // Only the pairs that contain a or b change: they go, and the pairs with the new w come
                // (if the monomial still has degree >= 3); the pairs among the other nodes are untouched.
                Add(a, b, -1, queue: false);
                foreach (int x in nodes) if (x != a && x != b) { Add(a, x, -1, false); Add(b, x, -1, false); }
                termsOf[a].Remove(t); termsOf[b].Remove(t);
                nodes.Remove(a); nodes.Remove(b); nodes.Add(w);
                terms[t].Uses.Add(w);
                if (nodes.Count >= 3)
                {
                    Index(t, w);
                    foreach (int x in nodes) if (x != w) Add(w, x, 1, queue: true);
                }
                else
                    foreach (int x in nodes) if (x != w && termsOf.TryGetValue(x, out var sx)) sx.Remove(t);   // now quadratic: no longer counted
            }
            subs.Add((a, b, wVar, 0.0));
        }

        // Weights: M_w = scale * sum of the coefficients of the monomials that used w (directly or transitively;
        // Uses holds every auxiliary that ever stood in the monomial, which includes the transitive ones).
        var weight = new double[subs.Count];
        foreach (var t in terms) foreach (int w in t.Uses) weight[w - m] += t.Coef;
        Literal Lit(int node) => node < m ? Literal.Not(y[node]) : Literal.Of(subs[node - m].Item3);
        for (int s = 0; s < subs.Count; s++)
        {
            var (a, b, v, _) = subs[s];
            double M = penaltyScale * weight[s];
            subs[s] = (a, b, v, M);
            // M (ab - 2aw - 2bw + 3w)
            bqm.AddTerm(Lit(a), Lit(b), M);
            bqm.AddTerm(Lit(a), Literal.Of(v), -2 * M);
            bqm.AddTerm(Lit(b), Literal.Of(v), -2 * M);
            bqm.AddTerm(Literal.Of(v), 3 * M);
        }
        // The reduced monomials, now of degree 1 or 2.
        foreach (var t in terms)
        {
            var nodes = t.Nodes;
            if (nodes.Count == 1) bqm.AddTerm(Lit(nodes[0]), t.Coef);
            else if (nodes.Count == 2) bqm.AddTerm(Lit(nodes[0]), Lit(nodes[1]), t.Coef);
            else throw new InvalidOperationException("Rosenberg reduction left a monomial of degree >= 3");
        }
        return new RosenbergModel(inst, bqm, y, subs);
    }

    private sealed class Term
    {
        public double Coef { get; }
        public List<int> Nodes { get; }
        public List<int> Uses { get; } = new();
        public Term(double coef, List<int> nodes) { Coef = coef; Nodes = nodes; }
    }

    /// <summary>Open set from a sample (facility bits only). Null if all facilities are closed.</summary>
    public bool[]? Decode(bool[] sample)
    {
        var open = new bool[Instance.M];
        bool any = false;
        for (int j = 0; j < Instance.M; j++) { open[j] = YVar[j] >= 0 && sample[YVar[j]]; any |= open[j]; }
        return any ? open : null;
    }

    /// <summary>The point (y, w*(y)) with every auxiliary equal to the product it replaces.</summary>
    public bool[] Embed(bool[] open)
    {
        int m = Instance.M;
        var s = new bool[Bqm.NumVars];
        for (int j = 0; j < m; j++) if (YVar[j] >= 0) s[YVar[j]] = open[j];
        bool Val(int node) => node < m ? !open[node] : s[Substitutions[node - m].Var];
        foreach (var (a, b, v, _) in Substitutions) s[v] = Val(a) && Val(b);
        return s;
    }

    /// <summary>Value of the underlying polynomial at y: the model energy at (y, w*(y)).</summary>
    public double ValueAt(bool[] open)
    {
        double extra = 0;
        for (int j = 0; j < Instance.M; j++) if (YVar[j] < 0 && open[j]) extra += Instance.F[j];
        return Bqm.Energy(Embed(open)) + extra;
    }

    /// <summary>Size and build time of H-Q-Ros next to H-Q-Chain on the given instances (full lists).</summary>
    public static void Compare(IEnumerable<UflpInstance> instances)
    {
        Console.WriteLine("instance          n    m | chain: vars  aux  couplings  maxcoef  | ros: vars  aux  couplings  maxcoef   build_s | F(y)=E(y,w*) on 200 random y");
        var rng = new Random(7);
        foreach (var inst in instances)
        {
            var lists = Lists.Full(inst);
            var ch = ChainModel.Build(inst, lists, upper: false);
            double work = PairWork(inst, lists, upper: false);
            if (work > MaxPairWork) { Console.WriteLine($"{inst.Name,-16}{inst.N,4} {inst.M,4} | skipped: pair work {work:G3} > {MaxPairWork:G1}"); continue; }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var ro = Build(inst, lists, upper: false);
            double secs = sw.Elapsed.TotalSeconds;
            int bad = 0;
            for (int r = 0; r < 200; r++)
            {
                var open = new bool[inst.M];
                for (int j = 0; j < inst.M; j++) open[j] = rng.NextDouble() < 0.3;
                if (!open.Any(o => o)) open[rng.Next(inst.M)] = true;
                double f = inst.Evaluate(open);
                if (Math.Abs(ro.ValueAt(open) - f) > 1e-6 * (1 + Math.Abs(f)) || Math.Abs(ch.ValueAt(open) - f) > 1e-6 * (1 + Math.Abs(f))) bad++;
            }
            Console.WriteLine($"{inst.Name,-16}{inst.N,4} {inst.M,4} | {ch.Bqm.NumVars,10} {ch.AuxiliaryCount,5} {ch.Bqm.NumCouplings,10} {ch.Bqm.MaxAbsCoefficient(),9:G4} | {ro.Bqm.NumVars,9} {ro.AuxiliaryCount,5} {ro.Bqm.NumCouplings,10} {ro.Bqm.MaxAbsCoefficient(),9:G4} {secs,9:F2} | {(bad == 0 ? "ok" : bad + " mismatches")}");
        }
    }

    /// <summary>
    /// Brute-force check on random small instances: for every open set y, the minimum of the model energy over all
    /// auxiliary assignments equals F(y) (which makes the model exact), and the energy at (y, w*(y)) equals F(y).
    /// Returns the number of failures.
    /// </summary>
    public static int SelfTest(int instances = 200, int seed = 1)
    {
        var rng = new Random(seed);
        int failures = 0, checkedSets = 0;
        for (int r = 0; r < instances; r++)
        {
            int n = rng.Next(1, 6), m = rng.Next(2, 7);
            var f = new double[m];
            var c = new double[n, m];
            for (int j = 0; j < m; j++) f[j] = rng.Next(0, 20);
            for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) c[i, j] = rng.Next(0, 30);
            var inst = new UflpInstance($"ros{r}", f, c);
            var model = Build(inst, Lists.Full(inst), upper: false);
            int aux = model.AuxiliaryCount;
            if (aux > 14) continue;   // keep the enumeration small
            for (int mask = 1; mask < 1 << m; mask++)
            {
                var open = new bool[m];
                for (int j = 0; j < m; j++) open[j] = (mask >> j & 1) == 1;
                double trueCost = inst.Evaluate(open);
                double atStar = model.ValueAt(open);
                // minimum over the auxiliaries
                var s = model.Embed(open);
                double best = double.PositiveInfinity;
                for (int am = 0; am < 1 << aux; am++)
                {
                    for (int t = 0; t < aux; t++) s[model.Substitutions[t].Var] = (am >> t & 1) == 1;
                    best = Math.Min(best, model.Bqm.Energy(s));
                }
                checkedSets++;
                if (Math.Abs(atStar - trueCost) > 1e-9 || Math.Abs(best - trueCost) > 1e-9)
                {
                    failures++;
                    if (failures <= 5) Console.WriteLine($"[ros-check] {inst.Name} n={n} m={m} y={mask}: F={trueCost} at w*={atStar} min over w={best}");
                }
            }
        }
        Console.WriteLine($"[ros-check] {checkedSets} open sets checked on random instances, {failures} failures");
        return failures;
    }
}
