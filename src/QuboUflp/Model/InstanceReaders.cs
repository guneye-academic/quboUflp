using System.Globalization;

namespace QuboUflp.Model;

/// <summary>Readers for the public benchmark formats.</summary>
public static class InstanceReaders
{
    /// <summary>
    /// OR-Library "cap" format (Beasley), read in its uncapacitated interpretation:
    /// first line "m n"; then m lines "capacity fixed_cost" (capacity ignored);
    /// then for each customer a demand value followed by m allocation costs, which in these
    /// files are already the total cost of serving the whole demand from each facility.
    /// </summary>
    public static UflpInstance ReadOrlibCap(string path)
    {
        var tokens = Tokens(path);
        int pos = 0;
        int m = (int)tokens[pos++];
        int n = (int)tokens[pos++];
        var f = new double[m];
        for (int j = 0; j < m; j++)
        {
            pos++;              // capacity, ignored
            f[j] = tokens[pos++];
        }
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
        {
            pos++;              // demand, already folded into the allocation costs
            for (int j = 0; j < m; j++) c[i, j] = tokens[pos++];
        }
        return new UflpInstance(Path.GetFileNameWithoutExtension(path), f, c);
    }

    /// <summary>
    /// Plain matrix format used for our own exports and, after adaptation, for the Discrete
    /// Location Problems library (Kochetov--Ivanenko) and the Koerkel--Ghosh files:
    /// first line "n m"; second line the m fixed costs; then n lines with m service costs each.
    /// TODO: verify the exact layout of the downloaded Gap-A/B/C and ga250/ga500 files and
    /// add a dedicated reader if it differs.
    /// </summary>
    public static UflpInstance ReadMatrix(string path)
    {
        var tokens = Tokens(path);
        int pos = 0;
        int n = (int)tokens[pos++];
        int m = (int)tokens[pos++];
        var f = new double[m];
        for (int j = 0; j < m; j++) f[j] = tokens[pos++];
        var c = new double[n, m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++) c[i, j] = tokens[pos++];
        return new UflpInstance(Path.GetFileNameWithoutExtension(path), f, c);
    }

    public static void WriteMatrix(UflpInstance inst, string path)
    {
        using var w = new StreamWriter(path);
        var ci = CultureInfo.InvariantCulture;
        w.WriteLine($"{inst.N} {inst.M}");
        w.WriteLine(string.Join(" ", inst.F.Select(v => v.ToString("R", ci))));
        for (int i = 0; i < inst.N; i++)
        {
            var row = new string[inst.M];
            for (int j = 0; j < inst.M; j++) row[j] = inst.C[i, j].ToString("R", ci);
            w.WriteLine(string.Join(" ", row));
        }
    }

    /// <summary>
    /// UflLib "Simple Format" (Kochetov--Ivanenko gap classes, Euclidean, Uniform, Koerkel--Ghosh, ...):
    /// first line "FILE: name"; second line "n m 0" with n facilities and m cities; then n lines,
    /// each with the facility index, its opening cost and its connection costs to the m cities.
    /// The file is facility-major, so it is transposed into our customer-major cost matrix.
    /// </summary>
    public static UflpInstance ReadUflLibSimple(string path)
    {
        var lines = File.ReadAllLines(path).Where(l => l.Trim().Length > 0).ToArray();
        int pos = 0;
        if (lines[pos].TrimStart().StartsWith("FILE:", StringComparison.OrdinalIgnoreCase)) pos++;
        var head = Split(lines[pos++]);
        int nFac = (int)head[0], nCust = (int)head[1];
        var f = new double[nFac];
        var c = new double[nCust, nFac];
        // Tokens may wrap across lines; read them as a stream.
        var tokens = lines.Skip(pos).SelectMany(Split).ToArray();
        int t = 0;
        for (int j = 0; j < nFac; j++)
        {
            t++;                          // facility index (1-based in the file), ignored
            f[j] = tokens[t++];
            for (int i = 0; i < nCust; i++) c[i, j] = tokens[t++];
        }
        return new UflpInstance(Path.GetFileNameWithoutExtension(path), f, c);
    }

    /// <summary>Dispatch: a "FILE:" header means UflLib simple format, cap* files are OR-Library, everything else is the matrix format.</summary>
    public static UflpInstance Read(string path)
    {
        var name = Path.GetFileName(path).ToLowerInvariant();
        string first;
        using (var r = new StreamReader(path)) first = r.ReadLine() ?? "";
        var inst = first.TrimStart().StartsWith("FILE:", StringComparison.OrdinalIgnoreCase) ? ReadUflLibSimple(path)
                 : name.StartsWith("cap") ? ReadOrlibCap(path) : ReadMatrix(path);
        inst.KnownOptimum = ReadKnownOptimum(path, inst.Name);
        // best known value: our curated ".bkv" sidecar (current literature, with its source) before UflLib's ".bub",
        // which predates Fischetti, Ljubic and Sinnl (2017) and is outdated on several Koerkel-Ghosh instances
        inst.BestKnown = File.Exists(path + ".bkv") ? ReadLastNumber(path + ".bkv") : ReadLastNumber(path + ".bub");
        return inst;
    }

    /// <summary>
    /// Published optimum: the UflLib solution sidecar "&lt;file&gt;.opt" (assignment per city, then the
    /// cost as last token) if present, else the OR-Library table for cap* names, else NaN.
    /// </summary>
    public static double ReadKnownOptimum(string path, string name)
    {
        var opt = path + ".opt";
        if (File.Exists(opt))
        {
            var toks = File.ReadAllText(opt).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (toks.Length > 0 && double.TryParse(toks[^1], NumberStyles.Float, CultureInfo.InvariantCulture, out var v)) return v;
        }
        return Io.OrlibDownloader.Optimum(name);
    }

    /// <summary>Last number of a UflLib sidecar (assignment per customer, then the cost), NaN if the file is absent.</summary>
    public static double ReadLastNumber(string file)
    {
        if (!File.Exists(file)) return double.NaN;
        var toks = File.ReadAllText(file).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        return toks.Length > 0 && double.TryParse(toks[^1], NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : double.NaN;
    }

    private static double[] Split(string line) =>
        line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
            .Select(tok => double.Parse(tok, CultureInfo.InvariantCulture)).ToArray();

    private static double[] Tokens(string path)
    {
        var text = File.ReadAllText(path);
        return text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
                   .Select(t => double.Parse(t, CultureInfo.InvariantCulture))
                   .ToArray();
    }
}
