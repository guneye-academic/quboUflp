using System.Globalization;

namespace QuboUflp.Io;

/// <summary>
/// Downloads the OR-Library uncapacitated warehouse location files (Beasley) into
/// data/raw/orlib and writes data/optima.csv with the published optimal values, so that the
/// benchmark step is reproducible from the command line.
/// </summary>
public static class OrlibDownloader
{
    private const string BaseUrl = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/";

    public static readonly string[] Files =
    {
        "cap71", "cap72", "cap73", "cap74",
        "cap101", "cap102", "cap103", "cap104",
        "cap131", "cap132", "cap133", "cap134",
    };

    /// <summary>Optimal values of the uncapacitated reading (OR-Library file uncapopt).</summary>
    public static readonly (string Name, double Optimum)[] KnownOptima =
    {
        ("cap71", 932615.75), ("cap72", 977799.40), ("cap73", 1010641.45), ("cap74", 1034976.98),
        ("cap101", 796648.44), ("cap102", 854704.20), ("cap103", 893782.11), ("cap104", 928941.75),
        ("cap131", 793439.56), ("cap132", 851495.33), ("cap133", 893076.71), ("cap134", 928941.75),
    };

    public static async Task<int> RunAsync(string targetDir)
    {
        Directory.CreateDirectory(targetDir);
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(60) };
        int ok = 0, failed = 0;
        foreach (var name in Files)
        {
            var path = Path.Combine(targetDir, name + ".txt");
            if (File.Exists(path)) { Console.WriteLine($"[fetch] {name}: already present"); ok++; continue; }
            try
            {
                var text = await http.GetStringAsync(BaseUrl + name + ".txt");
                await File.WriteAllTextAsync(path, text);
                Console.WriteLine($"[fetch] {name}: {text.Length} bytes");
                ok++;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[fetch] {name}: FAILED ({ex.Message}); download it manually from {BaseUrl}{name}.txt");
                failed++;
            }
        }
        var optPath = Path.Combine(RepoPaths.Data, "optima.csv");
        using (var csv = new CsvWriter(optPath, "instance", "optimum", "source"))
            foreach (var (n, opt) in KnownOptima) csv.Row(n, opt, "OR-Library uncapopt");
        Console.WriteLine($"[fetch] {ok} files ready in {targetDir}, {failed} failed; optima written to {optPath}");
        return failed == 0 ? 0 : 1;
    }

    /// <summary>
    /// UflLib (mirror at RWTH Aachen) packages in the simple format: the three Kochetov--Ivanenko
    /// large-duality-gap classes, plus the Euclidean and Uniform families, all 100 x 100.
    /// Each .tgz is extracted into data/raw/ufllib/&lt;class&gt;/.
    /// </summary>
    public static readonly (string Name, string Url)[] UflLibPackages =
    {
        ("CLSA", "https://algo.rwth-aachen.de/ufllib/data/CLSA.tgz"),
        ("CLSB", "https://algo.rwth-aachen.de/ufllib/data/CLSB.tgz"),
        ("CLSC", "https://algo.rwth-aachen.de/ufllib/data/CLSC.tgz"),
        ("Euklid", "https://algo.rwth-aachen.de/ufllib/data/Euklid.tgz"),
        ("Uniform", "https://algo.rwth-aachen.de/ufllib/data/Uniform.tgz"),
    };

    /// <summary>Download and extract the UflLib packages; files that are already present are kept.</summary>
    public static async Task<int> FetchUflLibAsync(string targetDir)
    {
        Directory.CreateDirectory(targetDir);
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(120) };
        int ok = 0, failed = 0;
        foreach (var (name, url) in UflLibPackages)
        {
            var dir = Path.Combine(targetDir, name);
            if (Directory.Exists(dir) && Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).Any())
            {
                Console.WriteLine($"[fetch] ufllib/{name}: already present"); ok++; continue;
            }
            try
            {
                var bytes = await http.GetByteArrayAsync(url);
                Directory.CreateDirectory(dir);
                using var ms = new MemoryStream(bytes);
                using var gz = new System.IO.Compression.GZipStream(ms, System.IO.Compression.CompressionMode.Decompress);
                System.Formats.Tar.TarFile.ExtractToDirectory(gz, dir, overwriteFiles: true);
                int count = Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).Count();
                Console.WriteLine($"[fetch] ufllib/{name}: {bytes.Length} bytes, {count} files extracted");
                ok++;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[fetch] ufllib/{name}: FAILED ({ex.Message}); download {url} and extract it into {dir}");
                failed++;
            }
        }
        Console.WriteLine($"[fetch] UflLib: {ok} packages ready in {targetDir}, {failed} failed. Koerkel-Ghosh (.tbz2, 17 MB) must be extracted by hand from https://algo.rwth-aachen.de/ufllib/");
        return failed == 0 ? 0 : 1;
    }

    /// <summary>Published optimum for an instance name, or NaN if unknown.</summary>
    public static double Optimum(string instanceName)
    {
        foreach (var (n, opt) in KnownOptima)
            if (string.Equals(n, instanceName, StringComparison.OrdinalIgnoreCase)) return opt;
        return double.NaN;
    }
}
