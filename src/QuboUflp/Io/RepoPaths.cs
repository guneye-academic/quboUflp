namespace QuboUflp.Io;

/// <summary>
/// Resolves the repository root by walking up from the executable (or the current
/// directory) until the marker file <c>.QuboUflp-root</c> is found, so that results land in
/// <c>data/</c> whether the program runs from Visual Studio, <c>dotnet run</c>, or a published binary.
/// </summary>
public static class RepoPaths
{
    public const string Marker = ".QuboUflp-root";

    private static string? _root;

    public static string Root
    {
        get
        {
            if (_root != null) return _root;
            foreach (var start in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
            {
                var dir = new DirectoryInfo(start);
                while (dir != null)
                {
                    if (File.Exists(Path.Combine(dir.FullName, Marker)))
                    {
                        _root = dir.FullName;
                        return _root;
                    }
                    dir = dir.Parent;
                }
            }
            // Fallback: current directory, so the program still runs when copied elsewhere.
            _root = Directory.GetCurrentDirectory();
            return _root;
        }
    }

    public static string Data => Ensure(Path.Combine(Root, "data"));
    public static string Figures => Ensure(Path.Combine(Root, "figures"));
    public static string RawInstances => Ensure(Path.Combine(Root, "data", "raw"));

    private static string Ensure(string path)
    {
        Directory.CreateDirectory(path);
        return path;
    }
}
