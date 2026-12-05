using System.Globalization;
using System.Text;

namespace QuboUflp.Io;

/// <summary>Minimal invariant-culture CSV writer: header once, then rows of objects.</summary>
public sealed class CsvWriter : IDisposable
{
    private readonly StreamWriter _writer;
    private readonly int _columns;

    public string Path { get; }

    public CsvWriter(string path, params string[] header)
    {
        Path = path;
        _columns = header.Length;
        _writer = new StreamWriter(path, false, new UTF8Encoding(false));
        _writer.WriteLine(string.Join(",", header.Select(Escape)));
    }

    public void Row(params object?[] values)
    {
        if (values.Length != _columns)
            throw new ArgumentException($"Expected {_columns} values, got {values.Length}.");
        _writer.WriteLine(string.Join(",", values.Select(Format)));
    }

    public void Flush() => _writer.Flush();

    public void Dispose() => _writer.Dispose();

    private static string Format(object? v) => v switch
    {
        null => "",
        double d => d.ToString("R", CultureInfo.InvariantCulture),
        float f => f.ToString("R", CultureInfo.InvariantCulture),
        int i => i.ToString(CultureInfo.InvariantCulture),
        long l => l.ToString(CultureInfo.InvariantCulture),
        bool b => b ? "true" : "false",
        _ => Escape(v.ToString() ?? ""),
    };

    private static string Escape(string s) =>
        s.Contains(',') || s.Contains('"') || s.Contains('\n') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
}
