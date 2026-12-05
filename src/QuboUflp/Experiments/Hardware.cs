namespace QuboUflp.Experiments;

/// <summary>
/// Hardware campaign (IBM / IQM): every step is delegated to quantum/hardware_campaign.py, so the whole campaign runs
/// from Visual Studio launch profiles. Usage:
///   QuboUflp hardware &lt;step&gt; [--python PATH] [options passed through to hardware_campaign.py]
/// Steps: angles, devices, dry, probe, plan, run, analyze, status, ..., calibration and iqm (EQE1 at LRZ: fetch the day's
/// calibration over SSH; plan, submit and analyze the whole IQM campaign) and piastq (PIAST-Q at PCSS, one part per call:
/// smoke, tiny, p1, p2) - see the docstring of hardware_campaign.py.
/// Submitting to real hardware needs --confirm in the profile; without it the 'run' step refuses.
/// </summary>
public static class Hardware
{
    public static readonly string[] Steps = { "angles", "devices", "dry", "probe", "plan", "run", "fetch", "analyze", "status", "batch", "results", "tiny", "refresh", "tinyhw", "lambdachart",
                                              "calibration", "iqm",     // EQE1 (LRZ): the day's calibration; the whole campaign in one step
                                              "piastq" };               // PIAST-Q (PCSS): one part per call (smoke, tiny, p1, p2)

    public static int Run(string[] args)
    {
        if (args.Length < 2 || !Steps.Contains(args[1]))
        {
            Console.WriteLine($"usage: QuboUflp hardware <{string.Join("|", Steps)}> [--python PATH] [options]");
            return 1;
        }
        string python = Environment.GetEnvironmentVariable("QUBOUFLP_PYTHON") ?? "python";
        var pass = new List<string> { args[1] };
        for (int i = 2; i < args.Length; i++)
        {
            if (args[i] == "--python" && i + 1 < args.Length) { python = args[++i]; continue; }
            pass.Add(args[i].Contains(' ') ? "\"" + args[i] + "\"" : args[i]);
        }
        Console.WriteLine($"[hardware] step '{args[1]}'");
        return Pipeline.RunPython(python, "quantum/hardware_campaign.py", string.Join(" ", pass.Skip(1).Prepend(args[1])));
    }
}
