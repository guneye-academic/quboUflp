"""Compare the numbers of the regenerated tables (data/tables/*.tex) with the tables of the manuscript.

    python scripts/verify_tables.py [--tex tex/main_v4.tex]

For every table the manuscript and the script both produce, the numbers in the table body (between \\midrule and
\\bottomrule) are read in order and compared; a table passes when the two sequences are identical. Table text such as
instance names and bold markers is ignored, so only the numbers count.
"""
import argparse, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# generated file -> label of the manuscript table
MAP = {"tab-size-rq1.tex": "tab:size-rq1", "tab-size-reduction.tex": "tab:size-reduction", "tab-gap.tex": "tab:gap",
       "tab-prob.tex": "tab:prob", "tab-pathways.tex": "tab:pathways", "tab-reduction-effect.tex": "tab:reduction-effect",
       "tab-weights.tex": "tab:weights", "tab-tiny-resources.tex": "tab:tiny-resources",
       "tab-tiny-quality.tex": "tab:tiny-quality", "tab-hw-resources.tex": "tab:hw-resources", "tab-hw.tex": "tab:ibm",
       "tab-hw-gaps.tex": "tab:hw-gaps"}
NUM = re.compile(r"(?<![A-Za-z{_])[-+]?\d[\d{},]*\.?\d*")


def body(tex):
    """Rows between the first \\midrule and the last \\bottomrule (the whole text if there are none)."""
    a, b = tex.find(r"\midrule"), tex.rfind(r"\bottomrule")
    return tex[a + len(r"\midrule"):b] if a >= 0 and b > a else tex


def numbers(tex):
    tex = re.sub(r"%.*", "", tex)                                        # comments
    tex = re.sub(r"\\(cmidrule|multicolumn|multirow|addlinespace|hspace|setlength)(\([^)]*\))?(\{[^}]*\})*", " ", tex)
    tex = re.sub(r"m\{=\}\d+|m=\d+|s\d{4}|n\d+_m\d+|tiny[A-H]|cap\d+|p=\d", " ", tex)   # identifiers, not results
    out = []
    for t in NUM.findall(tex):
        t = t.replace("{,}", "").replace(",", "").replace("{", "").replace("}", "")
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


def manuscript_table(src, label):
    i = src.find(r"\label{" + label + "}")
    if i < 0:
        return None
    a = src.rfind(r"\begin{table", 0, i)
    b = src.find(r"\end{table", i)
    return src[a:b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=os.path.join(ROOT, "tex", "main_v4.tex"))
    a = ap.parse_args()
    src = open(a.tex, encoding="utf-8").read()
    ok = bad = 0
    for fname, label in MAP.items():
        path = os.path.join(ROOT, "data", "tables", fname)
        ms = manuscript_table(src, label)
        if not os.path.exists(path) or ms is None:
            print(f"  skip  {label:22s} ({'no generated file' if not os.path.exists(path) else 'not in manuscript'})")
            continue
        x, y = numbers(body(open(path, encoding="utf-8").read())), numbers(body(ms))
        if x == y:
            ok += 1; print(f"  OK    {label:22s} {len(x)} numbers")
        else:
            bad += 1
            k = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            print(f"  DIFF  {label:22s} generated {len(x)} / manuscript {len(y)} numbers; first difference at #{k}: "
                  f"{x[k] if k < len(x) else '-'} vs {y[k] if k < len(y) else '-'}")
    print(f"[verify] {ok} tables identical, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
