# Manuscript

`main_v4.tex` is the manuscript submitted to Mathematical Programming Computation, with its bibliography
`references.bib` and the two data figures in `figures/`, which `python reproduce.py tables` regenerates
(`figures/lambda_scan.pdf`, `figures/qaoa_depth.pdf`). `python reproduce.py verify` compares the regenerated tables
with the tables of this file.

To compile it, add Springer's journal class `svjour3.cls` (with `svglov3.clo`) and the bibliography style `spmpsci.bst`
from Springer's LaTeX template for its journals, then run `pdflatex main_v4`, `bibtex main_v4` and `pdflatex` twice.
