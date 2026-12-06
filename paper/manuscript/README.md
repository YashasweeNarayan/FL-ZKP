# JANUS-FL manuscript (Springer Nature, sn-jnl)

Build: `latexmk -pdf main.tex` (pdflatex + bibtex). Output: `main.pdf`.

- `main.tex` — front matter, abstract, declarations; inputs the sections
- `sections/` — 01_introduction … 10_conclusion, appendix
- `tables/`, `algorithms/`, `figures/` (TikZ `.tex` diagrams and data figures)
- `scripts/make_figures.py` — redraws every data figure from `results/` (`python3 paper/manuscript/scripts/make_figures.py`)
- `references.bib` — manuscript copy of `paper/references.bib` (arXiv notes added; publisher dropped where no address, to avoid "???" in sn-mathphys-num)
- `supervisor_review/` — missing information, technical review, unresolved issues, checklist, figure inventory, revision summary

Red bracketed text in the PDF (`\ph{...}`) marks information the authors must supply or data still to be produced.
