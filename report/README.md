# Track E team report (course template)

Built on the course's `fds_project_report_template` (CVPR 2026 author kit): `cvpr.sty`, `ieeenat_fullname.bst`
and the layout of `main.tex` are unchanged. Limit: 2 pages plus references, no appendix; the additional figures
are in the [repository README](../README.md#figures).

| File | Content |
|---|---|
| `sec/0_abstract.tex` | Abstract, with the track |
| `sec/1_intro.tex` | Question and objectives |
| `sec/2_approaches.tex` | Template, data, trainer, pilots, arms, evaluation |
| `sec/3_results.tex` | Results, failure cases, cost, limitations |
| `main.bib` | References |
| `figures/` | `prereg_by_category_compact.pdf` (Fig. 1) is the only figure in the report. The PNGs are copies of `docs/figures/sft/` from the earlier draft with an appendix, kept for reference |

Sources of the numbers: `docs/REPORT_P1_data.md`, `docs/REPORT_P2_training.md`, `docs/REPORT_P3_evaluation.md`,
`docs/SFT_LEDGER.md`, `docs/P3_decisions.md`.

Build, from this folder (or upload the folder to Overleaf):

```bash
latexmk -pdf main.tex
# or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```
