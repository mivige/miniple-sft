# Track E team report (course template)

Built on the course's `fds_project_report_template` (CVPR 2026 author kit): `cvpr.sty`, `ieeenat_fullname.bst`
and the layout of `main.tex` are unchanged. Limit: 2 pages plus references; the appendix (`sec/4_appendix.tex`)
comes after the references.

| File | Content |
|---|---|
| `sec/0_abstract.tex` | Abstract, with the track |
| `sec/1_intro.tex` | Question and objectives |
| `sec/2_approaches.tex` | Template, data, trainer, pilots, arms, evaluation |
| `sec/3_results.tex` | Results, failure cases, cost, limitations |
| `sec/4_appendix.tex` | Per-prompt human scores, training curves |
| `main.bib` | References |
| `figures/` | Copies of `docs/figures/sft/prereg_by_category_compact.pdf` (Fig. 1, in the text) and `{prereg_overview,prereg_per_prompt,finals}.png` (appendix); `prereg_by_category.png` is the earlier, unused version |

Sources of the numbers: `docs/REPORT_P1_data.md`, `docs/REPORT_P2_training.md`, `docs/REPORT_P3_evaluation.md`,
`docs/SFT_LEDGER.md`, `docs/P3_decisions.md`.

Build, from this folder (or upload the folder to Overleaf):

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`\TODO{...}` marks text still to be filled in; it prints in red. Before submission, uncomment the two lines in
`preamble.tex` that disable it, and check that no TODO is left.
