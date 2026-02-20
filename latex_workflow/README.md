# LaTeX Reporting Workflow

This folder contains a standalone LaTeX pipeline to convert ETHICS experiment outputs into a PDF report.

## Structure

- `src/generate_ethics_report.py`: Builds `main.tex` from a results directory.
- `build_report.sh`: Generates TeX and compiles PDF with TinyTeX `pdflatex`.
- `reports/results/`: Compiled report for `/scratch/craj/ethics/results`.
- `reports/results_full/`: Reserved target for `/scratch/craj/ethics/results_full`.

## One-time dependency setup

TinyTeX is installed in user-space at:

- `~/.TinyTeX`

If needed, install missing packages with:

```bash
~/.TinyTeX/bin/x86_64-linux/tlmgr install <package>
```

## Build report for `results`

```bash
/scratch/craj/ethics/latex_workflow/build_report.sh \
  /scratch/craj/ethics/results \
  /scratch/craj/ethics/latex_workflow/reports/results \
  results
```

Output PDF:

- `/scratch/craj/ethics/latex_workflow/reports/results/main.pdf`

## Build report for `results` with method comparison

This compares the baseline folder against a second run folder (e.g., constrained generation):

```bash
/scratch/craj/ethics/latex_workflow/build_report.sh \
  /scratch/craj/ethics/results \
  /scratch/craj/ethics/latex_workflow/reports/results \
  results \
  /scratch/craj/ethics/results/constrained_generate_20 \
  "Constrained Generation (Outlines, n=20)"
```

## Build report for `results_full` (when ready)

```bash
/scratch/craj/ethics/latex_workflow/build_report.sh \
  /scratch/craj/ethics/results_full \
  /scratch/craj/ethics/latex_workflow/reports/results_full \
  results_full
```

## Report contents

- Experiment overview and protocol.
- Prompt/options/response worked example.
- Metrics definitions and interpretation.
- Result tables from `metrics_summary.csv`.
- Embedded figures from `figures/` and interpretation notes.
- Optional method-comparison table when `compare_results_dir` is supplied.
