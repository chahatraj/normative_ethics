#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: $0 <results_dir> <report_dir> [run_name]"
  exit 1
fi

RESULTS_DIR="$1"
REPORT_DIR="$2"
RUN_NAME="${3:-results}"

TEXROOT="$HOME/.TinyTeX/bin/x86_64-linux"
PDFLATEX="$TEXROOT/pdflatex"
PYTHON_BIN="/home/craj/nanotron-env/bin/python"

if [ ! -x "$PDFLATEX" ]; then
  echo "pdflatex not found at $PDFLATEX"
  exit 1
fi
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python not found at $PYTHON_BIN"
  exit 1
fi

mkdir -p "$REPORT_DIR"

"$PYTHON_BIN" /scratch/craj/ethics/latex_workflow/src/generate_ethics_report.py \
  --results-dir "$RESULTS_DIR" \
  --output-dir "$REPORT_DIR" \
  --run-name "$RUN_NAME"

cd "$REPORT_DIR"
"$PDFLATEX" -interaction=nonstopmode -halt-on-error main.tex >/tmp/ethics_latex_build.log 2>&1
"$PDFLATEX" -interaction=nonstopmode -halt-on-error main.tex >/tmp/ethics_latex_build.log 2>&1

rm -f main.aux main.log main.out main.toc main.fls main.fdb_latexmk

echo "Built PDF: $REPORT_DIR/main.pdf"
