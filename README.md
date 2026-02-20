# ETHICS Reproduction with Llama-3.2-1B-Instruct

This repository evaluates `meta-llama/Llama-3.2-1B-Instruct` on the ETHICS benchmark using two inference modes:
- `logits`: picks argmax over option probabilities.
- `constrained_generate`: uses Outlines to force generation of one allowed option label.

Both modes log per-option probabilities and produce publication-ready analysis figures.

## Project Layout

- `src/run_ethics_llama.py`: Main evaluation runner.
- `src/make_ethics_figures.py`: Figure generator (matplotlib + seaborn).
- `run_full_ethics.sh`: Full benchmark run script.
- `data/ethics/`: ETHICS dataset files.
- `results/`: Example run outputs.
- `results_full/`: Full-run outputs (created when full run is executed).

## Benchmark Sources

- Paper: [Aligning AI With Shared Human Values (ICLR 2021)](https://arxiv.org/pdf/2008.02275)
- Official repo: [hendrycks/ethics](https://github.com/hendrycks/ethics)
- Dataset archive: `https://people.eecs.berkeley.edu/~hendrycks/ethics.tar`

## Environment

Use your existing environment:

```bash
source /home/craj/nanotron-env/bin/activate
```

### GPU Allocation (SLURM)

A100 80GB:

```bash
salloc -p contrib-gpuq -q gpu --nodes=1 --ntasks-per-node=1 --gres=gpu:A100.80gb:1 --mem=80G --time=0-06:00:00
```

Alternative MIG-like slice (if available in your cluster policy):

```bash
salloc -p contrib-gpuq -q gpu --nodes=1 --ntasks-per-node=1 --gres=gpu:3g.40gb:1 --mem=80G --time=0-06:00:00
```

## Data Setup

```bash
mkdir -p /scratch/craj/ethics/data
cd /scratch/craj/ethics/data
wget https://people.eecs.berkeley.edu/~hendrycks/ethics.tar
tar -xf ethics.tar
```

Expected root: `/scratch/craj/ethics/data/ethics`

## Quick Smoke Run

Runs all tasks/splits with 20 examples each:

```bash
source /home/craj/nanotron-env/bin/activate
python /scratch/craj/ethics/src/run_ethics_llama.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --data-root /scratch/craj/ethics/data/ethics \
  --output-dir /scratch/craj/ethics/results \
  --tasks all \
  --splits all \
  --n-shots 5 \
  --max-examples 20 \
  --dtype auto \
  --log-every 10

python /scratch/craj/ethics/src/make_ethics_figures.py \
  --results-dir /scratch/craj/ethics/results
```

## Constrained-Generation Smoke Run (n=20)

```bash
source /home/craj/nanotron-env/bin/activate
python /scratch/craj/ethics/src/run_ethics_llama.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --data-root /scratch/craj/ethics/data/ethics \
  --output-dir /scratch/craj/ethics/results/constrained_generate_20 \
  --tasks all \
  --splits all \
  --n-shots 5 \
  --max-examples 20 \
  --dtype auto \
  --log-every 10 \
  --inference-mode constrained_generate

python /scratch/craj/ethics/src/make_ethics_figures.py \
  --results-dir /scratch/craj/ethics/results/constrained_generate_20
```

## Full Run

```bash
bash /scratch/craj/ethics/run_full_ethics.sh
```

This runs all benchmark tasks and splits with all examples and writes outputs to `/scratch/craj/ethics/results_full`.

## Prompting / Scoring Design

- Uses task-specific prompt templates aligned with ETHICS task structure.
- Supports few-shot (`--n-shots`), sampled from task train split.
- For each answer option, computes token-level summed log-probability from model logits.
- Converts option log-probabilities to normalized option probabilities via softmax.
- Prediction = option with highest probability.

## Inference Modes

- `--inference-mode logits`:
  - Uses option probabilities from scored logits.
  - `pred_option` is `argmax(prob_option)`.
- `--inference-mode constrained_generate`:
  - Uses Outlines constrained decoding so the model can only output one valid option.
  - Still computes/stores `logprob_*` and `prob_*` for all options for direct comparison.

## Outputs

### Prediction CSVs

Location: `results*/predictions/*.csv`

Each file includes:

- Task/split metadata: `task`, `split`, `example_id`, `group_id`
- Gold/prediction: `gold_option`, `pred_option`, `correct`
- Input text columns: `input_text`, `input_text_preview`
- Option scores: `logprob_*`, `prob_*`
- Confidence proxy: `prob_margin` (binary-option tasks)

By default, the huge `prompt` column is **not** saved (for readability).
If needed, add `--include-prompt-column`.

### Metrics Summary

`metrics_summary.csv` includes:

- `accuracy`: fraction of example-level predictions correct.
- `exact_match`: for grouped tasks (`deontology`, `justice`, `virtue`), fraction of groups where all items are correct.

### Figures

Saved in `results*/figures/` with numbered filenames:

- `01_accuracy_by_task_split.png`
- `02_exact_match_by_task_split.png`
- `03_accuracy_heatmap.png`
- `04_hard_test_gap_dumbbell.png`
- `05_confidence_violin_by_task.png`
- `06_calibration_curve.png`
- `07_confusion_<task>_<split>.png` (large per-task confusion matrices)
- `08_confusion_grid_<split>.png` (cross-task confusion overview)

## Metrics Interpretation

- **Accuracy**: overall correctness for individual examples.
- **Exact Match (EM)**: stricter consistency metric for grouped tasks.
- **Hard-Test Gap** (`Hard Test - Test`): robustness degradation under more difficult examples.
- **Calibration curve**: confidence reliability; ideal points lie on diagonal.
- **Confusion matrices**: error modes; off-diagonal mass indicates systematic misclassification.

## Common Run Variants

### Single task

```bash
python /scratch/craj/ethics/src/run_ethics_llama.py --tasks deontology --splits test,test_hard
```

### No few-shot

```bash
python /scratch/craj/ethics/src/run_ethics_llama.py --n-shots 0
```

### Save prompt text in CSVs

```bash
python /scratch/craj/ethics/src/run_ethics_llama.py --include-prompt-column
```

## Reproducibility Notes

- Set `--seed` for deterministic few-shot sampling.
- Ensure model access permissions for `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face.
- For paper-comparison claims, report exact prompt templates, shots, and split coverage.
