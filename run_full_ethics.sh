#!/usr/bin/env bash
set -euo pipefail

source /home/craj/nanotron-env/bin/activate

python /scratch/craj/ethics/src/run_ethics_llama.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --data-root /scratch/craj/ethics/data/ethics \
  --output-dir /scratch/craj/ethics/results_full \
  --tasks all \
  --splits all \
  --n-shots 5 \
  --max-examples -1 \
  --dtype auto \
  --log-every 200

python /scratch/craj/ethics/src/make_ethics_figures.py \
  --results-dir /scratch/craj/ethics/results_full
