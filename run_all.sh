#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2}"
mkdir -p results/logs

# Download MNIST once, before the parallel jobs.
"$PY" -c "from src.vae import mnist; mnist(True); mnist(False)"

# Figure 1 and the simulation tables.
"$PY" -m src.simulations

# Classifier used to score decoded MNIST draws.
[ -f results/classifier.pt ] || "$PY" -m src.vae

# Synthetic sweeps.
"$PY" -m src.experiments synth_sep --seeds $SEEDS
"$PY" -m src.experiments synth_n --seeds $SEEDS

# MNIST sweeps, one background job per seed.
pids=()
for s in $SEEDS; do
  (for sweep in mnist_k mnist_n mnist_beta mnist_beta_k2; do
     "$PY" -m src.experiments "$sweep" --seeds "$s"
   done) > "results/logs/mnist_seed$s.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

# Figures 2 to 7 and results/paper_numbers.md.
"$PY" -m src.figures
