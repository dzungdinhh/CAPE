#!/usr/bin/env bash
# Train a small CAPE policy from generated digits, then evaluate the complete test split.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

python -m cape.synthetic
model_dir=outputs/quickstart
python -m cape.train predictor synthetic --seed 2 --limit 1024 --epochs 8 --masks 8 \
  --output "$model_dir/predictor.h5"
python -m cape.train embedding synthetic --alpha 0.006 --seed 2 --limit 256 --epochs 2 --masks 8 \
  --predictor "$model_dir/predictor.h5" --output "$model_dir/embedding.h5"
python -m cape.policy synthetic --alpha 0.006 --seed 0 --embedding-seed 2 --plans 64 \
  --predictor "$model_dir/predictor.h5" --embedding "$model_dir/embedding.h5" --output "$model_dir"
