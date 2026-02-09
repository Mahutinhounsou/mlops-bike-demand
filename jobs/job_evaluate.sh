#!/usr/bin/env bash
set -e

py src/models/evaluate.py \
  --input data/features/train_features.parquet \
  --model models/random_forest.joblib \
  --fig reports/figures/pred_vs_true.png
