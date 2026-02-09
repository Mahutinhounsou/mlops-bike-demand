#!/usr/bin/env bash
set -e

py src/models/train.py \
  --input data/features/train_features.parquet \
  --model_out models/random_forest.joblib \
  --metrics_out reports/results/metrics.json
