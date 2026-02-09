#!/usr/bin/env bash
set -e

py src/features/build.py \
  --input data/processed/train.parquet \
  --output data/features/train_features.parquet
