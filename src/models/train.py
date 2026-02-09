import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))



def main(input_path: str, model_path: str, metrics_path: str) -> None:
    in_path = Path(input_path)
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path).sort_values("datetime")

    target = "count"
    # Colonnes à exclure (fuite de données + non explicatives)
    drop_cols = [
    "datetime",
    target,
    "casual",
    "registered"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[target]
    print("✅ df colonnes:", df.columns.tolist())
    print("✅ drop_cols:", drop_cols)
    print("✅ X colonnes:", X.columns.tolist())
    print("✅ Colonnes interdites encore dans X ?",
      [c for c in ["casual", "registered", "count", "datetime"] if c in X.columns])


    # Split temporel (pas de shuffle)
    n = len(df)
    split = int(n * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Baseline : prédire avec lag_24 (très fort en hourly)
    if "lag_24" in X_test.columns:
        y_pred_baseline = X_test["lag_24"].values
        baseline_mae = mean_absolute_error(y_test, y_pred_baseline)
        baseline_rmse = rmse(y_test, y_pred_baseline)
    else:
        baseline_mae, baseline_rmse = None, None

    # Modèle ML
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    model_mae = mean_absolute_error(y_test, y_pred)
    model_rmse = rmse(y_test, y_pred)

    joblib.dump(model, model_path)

    metrics = {
        "n_rows": n,
        "n_features": X.shape[1],
        "split_ratio_train": 0.8,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
    }

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"✅ Saved model to: {model_path}")
    print(f"✅ Saved metrics to: {metrics_path}")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/features/train_features.parquet")
    parser.add_argument("--model_out", default="models/random_forest.joblib")
    parser.add_argument("--metrics_out", default="reports/results/metrics.json")
    args = parser.parse_args()

    main(args.input, args.model_out, args.metrics_out)
