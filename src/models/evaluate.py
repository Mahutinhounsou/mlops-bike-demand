import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd


def main(input_path: str, model_path: str, fig_path: str) -> None:
    df = pd.read_parquet(input_path).sort_values("datetime")

    target = "count"
    X = df.drop(columns=[c for c in ["datetime", target] if c in df.columns])
    y = df[target]

    n = len(df)
    split = int(n * 0.8)
    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 4))
    plt.plot(y_test.values[:200], label="y_true")
    plt.plot(y_pred[:200], label="y_pred")
    plt.title("Bike demand prediction (first 200 test points)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    print(f"✅ Saved evaluation figure to {fig_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/features/train_features.parquet")
    parser.add_argument("--model", default="models/random_forest.joblib")
    parser.add_argument("--fig", default="reports/figures/pred_vs_true.png")
    args = parser.parse_args()

    main(args.input, args.model, args.fig)
