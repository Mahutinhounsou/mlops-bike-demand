import argparse
from pathlib import Path
import pandas as pd


def main(input_path: str, output_path: str) -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path).sort_values("datetime").reset_index(drop=True)

    # --- Features calendaires (capturent la saisonnalité)
    dt = df["datetime"]
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek  # 0=lundi
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # --- Lags (historique de la cible)
    # très important en hourly : t-1 et t-24
    df["lag_1"] = df["count"].shift(1)
    df["lag_24"] = df["count"].shift(24)

    # --- Rolling (tendance récente)
    df["rolling_mean_24"] = df["count"].shift(1).rolling(24).mean()

    # On supprime le début de série où ces features sont NaN
    df = df.dropna().reset_index(drop=True)

    df.to_parquet(out_path, index=False)
    print(f"✅ Saved features to: {out_path} | shape={df.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.parquet")
    parser.add_argument("--output", default="data/features/train_features.parquet")
    args = parser.parse_args()
    main(args.input, args.output)
