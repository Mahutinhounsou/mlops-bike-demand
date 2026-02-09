import argparse
from pathlib import Path
import pandas as pd


def main(input_path: str, output_path: str) -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)

    # 1) Convertir la colonne datetime
    df["datetime"] = pd.to_datetime(df["datetime"])

    # 2) Trier chronologiquement
    df = df.sort_values("datetime")

    # 3) Sécurité : enlever doublons éventuels
    df = df.drop_duplicates(subset=["datetime"])

    # 3bis) Supprimer les colonnes qui causent une fuite de données
    leakage_cols = ["casual", "registered"]
    df = df.drop(columns=leakage_cols, errors="ignore")

    # 4) Sauvegarder la version préparée
    df.to_parquet(out_path, index=False)

    print(f"✅ Data prepared and saved to {out_path} (shape={df.shape})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/train.csv")
    parser.add_argument("--output", default="data/processed/train.parquet")
    args = parser.parse_args()

    main(args.input, args.output)
