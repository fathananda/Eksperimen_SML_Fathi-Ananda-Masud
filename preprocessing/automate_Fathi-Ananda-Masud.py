"""
Automated Preprocessing Script
Nama   : Fathi Ananda Mas'ud
Email  : fathiananda00@gmail.com
GitHub : fatho_ananda_masud
Dataset: Iris Dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
import argparse


def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset dari file CSV."""
    print(f"[INFO] Loading data dari: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[INFO] Shape data: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Menangani missing values pada dataset."""
    print(f"\n[INFO] Missing values sebelum handling:")
    print(df.isnull().sum())

    df_clean = df.dropna()

    print(f"\n[INFO] Missing values setelah handling:")
    print(df_clean.isnull().sum())
    print(f"[INFO] Shape setelah handling missing values: {df_clean.shape}")
    return df_clean


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus baris duplikat."""
    before = df.shape[0]
    df_clean = df.drop_duplicates()
    after = df_clean.shape[0]
    print(f"\n[INFO] Duplikat dihapus: {before - after} baris")
    print(f"[INFO] Shape setelah remove duplicates: {df_clean.shape}")
    return df_clean


def scale_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Melakukan StandardScaler pada fitur numerik."""
    print(f"\n[INFO] Scaling fitur: {feature_cols}")
    df_scaled = df.copy()
    scaler = StandardScaler()
    df_scaled[feature_cols] = scaler.fit_transform(df_scaled[feature_cols])
    print(f"[INFO] Scaling selesai.")
    return df_scaled


def split_and_save(df: pd.DataFrame, output_dir: str, target_col: str = "target"):
    """Split dataset menjadi train/test dan simpan."""
    os.makedirs(output_dir, exist_ok=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = os.path.join(output_dir, "iris_preprocessing_train.csv")
    test_path = os.path.join(output_dir, "iris_preprocessing_test.csv")
    full_path = os.path.join(output_dir, "iris_preprocessing.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    df.to_csv(full_path, index=False)

    print(f"\n[INFO] Data disimpan ke: {output_dir}")
    print(f"  - Train: {train_df.shape} -> {train_path}")
    print(f"  - Test : {test_df.shape} -> {test_path}")
    print(f"  - Full : {df.shape} -> {full_path}")

    return train_df, test_df


def preprocess(input_path: str, output_dir: str):
    """Fungsi utama preprocessing pipeline."""
    print("=" * 60)
    print("  AUTOMATED PREPROCESSING PIPELINE")
    print("  Fathi Ananda Mas'ud | fathiananda00@gmail.com")
    print("=" * 60)

    # 1. Load data
    df = load_data(input_path)

    # 2. Handle missing values
    df = handle_missing_values(df)

    # 3. Remove duplicates
    df = remove_duplicates(df)

    # 4. Define feature columns (semua kecuali target)
    feature_cols = [c for c in df.columns if c != "target"]

    # 5. Scale features
    df = scale_features(df, feature_cols)

    # 6. Split and save
    train_df, test_df = split_and_save(df, output_dir, target_col="target")

    print("\n[INFO] Preprocessing selesai!")
    print("=" * 60)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Preprocessing Script")
    parser.add_argument(
        "--input",
        type=str,
        default="iris_raw.csv",
        help="Path ke file raw CSV (default: iris_raw.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="iris_preprocessing",
        help="Direktori output hasil preprocessing (default: iris_preprocessing)",
    )
    args = parser.parse_args()

    preprocess(args.input, args.output)
