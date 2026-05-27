"""
automate_syauqialialhaidar.py
================================
Script otomatisasi preprocessing dataset Wine Quality (Red Wine).
Konversi dari notebook eksperimen menjadi fungsi yang dapat dipanggil
secara otomatis untuk menghasilkan data siap latih.

Dataset   : winequality-red.csv
Output    : winequality-red_preprocessing/train.csv
            winequality-red_preprocessing/test.csv
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import warnings

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# 1. Load Data
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """
    Memuat dataset dari file CSV.

    Parameters
    ----------
    filepath : str
        Path ke file CSV dataset.

    Returns
    -------
    pd.DataFrame
        DataFrame berisi seluruh data mentah.
    """
    df = pd.read_csv(filepath, sep=",")
    print(f"[INFO] Data berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df


# ──────────────────────────────────────────────
# 2. Hapus Duplikat
# ──────────────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghapus baris duplikat dari DataFrame.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame tanpa baris duplikat.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    after = len(df)
    print(f"[INFO] Duplikat dihapus: {before - after} baris | Sisa: {after} baris")
    return df


# ──────────────────────────────────────────────
# 3. Buat Label Biner
# ──────────────────────────────────────────────
def create_binary_label(df: pd.DataFrame, target_col: str = "quality", threshold: int = 6) -> pd.DataFrame:
    """
    Mengubah kolom target menjadi label biner.
    quality >= threshold -> 1 (good), < threshold -> 0 (bad)

    Parameters
    ----------
    df         : pd.DataFrame
    target_col : str   — nama kolom target (default: 'quality')
    threshold  : int   — batas nilai label positif (default: 6)

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom 'label' (biner) menggantikan target_col.
    """
    df["label"] = (df[target_col] >= threshold).astype(int)
    df = df.drop(columns=[target_col])
    good = df["label"].sum()
    bad  = len(df) - good
    print(f"[INFO] Label dibuat | Good (1): {good} | Bad (0): {bad}")
    return df


# ──────────────────────────────────────────────
# 4. Split Train & Test
# ──────────────────────────────────────────────
def split_data(df: pd.DataFrame, target_col: str = "label",
               test_size: float = 0.2, random_state: int = 42):
    """
    Membagi DataFrame menjadi set pelatihan dan pengujian.

    Parameters
    ----------
    df           : pd.DataFrame
    target_col   : str   — nama kolom target
    test_size    : float — proporsi data uji (default: 0.2)
    random_state : int   — seed acak (default: 42)

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[INFO] Split selesai | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
# 5. Scaling
# ──────────────────────────────────────────────
def scale_features(X_train, X_test):
    """
    Melakukan normalisasi fitur menggunakan StandardScaler.
    Scaler di-fit HANYA pada data train, lalu di-transform ke train dan test.

    Parameters
    ----------
    X_train : array-like
    X_test  : array-like

    Returns
    -------
    tuple : (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[INFO] Scaling selesai (StandardScaler)")
    return X_train_scaled, X_test_scaled, scaler


# ──────────────────────────────────────────────
# 6. Simpan Hasil
# ──────────────────────────────────────────────
def save_preprocessed(X_train_scaled, X_test_scaled, y_train, y_test,
                       feature_names, output_dir: str) -> None:
    """
    Menyimpan data yang sudah diproses ke file CSV.

    Parameters
    ----------
    X_train_scaled : ndarray
    X_test_scaled  : ndarray
    y_train        : Series
    y_test         : Series
    feature_names  : list[str]
    output_dir     : str — folder tujuan penyimpanan
    """
    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.DataFrame(X_train_scaled, columns=feature_names)
    train_df["label"] = y_train.values
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)

    test_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    test_df["label"] = y_test.values
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print(f"[INFO] Data tersimpan di '{output_dir}/'")
    print(f"       train.csv : {train_df.shape}")
    print(f"       test.csv  : {test_df.shape}")


# ──────────────────────────────────────────────
# 7. Pipeline Utama
# ──────────────────────────────────────────────
def preprocess_pipeline(input_filepath: str, output_dir: str) -> None:
    """
    Menjalankan seluruh pipeline preprocessing secara otomatis.

    Parameters
    ----------
    input_filepath : str — path ke file CSV raw
    output_dir     : str — folder output hasil preprocessing
    """
    print("=" * 50)
    print("  PIPELINE PREPROCESSING WINE QUALITY DATASET")
    print("=" * 50)

    # 1. Load
    df = load_data(input_filepath)

    # 2. Hapus duplikat
    df = remove_duplicates(df)

    # 3. Buat label biner
    df = create_binary_label(df, target_col="quality", threshold=6)

    # 4. Split
    X_train, X_test, y_train, y_test = split_data(df, target_col="label")

    # 5. Scaling
    feature_names = X_train.columns.tolist()
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

    # 6. Simpan
    save_preprocessed(X_train_scaled, X_test_scaled, y_train, y_test,
                      feature_names, output_dir)

    print("=" * 50)
    print("  ✅ PREPROCESSING SELESAI!")
    print("=" * 50)


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    INPUT_PATH  = "../winequality-red/winequality-red.csv"
    OUTPUT_DIR  = "../winequality-red_preprocessing"

    preprocess_pipeline(
        input_filepath=INPUT_PATH,
        output_dir=OUTPUT_DIR
    )
