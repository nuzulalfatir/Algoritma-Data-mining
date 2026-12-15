# ============================================================
# UAS DATA MINING
# Prediksi Suhu Kritis Superkonduktor dengan Linear Regression
# Dataset: UCI Superconductivity Data (ID 464)
#
# Cara menjalankan:
# 1. Install dependensi:
#    pip install ucimlrepo pandas numpy matplotlib scikit-learn
# 2. Jalankan:
#    python UAS_Linear_Regression_Superconductivity.py
#
# Dataset diunduh otomatis dari UCI saat program dijalankan.
# Koneksi internet diperlukan untuk mengambil dataset pertama kali.
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def main():
    # --------------------------------------------------------
    # 1. MENGAMBIL DATASET OTOMATIS DARI UCI
    # --------------------------------------------------------
    print("=" * 65)
    print("PREDIKSI SUHU KRITIS SUPERKONDUKTOR - LINEAR REGRESSION")
    print("=" * 65)
    print("\n[1] Mengunduh/mengambil dataset dari UCI Repository...")

    try:
        dataset = fetch_ucirepo(id=464)
    except Exception as error:
        print("\nGagal mengambil dataset dari UCI.")
        print("Pastikan perangkat terhubung ke internet dan paket ucimlrepo terpasang.")
        print("Detail error:", error)
        return

    X = dataset.data.features.copy()
    y_data = dataset.data.targets.copy()

    # Ambil kolom target critical_temp
    if isinstance(y_data, pd.DataFrame):
        if "critical_temp" in y_data.columns:
            y = y_data["critical_temp"]
        else:
            y = y_data.iloc[:, 0]
    else:
        y = y_data

    # Pastikan semua kolom berbentuk numerik
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    data = X.copy()
    data["critical_temp"] = y

    print("\nDataset berhasil dimuat.")
    print("Jumlah baris       :", data.shape[0])
    print("Jumlah kolom total :", data.shape[1])
    print("Jumlah fitur       :", X.shape[1])
    print("Variabel target    : critical_temp (Kelvin)")

    # Simpan salinan dataset yang berhasil diambil
    data.to_csv("dataset_superconductivity.csv", index=False)
    print("Dataset disimpan sebagai: dataset_superconductivity.csv")

    # --------------------------------------------------------
    # 2. PEMAHAMAN DATA
    # --------------------------------------------------------
    print("\n[2] INFORMASI DATASET")
    print("-" * 65)
    print("\nLima baris pertama:")
    print(data.head())

    print("\nInformasi tipe data:")
    print(data.info())

    print("\nStatistik deskriptif target:")
    print(data["critical_temp"].describe())

    print("\nJumlah missing value sebelum pembersihan:",
          int(data.isna().sum().sum()))

    # --------------------------------------------------------
    # 3. PREPROCESSING
    # --------------------------------------------------------
    print("\n[3] PREPROCESSING DATA")
    print("-" * 65)

    # Mengubah nilai tak hingga menjadi missing value
    data = data.replace([np.inf, -np.inf], np.nan)

    # Menghapus baris yang memiliki missing value
    data = data.dropna().copy()

    # Pisahkan fitur dan target
    X = data.drop(columns=["critical_temp"])
    y = data["critical_temp"]

    print("Jumlah data setelah preprocessing:", len(data))
    print("Jumlah fitur setelah preprocessing:", X.shape[1])
    print("Sisa missing value:", int(data.isna().sum().sum()))

    # --------------------------------------------------------
    # 4. MEMBAGI DATA TRAINING DAN TESTING
    # --------------------------------------------------------
    print("\n[4] PEMBAGIAN DATA")
    print("-" * 65)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print(f"Data training : {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Data testing  : {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

    # --------------------------------------------------------
    # 5. MEMBANGUN DAN MELATIH MODEL
    # --------------------------------------------------------
    print("\n[5] PEMODELAN LINEAR REGRESSION")
    print("-" * 65)

    # StandardScaler dipasang di dalam Pipeline agar scaler hanya
    # mempelajari parameter dari data training, bukan data testing.
    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("linear_regression", LinearRegression())
    ])

    model.fit(X_train, y_train)
    print("Model Linear Regression berhasil dilatih.")

    # --------------------------------------------------------
    # 6. PREDIKSI
    # --------------------------------------------------------
    print("\n[6] MELAKUKAN PREDIKSI")
    print("-" * 65)

    y_pred = model.predict(X_test)

    hasil_prediksi = pd.DataFrame({
        "Suhu_Aktual": y_test.to_numpy(),
        "Suhu_Prediksi": y_pred
    })
    hasil_prediksi["Selisih_Absolut"] = (
        hasil_prediksi["Suhu_Aktual"] -
        hasil_prediksi["Suhu_Prediksi"]
    ).abs()

    print("\nContoh 10 hasil prediksi:")
    print(hasil_prediksi.head(10).round(4).to_string(index=False))

    # --------------------------------------------------------
    # 7. EVALUASI MODEL
    # --------------------------------------------------------
    print("\n[7] EVALUASI MODEL")
    print("-" * 65)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    evaluasi = pd.DataFrame({
        "Metrik": ["MAE", "MSE", "RMSE", "R2"],
        "Nilai": [mae, mse, rmse, r2]
    })

    # --------------------------------------------------------
    # 8. VISUALISASI HASIL
    # --------------------------------------------------------
    print("\n[8] MEMBUAT VISUALISASI")

    # Distribusi target
    plt.figure(figsize=(8, 5))
    plt.hist(y, bins=40, edgecolor="black")
    plt.title("Distribusi Suhu Kritis Superkonduktor")
    plt.xlabel("Critical Temperature (Kelvin)")
    plt.ylabel("Frekuensi")
    plt.tight_layout()
    plt.savefig("01_distribusi_target.png", dpi=300)
    plt.show()

    # Aktual vs prediksi
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    batas_min = min(y_test.min(), y_pred.min())
    batas_max = max(y_test.max(), y_pred.max())
    plt.plot(
        [batas_min, batas_max],
        [batas_min, batas_max],
        linestyle="--"
    )
    plt.title("Perbandingan Suhu Aktual dan Prediksi")
    plt.xlabel("Suhu Aktual (Kelvin)")
    plt.ylabel("Suhu Prediksi (Kelvin)")
    plt.tight_layout()
    plt.savefig("02_aktual_vs_prediksi.png", dpi=300)
    plt.show()

    # Residual plot
    residual = y_test.to_numpy() - y_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residual, alpha=0.5)
    plt.axhline(y=0, linestyle="--")
    plt.title("Residual Plot Linear Regression")
    plt.xlabel("Suhu Prediksi (Kelvin)")
    plt.ylabel("Residual (Aktual - Prediksi)")
    plt.tight_layout()
    plt.savefig("03_residual_plot.png", dpi=300)
    plt.show()

    # --------------------------------------------------------
    # 9. MENYIMPAN HASIL
    # --------------------------------------------------------
    hasil_prediksi.to_csv("hasil_prediksi_superconductivity.csv", index=False)
    evaluasi.to_csv("evaluasi_linear_regression.csv", index=False)

    print("\n[9] FILE OUTPUT")
    print("-" * 65)
    print("1. dataset_superconductivity.csv")
    print("2. hasil_prediksi_superconductivity.csv")
    print("3. evaluasi_linear_regression.csv")
    print("4. 01_distribusi_target.png")
    print("5. 02_aktual_vs_prediksi.png")
    print("6. 03_residual_plot.png")

    print("\nSelesai. Periksa nilai evaluasi dan grafik untuk analisis.")
    print("Catatan: hasil metrik baru tersedia setelah program dijalankan.")


if __name__ == "__main__":
    main()
