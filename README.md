# 🛣️ Object-Level Road Pavement Damage Classification

> **Final Project Data Mining — Klasifikasi Kerusakan Perkerasan Jalan Berbasis Objek pada Dataset PDD2026**

![Dataset](https://img.shields.io/badge/Dataset-PDD2026%20(10%2C440%20Objek)-blue?style=flat-square)
![Classes](https://img.shields.io/badge/Kelas-5%20Jenis%20Kerusakan-orange?style=flat-square)
![Best Model](https://img.shields.io/badge/Best%20Model-Scratch%20%28CNN%29%20MobileNetV2%20%2B%20RandomForest%20%280.8355%20Macro--F1%29-brightgreen?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-Python%20%7C%20Scikit--Learn%20%7C%20PyTorch%20%7C%20CatBoost%20%7C%20Gradio-informational?style=flat-square)

---

## 📌 Ringkasan Proyek & Dataset

Proyek ini melakukan klasifikasi tingkat objek (**object-level**) terhadap **5 jenis kerusakan jalan aspal** di Indonesia menggunakan dataset **PDD2026** (*Pavement Deformation Dataset 2026*, citra jalan perkotaan dan pedesaan di Provinsi Lampung). Seluruh eksperimen dirancang secara bertahap untuk menjawab pertanyaan: fitur, teknik preprocessing, reduksi dimensi, dan arsitektur model apa yang paling efektif dalam membedakan karakteristik tiap jenis kerusakan jalan.

| Komponen Dataset | Detail |
| :--- | :--- |
| **Jumlah Citra & Resolusi** | 6.332 citra RGB, seragam `1024 × 1024` piksel |
| **Total Instance Objek** | 10.440 poligon valid pada **5 kelas**: `Depression`, `Patching`, `Pothole`, `Rutting`, `Upheaval` |
| **Pembagian Split Resmi** | `Train`: 7.371 · `Validation`: 2.080 · `Test`: 989 |
| **Rasio Ketidakseimbangan** | Moderat/ringan (`±1,62 : 1` antara `Rutting` terbesar dan `Pothole` terkecil) |
| **Temuan Utama EDA** | Geometri poligon sangat membedakan kelas (`Rutting` memanjang, median `235.750 px²`; `Pothole` kompak, median `6.332 px²`). Perbedaan sharpness JPEG vs PNG tajam (`KS D = 0,675`), terdapat 253 grup duplikat (103 lintas split) & 73 poligon kecil (`< 400 px²`). |

---

## 🔄 Alur Eksperimen

```mermaid
flowchart LR
    A["Dataset PDD2026<br/>(10.440 objek, 5 kelas)"] --> B["EDA & Preprocessing<br/>(Crop, Brightness, Ekstraksi Fitur)"]
    B --> S1["Skenario 1<br/>Ablasi Fitur<br/>(Terbaik: HOG+GLCM)"]
    S1 --> S2["Skenario 2<br/>Imbalanced Learning<br/>(Tanpa Resampling)"]
    S2 --> S3["Skenario 3<br/>Data Scaling<br/>(Winsor+RobustScaler)"]
    S3 --> S4["Skenario 4<br/>Dimensionality Reduction<br/>(KernelPCA RBF 200)"]
    S4 --> S5["Skenario 5<br/>CNN vs Fitur HOG+GLCM<br/>+ ML Klasik"]
    S5 --> F["Model Terbaik<br/>Scratch (CNN) MobileNetV2 + RandomForest<br/>Test Macro-F1: 0,8355"]
    F --> D["Deployment<br/>Gradio Web App<br/>(6 Pipeline + Bounding Box)"]
```

---

## 📊 Ringkasan Hasil 5 Skenario Eksperimen

| Skenario | PIC | Konfigurasi Terbaik | Macro-F1 (Val) | Macro-F1 (Test) | Insight Utama |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **1. Ablasi Kombinasi Fitur** | Rayhan | `HOG + GLCM` + SVM-RBF | `0,7584` *(CI 95%: 0,739–0,777)* | `0,7474` | **HOG** (bentuk/gradien) & **GLCM** (tekstur) saling melengkapi; **Sobel** tidak menambah performa saat HOG sudah ada. |
| **2. Imbalanced Learning** | Faiz | Tanpa resampling (`SVM-RBF C=10`) | `0,7584` *(Borderline-SMOTE: 0,7646)* | `0,7474` *(Borderline-SMOTE: 0,7384)* | Ketidakseimbangan hanya `±1,62:1`; keunggulan Borderline-SMOTE di validasi tidak bertahan di test. Resampling hanya membantu model lemah (Balanced RF `+0,0223`). |
| **3. Metode Data Scaling** | Zaki | `Winsorized + RobustScaler` | `0,7681` *(CI 95%: 0,7500–0,7873)* | `0,7479` *(Acc: 0,7806)* | Meredam outlier ekstrem sebelum normalisasi median/IQR memberi peningkatan nyata vs tanpa scaling (`0,7479`) dan `StandardScaler` (`0,7584`). |
| **4. Dimensionality Reduction** | Aziz | `KernelPCA RBF (200)` *(Linear terbaik: `TruncatedSVD 200`)* | `0,7712` *(ROC-AUC: 0,9251; TruncatedSVD: 0,7652)* | `0,7480` *(Weighted-F1: 0,7811)* | `KernelPCA RBF (200)` tertinggi di validasi (`0,7712`) & test (`0,7480`); untuk linear murni, `TruncatedSVD (200)` tercepat (~7,4× lebih cepat, `27,7 dtk`); seleksi fitur `ANOVA+LDA` (`0,6737`) jauh memperbaiki `LDA` murni (`0,3518`). |
| **5. CNN vs Fitur HOG+GLCM & ML Klasik** | Zico | `Scratch (CNN) MobileNetV2 + RandomForest` | `0,8580` *(MLP Val: 0,8657)* | **`0,8355`** *(Acc: 0,8514)* | Representasi fitur otomatis **(CNN) MobileNetV2 (Scratch)** unggul **`+0,0841`** Macro-F1 test dibanding fitur ekstraksi manual terbaik (`HOG+GLCM + SVM`: `0,7514`). |

---

## 🏆 Detail Eksperimen & Temuan Tiap Skenario

<details>
<summary><b>Skenario 1 — Ablasi Kombinasi Fitur (HOG, GLCM, Sobel)</b></summary>

- **Setup:** 7 kombinasi fitur (`glcm`, `hog`, `sobel`, ketiga pasangannya, dan ketiganya) diuji dengan **SVM-RBF** (`C=10`, `gamma=scale`, `class_weight="balanced"`) pada data raw.
- **Temuan:**
  - `HOG` adalah fitur tunggal terkuat (`0,7493`), diikuti `Sobel` (`0,6469`), dan `GLCM` (`0,5405`).
  - Kombinasi `GLCM + HOG` mencapai skor tertinggi dengan dimensi lebih ringkas (`6.104` fitur) dibanding gabungan ketiganya (`15.512` fitur, `0,7556`).
  - `Rutting` menjadi kelas termudah (`F1 = 0,923` di validasi), sedangkan `Depression` tersulit karena kemiripan visual dengan `Upheaval`.

</details>

<details>
<summary><b>Skenario 2 — Penanganan Ketidakseimbangan Kelas (Imbalanced Learning)</b></summary>

- **Setup:** Evaluasi pada `GLCM + HOG` dengan **SVM-RBF (`C=10`)** untuk berbagai perlakuan: tanpa penanganan, *class weight balanced*, *random over/undersampling*, SMOTE, Borderline-SMOTE, SMOTE-Tomek, *effective-number weights*, diagnostik `C=1`, serta Random Forest vs Balanced RF.
- **Temuan:**
  - Pada `C=10`, SVM sudah memisahkan data latih hampir sempurna (akurasi latih `0,9997`), sehingga bobot kelas tidak mengubah batas keputusan (`0,7584`).
  - Undersampling acak menurunkan performa (`0,7460`), sedangkan Borderline-SMOTE naik tipis di validasi (`0,7646`) namun turun di test (`0,7384` vs `0,7474`).
  - **Keputusan:** Eksperimen lanjutan menggunakan data tanpa resampling.

</details>

<details>
<summary><b>Skenario 3 — Perbandingan Metode Data Scaling</b></summary>

- **Setup:** 7 perlakuan pada fitur `GLCM + HOG` + **SVM-RBF**: `RAW` (tanpa scaling), `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `PowerTransformer`, `QuantileTransformer`, dan `Winsorized + RobustScaler`.
- **Hasil Validasi (Macro-F1):**
  `Winsorized+RobustScaler` (**`0,7681`**) > `QuantileTransformer` (`0,7666`) > `RobustScaler` (`0,7635`) > `PowerTransformer` (`0,7597`) > `StandardScaler` (`0,7584`) > `MinMaxScaler` (`0,7491`) > `RAW` (`0,7479`).
- **Temuan:** Kernel RBF sangat sensitif terhadap skala dan outlier fitur; winsorizing outlier sebelum `RobustScaler` menghasilkan performa paling stabil.

</details>

<details>
<summary><b>Skenario 4 — Raw vs Dimensionality Reduction (Linear, Non-Linear, Hybrid, & Autoencoder)</b></summary>

- **Tahap 1 — Metode Linear (`linear_method_baseline.ipynb`):**
  - Baseline (`Raw+SVM` `0,7010`; `Winsor+RobustScaler+SVM` `0,7523` / `204,6 dtk`) dibandingkan terhadap 6 metode reduksi dimensi linear pada `6.106` fitur `GLCM+HOG`.
  - Hasil Validasi (Macro-F1 & Fit Time):
    - `TruncatedSVD (200)`: **`0,7652`** (`27,7 dtk`) — terbaik & paling efisien di kelompok linear
    - `FastICA (100)`: `0,7556` (`265,7 dtk`)
    - `PCA (95% -> 1.302 komp.)`: `0,7542` (`105,2 dtk`)
    - `FactorAnalysis (100)`: `0,7471` (`14,8 dtk`)
    - `GaussianRandomProjection (200)`: `0,6501` (`15,9 dtk`)
    - `LDA (4)`: `0,3548` (`122,8 dtk`)

- **Tahap 2 — Eksperimen Lanjutan (`dimensional_reduction_lanjutan.ipynb`):**
  - Memperluas evaluasi ke metode non-linear, hybrid (feature selection + LDA), matrix factorization, dan autoencoder pada `6.106` fitur `GLCM+HOG`:

| Metode | Macro-F1 (Val) | Precision (Val) | Recall (Val) | ROC-AUC (Val) | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`KernelPCA RBF (200)`** | **`0,7712`** | `0,7704` | `0,7742` | **`0,9251`** | `85,6 dtk` |
| `PCA (0.95 -> 1.302 komp.)` | `0,7605` | `0,7601` | `0,7626` | `0,9189` | `266,9 dtk` |
| `DenoisingAE (128)` | `0,7542` | `0,7546` | `0,7571` | `0,9191` | `316,2 dtk` |
| `ANOVA_FS (500) + LDA (4)` | `0,6737` | `0,6718` | `0,6777` | `0,8785` | **`14,2 dtk`** |
| `MutualInfo (500) + LDA (4)` | `0,6685` | `0,6669` | `0,6730` | `0,8757` | `459,7 dtk` |
| `NMF (150)` | `0,5906` | `0,5934` | `0,5988` | `0,8421` | `393,4 dtk` |
| `Supervised UMAP (64)` | `0,4999` | `0,6146` | `0,4989` | `0,7608` | `92,2 dtk` |
| `LDA Murni (4)` | `0,3518` | `0,3648` | `0,3638` | `0,6897` | `80,0 dtk` |

- **Evaluasi Test Model Terbaik (`KernelPCA RBF (200)`):** Macro-F1 **`0,7480`**, Weighted-F1 **`0,7811`**, ROC-AUC Macro `0,9223`, PR-AUC Macro `0,7897`. F1 per kelas: `Rutting` `0,9505`, `Patching` `0,7590`, `Upheaval` `0,7404`, `Pothole` `0,7249`, `Depression` `0,5652`.
- **Catatan:** Pada `laporan_ringkas_val_macro.csv`, kolom `n_features_out` untuk `KernelPCA RBF (200)` dan `Supervised UMAP (64)` tercatat `6106` (mengikuti pencatatan skrip); output grafik & laporan lengkap tersimpan di `output_eksperimen_dr/`.

</details>

<details open>
<summary><b>Skenario 5 — Perbandingan Representasi Fitur (CNN vs HOG+GLCM) & Classifier</b></summary>

| Representasi Fitur | Classifier | Macro-F1 (Val) | Macro-F1 (Test) | Accuracy (Test) |
| :--- | :--- | :---: | :---: | :---: |
| **Scratch MobileNetV2 (CNN)** | **RandomForest** | `0,8580` | **`0,8355`** | `0,8514` |
| Scratch MobileNetV2 (CNN) | CatBoost | `0,8601` | `0,8351` | `0,8514` |
| **Frozen MobileNetV2 (CNN)** | SVM | `0,8362` | `0,8301` | **`0,8534`** |
| Scratch MobileNetV2 (CNN) | MLP | **`0,8657`** | `0,8293` | `0,8483` |
| Scratch MobileNetV2 (CNN) | SVM | `0,8604` | `0,8256` | `0,8433` |
| Frozen MobileNetV2 (CNN) | MLP | `0,8416` | `0,8103` | `0,8332` |
| Frozen MobileNetV2 (CNN) | CatBoost | `0,7984` | `0,7885` | `0,8180` |
| **HOG + GLCM (Ekstraksi Manual)** | SVM | `0,7689` | `0,7514` | `0,7836` |
| Frozen MobileNetV2 (CNN) | RandomForest | `0,7502` | `0,7438` | `0,7786` |
| HOG + GLCM (Ekstraksi Manual) | CatBoost | `0,7235` | `0,7027` | `0,7412` |
| HOG + GLCM (Ekstraksi Manual) | MLP | `0,7069` | `0,6562` | `0,6936` |
| HOG + GLCM (Ekstraksi Manual) | RandomForest | `0,5984` | `0,5894` | `0,6380` |

</details>

---

## 🚀 Deployment (Aplikasi Demo Gradio)

Folder [`Deployment/`](Deployment/) menyediakan antarmuka web interaktif berbasis **Gradio** (*Road Defect Classifier — HOG+GLCM & MobileNetV2*) untuk menguji seluruh model hasil Skenario 5 secara langsung:

- **Input & Annotator:** Mendukung gambar bebas dengan *bounding box* tunggal (`gradio_image_annotation`) serta opsi *toggle* untuk *crop* area kotak atau *resize* penuh citra, lengkap dengan pratinjau hasil *preprocessing* `224 × 224`.
- **6 Pipeline Inferensi:** Memilih salah satu dari 6 kombinasi Skenario 5 (`Frozen MobileNetV2 + MLP`, `Scratch MobileNetV2 + MLP`, `HOG+GLCM + MLP`, `Frozen MobileNetV2 + Classic ML`, `Scratch MobileNetV2 + Classic ML`, `HOG+GLCM + Classic ML`) dengan pilihan *classifier head* (`SVM`, `CatBoost`, atau `RandomForest`).
- **Dukungan Perangkat:** Berjalan di CPU lokal dan siap dijalankan pada Hugging Face Spaces **ZeroGPU** (`spaces.GPU` dengan *fallback* otomatis ke CPU). Seluruh artefak model (`.pt` dan `.joblib`) dimuat dari `Deployment/ablation_results/`, sedangkan grafik dan laporan CSV evaluasi tersimpan di `Experiment/Model Exploration/ablation_results/`.

```bash
cd Deployment
pip install -r requirements.txt
python app.py
```

---

## 📁 Struktur Repositori

```text
Object-Level-Road-Pavement-Damage-Classification/
├── Dataset/
│   ├── Feature Extraction/GLCM/        # Ekstraksi fitur GLCM
│   └── merge_dataset.ipynb             # Penggabungan fitur antar CSV
├── Deployment/
│   ├── app.py                          # Aplikasi demo web Gradio (bounding box & 6 pipeline)
│   ├── requirements.txt                # Dependensi runtime aplikasi deployment
│   └── ablation_results/               # Artefak model runtime (.pt & .joblib)
├── EDA/
│   ├── PDD2026_Audit_EDA_Cleaning.ipynb # Audit dataset, EDA, & analisis kualitas citra
│   └── images/                         # 18 visualisasi PNG hasil audit & EDA
├── Experiment/
│   ├── studi-ablasi.ipynb              # Skenario 1: Ablasi kombinasi fitur (HOG, GLCM, Sobel)
│   ├── Imbalanced Learning/            # Skenario 2: Teknik penanganan class imbalance & laporan
│   ├── Scaling/                        # Skenario 3: Eksperimen 7 metode data scaling
│   ├── Dimensional Reduction/          # Skenario 4: Linear, Non-Linear (KernelPCA, UMAP), Hybrid (ANOVA/MI+LDA), NMF, & DenoisingAE
│   └── Model Exploration/              # Skenario 5: CNN (Frozen/Scratch MobileNetV2) vs HOG+GLCM + ML Klasik
└── README.md
```

---

## 👥 Tim Peneliti

- **Rayhan** — Skenario 1 (Ablasi Kombinasi Fitur)
- **Faiz** — Skenario 2 (Imbalanced Learning)
- **Zaki** — Skenario 3 (Metode Data Scaling)
- **Aziz** — Skenario 4 (Raw vs Dimensionality Reduction)
- **Zico** — Skenario 5 (CNN + MLP vs Fitur HOG+GLCM + ML Klasik)

---

## 📚 Referensi

- **Dataset PDD2026:** A. Mulyanto, R. F. Sari, M. Salman, and R. Harwahyu, *"PDD2026: A Pixel-Level Annotated Dataset for Road Pavement Deformation Segmentation,"* Mendeley Data, V2, 2026, doi: [10.17632/fgtjn9kjkd.2](https://data.mendeley.com/datasets/fgtjn9kjkd/2).
- **Paper Acuan:** A. Mulyanto, R. F. Sari, M. Salman, and R. Harwahyu, *"PDD2026: A pixel-level annotated dataset for road pavement deformation segmentation,"* *Data in Brief*, vol. 69, p. 113410, 2026, doi: [10.1016/j.dib.2026.113410](https://www.sciencedirect.com/science/article/pii/S235234092600956X).
