# Dokumentasi Proyek — Prediksi Diabetes

Proyek ini adalah sistem prediksi diabetes berbasis Machine Learning yang terdiri dari notebook riset, model terlatih, dan web application. Dataset yang digunakan adalah **Pima Indians Diabetes Database** dari UCI Machine Learning Repository.

---

## Daftar Isi

1. [Struktur Folder](#struktur-folder)
2. [Penjelasan Setiap File](#penjelasan-setiap-file)
3. [Dataset](#dataset)
4. [Pipeline Machine Learning](#pipeline-machine-learning)
5. [Cara Kerja Setiap Model](#cara-kerja-setiap-model)
6. [Mengapa Hasilnya Bisa Berbeda-beda](#mengapa-hasilnya-bisa-berbeda-beda)
7. [Confidence vs Akurasi](#confidence-vs-akurasi)
8. [Struktur Database](#struktur-database)
9. [Arsitektur Web Application](#arsitektur-web-application)
10. [Cara Menjalankan](#cara-menjalankan)

---

## Struktur Folder

```
Dasildat/
│
├── Tubes_Dasildat.ipynb        # Notebook utama: EDA, training, evaluasi
├── generate_models.py          # Script generate semua file .sav
├── README.md                   # Dokumentasi ini
│
├── models/                     # Model terlatih (output dari notebook)
│   ├── scaler.sav              # StandardScaler untuk normalisasi input
│   ├── model_svm.sav           # Model SVM (terbaik, akurasi 77.49%)
│   ├── model_knn.sav           # Model KNN
│   ├── model_dt.sav            # Model Decision Tree
│   ├── model_mlp.sav           # Model MLP (Neural Network)
│   └── best_model.txt          # Nama model terbaik ("svm")
│
└── diabetes-app/               # Web application
    ├── supabase_schema.sql     # SQL untuk membuat tabel di Supabase
    ├── README.md               # README khusus app
    │
    ├── backend/                # FastAPI (Python)
    │   ├── main.py             # Entry point server
    │   ├── .env                # Kredential Supabase (tidak di-commit)
    │   ├── .env.example        # Template .env
    │   └── app/
    │       ├── models.py       # Pydantic schema (validasi input/output)
    │       ├── ml.py           # Load model & logika prediksi
    │       ├── database.py     # Koneksi & query Supabase
    │       └── routes/
    │           ├── predict.py  # POST /api/predict
    │           └── history.py  # GET  /api/history
    │
    └── frontend/               # HTML + Tailwind + TypeScript
        ├── index.html          # Halaman utama
        ├── app.ts              # Logic frontend (TypeScript source)
        ├── app.js              # Hasil compile TypeScript (dipakai browser)
        └── tsconfig.json       # Konfigurasi TypeScript compiler
```

---

## Penjelasan Setiap File

### `Tubes_Dasildat.ipynb`
Notebook Jupyter yang berisi seluruh proses riset:
- Load dataset dari GitHub
- Eksplorasi data (histogram distribusi label)
- Pemisahan fitur dan label
- Split data train/test (70:30, stratified)
- Normalisasi dengan StandardScaler
- Penanganan imbalance dengan SMOTE
- HPO (Hyperparameter Optimization) untuk 4 algoritma
- Evaluasi dan perbandingan model
- Simpan model ke file `.sav`

### `generate_models.py`
Script Python mandiri (tanpa Jupyter) yang menjalankan ulang seluruh pipeline training dan menghasilkan semua file `.sav` di folder `models/`. Dijalankan sekali saat setup awal.

### `models/scaler.sav`
Objek `StandardScaler` yang sudah di-fit pada data training. **Wajib dipakai** saat prediksi input baru agar skala angka konsisten dengan data yang dipakai saat training. Tanpa scaler, prediksi akan tidak akurat.

### `models/best_model.txt`
File teks berisi nama model terbaik (`svm`). Dibaca oleh backend untuk menentukan model yang dipakai pada Mode Basic.

### `backend/app/ml.py`
Inti logika prediksi:
1. Load `scaler.sav` dan model `.sav` ke memori (di-cache agar tidak reload setiap request)
2. Terima array 8 angka dari input form
3. Transform dengan scaler
4. Jalankan `model.predict()` → hasil 0 atau 1
5. Jalankan `model.predict_proba()` → confidence score (jika model mendukung)

### `backend/app/database.py`
Koneksi ke Supabase menggunakan library `supabase-py`. Membaca `SUPABASE_URL` dan `SUPABASE_KEY` dari file `.env`. Menyediakan dua fungsi: `save_prediction()` dan `get_history()`.

### `frontend/app.ts`
Seluruh logic frontend ditulis dalam TypeScript:
- Manajemen mode Basic/Advance
- Submit form dan fetch ke API
- Render hasil prediksi
- Load dan filter riwayat prediksi
- Pagination riwayat
- Buka/tutup modal detail dan FAQ

---

## Dataset

**Nama:** Pima Indians Diabetes Database  
**Sumber:** UCI Machine Learning Repository  
**Jumlah data:** 768 baris × 9 kolom  
**Label:** `Outcome` (0 = Negatif, 1 = Positif Diabetes)

| Kolom | Deskripsi | Satuan |
|---|---|---|
| Pregnancies | Jumlah kehamilan | — |
| Glucose | Kadar glukosa plasma (2 jam setelah tes toleransi) | mg/dL |
| BloodPressure | Tekanan darah diastolik | mmHg |
| SkinThickness | Ketebalan lipatan kulit trisep | mm |
| Insulin | Kadar insulin serum 2 jam | µU/mL |
| BMI | Body Mass Index (berat/tinggi²) | kg/m² |
| DiabetesPedigreeFunction | Skor riwayat diabetes keluarga | 0.078–2.42 |
| Age | Usia | tahun |
| Outcome | Label: 0 = Negatif, 1 = Positif | — |

**Distribusi label:** 500 Negatif (65%) vs 268 Positif (35%) → imbalanced, diatasi dengan SMOTE.

---

## Pipeline Machine Learning

```
1. Load Data
   └── CSV dari GitHub (768 baris)

2. Eksplorasi
   └── Histogram distribusi Outcome

3. Pemisahan Fitur & Label
   └── X = 8 kolom input, y = Outcome

4. Train-Test Split
   └── 70% train (537 baris), 30% test (231 baris)
   └── stratify=y → proporsi label dijaga sama di train & test

5. Normalisasi (StandardScaler)
   └── Setiap fitur diubah ke mean=0, std=1
   └── Scaler di-fit HANYA pada data train, lalu transform train & test
   └── Mencegah data leakage

6. SMOTE (Synthetic Minority Oversampling Technique)
   └── Diterapkan HANYA pada data train
   └── Membuat data sintetis untuk kelas minoritas (Positif)
   └── Hasil: data train seimbang 50:50

7. HPO (Hyperparameter Optimization) dengan GridSearchCV
   └── Coba semua kombinasi parameter
   └── 5-fold cross validation pada data train
   └── Pilih parameter terbaik berdasarkan recall_macro (atau accuracy untuk SVM)

8. Evaluasi
   └── Prediksi pada data test (yang tidak pernah dilihat model)
   └── Classification report: precision, recall, F1
   └── Confusion matrix

9. Simpan Model
   └── joblib.dump() → file .sav
```

---

## Cara Kerja Setiap Model

### SVM (Support Vector Machine) — Akurasi 77.49% ⭐ Terbaik

SVM mencari **hyperplane** (garis/bidang pemisah) yang memaksimalkan jarak (margin) antara dua kelas.

```
Negatif ●  ●  ●  |margin|  ○  ○  ○  Positif
                      ↑
               Hyperplane optimal

Support vectors = titik data yang paling dekat ke hyperplane
```

Dengan kernel RBF (Radial Basis Function), SVM bisa memisahkan data yang tidak bisa dipisahkan secara linear dengan "memetakan" data ke dimensi yang lebih tinggi.

**Mengapa bisa memprediksi?**  
Input baru diletakkan di "peta" multidimensi yang sama. Posisinya relatif terhadap hyperplane menentukan kelasnya.

**Mengapa confidence bisa tinggi/rendah?**  
Jarak input dari hyperplane = confidence. Jauh dari garis → model sangat yakin. Dekat garis → model ragu.

**Parameter terbaik:** `C=10, gamma=0.01, kernel=rbf`  
- `C=10`: toleransi kesalahan kecil, model lebih ketat
- `gamma=0.01`: pengaruh setiap titik data tidak terlalu luas

---

### KNN (K-Nearest Neighbors) — Akurasi 71.86%

KNN tidak "belajar" model apapun — ia hanya **mengingat semua data training**. Saat ada input baru, ia mencari K tetangga terdekat dan mengambil suara mayoritas.

```
Input baru ★

Data training:
● ● ○ ★ ● ○ ○

K=3 tetangga terdekat: ●, ●, ○
Mayoritas: ● → Prediksi: Negatif
```

**Mengapa bisa memprediksi?**  
Asumsinya: data yang mirip (secara numerik) cenderung punya label yang sama.

**Mengapa akurasinya lebih rendah dari SVM?**  
KNN sensitif terhadap skala data dan noise. Dengan 8 dimensi, konsep "jarak terdekat" menjadi kurang bermakna (curse of dimensionality).

**Parameter terbaik:** `metric=euclidean, n_neighbors=3, weights=distance`  
- `n_neighbors=3`: lihat 3 tetangga terdekat
- `weights=distance`: tetangga yang lebih dekat punya suara lebih besar

---

### Decision Tree — Akurasi 74.03%

Decision Tree membangun **pohon keputusan** berdasarkan fitur yang paling informatif.

```
Glucose > 127?
├── Ya → BMI > 29.9?
│        ├── Ya → Positif (80%)
│        └── Tidak → Negatif (60%)
└── Tidak → Age > 28?
             ├── Ya → Negatif (75%)
             └── Tidak → Negatif (85%)
```

**Mengapa bisa memprediksi?**  
Input baru "ditelusuri" dari akar pohon ke daun mengikuti kondisi yang terpenuhi. Daun yang dicapai menentukan prediksi.

**Mengapa lebih mudah dipahami?**  
Pohon keputusan bisa divisualisasikan dan logikanya bisa dibaca manusia — berbeda dengan SVM atau MLP yang seperti "kotak hitam".

**Parameter terbaik:** `criterion=gini, max_depth=5, min_samples_leaf=2, min_samples_split=2`  
- `max_depth=5`: pohon tidak terlalu dalam → mencegah overfitting

---

### MLP (Multi-Layer Perceptron) — Akurasi 71.86%

MLP adalah neural network sederhana yang meniru cara kerja neuron otak.

```
Input Layer    Hidden Layer    Output Layer
(8 neuron)     (50 neuron)     (2 neuron)

Pregnancies ──┐
Glucose      ──┤              ┌── P(Negatif)
BloodPressure──┤──[weights]──►├
...          ──┤              └── P(Positif)
Age          ──┘
```

Setiap koneksi punya **bobot** yang disesuaikan selama training menggunakan algoritma backpropagation — menghitung error lalu menyesuaikan bobot ke arah yang mengurangi error.

**Mengapa bisa memprediksi?**  
Kombinasi bobot yang sudah dioptimalkan menghasilkan transformasi non-linear dari input ke probabilitas output.

**Mengapa akurasinya tidak lebih tinggi dari SVM?**  
MLP butuh lebih banyak data untuk belajar optimal. Dataset 768 baris relatif kecil untuk neural network.

**Parameter terbaik:** `activation=relu, hidden_layer_sizes=(50,50), solver=adam, max_iter=500`

---

## Mengapa Hasilnya Bisa Berbeda-beda

### Mengapa model bisa salah prediksi?

1. **Data tidak sempurna** — beberapa kolom (Insulin, SkinThickness) banyak bernilai 0 yang sebenarnya adalah data hilang, bukan nol sesungguhnya
2. **Dataset kecil** — 768 baris tidak cukup untuk menangkap semua variasi pola diabetes
3. **Fitur terbatas** — faktor lain seperti pola makan, aktivitas fisik, dan riwayat medis tidak ada di dataset
4. **Batas keputusan** — ada area abu-abu di mana data Positif dan Negatif saling tumpang tindih

### Mengapa SVM lebih baik dari yang lain?

SVM dengan kernel RBF efektif untuk dataset berukuran sedang dengan fitur numerik. Ia menemukan batas keputusan yang lebih general dibanding Decision Tree (yang bisa overfit) dan lebih efisien dari MLP (yang butuh lebih banyak data).

### Mengapa SMOTE digunakan?

Tanpa SMOTE, model cenderung bias ke kelas mayoritas (Negatif, 65%). Model bisa mencapai akurasi 65% hanya dengan selalu memprediksi "Negatif" tanpa belajar apapun. SMOTE membuat data training seimbang sehingga model belajar kedua kelas dengan sama baiknya.

---

## Confidence vs Akurasi

| | Akurasi | Confidence |
|---|---|---|
| **Definisi** | % prediksi benar dari semua data test | Keyakinan model terhadap 1 prediksi spesifik |
| **Dihitung dari** | 231 data test sekaligus | 1 input yang baru dimasukkan |
| **Sifat** | Statis setelah training | Dinamis, berubah setiap input |
| **Contoh** | SVM: 77.49% | Input glukosa 148: 81% |
| **Artinya** | Dari 231 prediksi, 179 benar | Model 81% yakin input ini Positif |

**Confidence dihitung dari `predict_proba()`:**
```
Input → Model → [0.19, 0.81]
                  ↑      ↑
              P(Negatif) P(Positif)

confidence = max([0.19, 0.81]) = 0.81 = 81%
```

Confidence rendah (< 60%) berarti input berada di area abu-abu — model ragu dan hasilnya perlu dikonfirmasi dengan pemeriksaan medis lebih lanjut.

---

## Struktur Database

Database menggunakan **PostgreSQL via Supabase**.

### Tabel: `predictions`

| Kolom | Tipe | Keterangan |
|---|---|---|
| `id` | UUID | Primary key, auto-generate |
| `created_at` | TIMESTAMPTZ | Waktu prediksi, auto-fill |
| `pregnancies` | INTEGER | Input form |
| `glucose` | NUMERIC(6,2) | Input form |
| `blood_pressure` | NUMERIC(6,2) | Input form |
| `skin_thickness` | NUMERIC(6,2) | Input form |
| `insulin` | NUMERIC(8,2) | Input form |
| `bmi` | NUMERIC(5,2) | Input form |
| `diabetes_pedigree_function` | NUMERIC(6,3) | Input form |
| `age` | INTEGER | Input form |
| `mode` | VARCHAR(10) | `basic` atau `advance` |
| `model_used` | VARCHAR(20) | `SVM`, `KNN`, `Decision Tree`, `MLP` |
| `prediction` | INTEGER | `0` (Negatif) atau `1` (Positif) |
| `prediction_label` | VARCHAR(30) | Teks hasil prediksi |
| `confidence` | NUMERIC(5,4) | Nilai 0.0–1.0, bisa NULL untuk SVM lama |

Setiap kali user klik "Prediksi Sekarang", satu baris baru ditambahkan ke tabel ini.

---

## Arsitektur Web Application

```
Browser (HTML + Tailwind + TypeScript)
    │
    │  POST /api/predict  (JSON input)
    │  GET  /api/history  (query params: limit)
    ▼
FastAPI Backend (Python)
    │
    ├── app/ml.py
    │   ├── Load scaler.sav  (StandardScaler)
    │   ├── Load model_xxx.sav
    │   ├── scaler.transform(input)
    │   └── model.predict() + predict_proba()
    │
    └── app/database.py
        └── Supabase Client
            └── PostgreSQL (Supabase Cloud)
```

### Alur Prediksi Lengkap

```
1. User isi 8 field di form
2. Klik "Prediksi Sekarang"
3. app.ts kirim POST /api/predict dengan JSON body
4. FastAPI validasi input dengan Pydantic
5. Tentukan model: Basic → baca best_model.txt → SVM
                   Advance → pakai pilihan user
6. Susun array [pregnancies, glucose, ..., age]
7. scaler.transform(array) → normalisasi
8. model.predict(scaled) → 0 atau 1
9. model.predict_proba(scaled) → confidence
10. Simpan ke Supabase (async, tidak blokir response)
11. Return JSON ke browser
12. Browser tampilkan hasil + refresh riwayat
```

---

## Cara Menjalankan

### Prasyarat
- Python 3.12
- Node.js (untuk compile TypeScript)
- Akun Supabase

### Setup Pertama Kali

```bash
# 1. Install dependencies Python
py -3.12 -m pip install fastapi uvicorn supabase python-dotenv scikit-learn imbalanced-learn joblib pandas numpy

# 2. Generate model .sav (butuh koneksi internet untuk download dataset)
py -3.12 generate_models.py

# 3. Setup Supabase
# - Buat project di supabase.com
# - Import diabetes-app/supabase_schema.sql via SQL Editor

# 4. Isi kredential
cd diabetes-app/backend
copy .env.example .env
# Edit .env: isi SUPABASE_URL dan SUPABASE_KEY

# 5. Jalankan server
py -3.12 -m uvicorn main:app --reload
```

### Akses
- **Web App:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

### Compile TypeScript (jika ada perubahan di app.ts)
```bash
cd diabetes-app/frontend
tsc
```
