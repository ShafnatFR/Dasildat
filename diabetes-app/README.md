# Diabetes Prediction App

Web app prediksi diabetes berbasis Machine Learning.

## Stack
- **Backend**: FastAPI (Python)
- **Frontend**: HTML + Tailwind CSS + TypeScript
- **Database**: Supabase (PostgreSQL)
- **Model**: SVM, KNN, Decision Tree, MLP (file `.sav`)

## Struktur Project
```
diabetes-app/
├── backend/
│   ├── main.py              # Entry point FastAPI
│   ├── .env.example         # Template environment variables
│   └── app/
│       ├── models.py        # Pydantic schemas
│       ├── ml.py            # Load model & prediksi
│       ├── database.py      # Koneksi Supabase
│       └── routes/
│           ├── predict.py   # POST /api/predict
│           └── history.py   # GET  /api/history
├── frontend/
│   ├── index.html
│   ├── app.ts               # TypeScript source
│   └── app.js               # Compiled JS (auto-generated)
└── supabase_schema.sql      # Import ke Supabase
```

## Setup

### 1. Supabase
1. Buat project baru di [supabase.com](https://supabase.com)
2. Buka **SQL Editor** → paste isi `supabase_schema.sql` → **Run**
3. Catat **Project URL** dan **anon key** dari Settings > API

### 2. Environment Variables
```bash
cd backend
copy .env.example .env
# Edit .env, isi SUPABASE_URL dan SUPABASE_KEY
```

### 3. Jalankan Backend
```bash
cd backend
py -3.12 -m uvicorn main:app --reload
```

### 4. Buka Browser
Akses: [http://localhost:8000](http://localhost:8000)

## API Endpoints
| Method | Endpoint        | Deskripsi              |
|--------|-----------------|------------------------|
| POST   | /api/predict    | Prediksi diabetes      |
| GET    | /api/history    | Riwayat prediksi       |
| GET    | /docs           | Dokumentasi API (auto) |

## Mode Prediksi
- **Basic**: otomatis pakai model terbaik (SVM, akurasi 77.49%)
- **Advance**: user pilih model sendiri (SVM / KNN / Decision Tree / MLP)
