-- ============================================================
-- Diabetes Prediction App - Supabase Schema
-- Import file ini di: Supabase Dashboard > SQL Editor > Run
-- ============================================================

CREATE TABLE IF NOT EXISTS predictions (
    id                        UUID          DEFAULT gen_random_uuid() PRIMARY KEY,
    created_at                TIMESTAMPTZ   DEFAULT NOW(),

    -- Input form
    pregnancies               INTEGER       NOT NULL,
    glucose                   NUMERIC(6,2)  NOT NULL,
    blood_pressure            NUMERIC(6,2)  NOT NULL,
    skin_thickness            NUMERIC(6,2)  NOT NULL,
    insulin                   NUMERIC(8,2)  NOT NULL,
    bmi                       NUMERIC(5,2)  NOT NULL,
    diabetes_pedigree_function NUMERIC(6,3) NOT NULL,
    age                       INTEGER       NOT NULL,

    -- Hasil prediksi
    mode                      VARCHAR(10)   NOT NULL CHECK (mode IN ('basic', 'advance')),
    model_used                VARCHAR(20)   NOT NULL CHECK (model_used IN ('SVM', 'KNN', 'Decision Tree', 'MLP')),
    prediction                INTEGER       NOT NULL CHECK (prediction IN (0, 1)),
    prediction_label          VARCHAR(30)   NOT NULL,
    confidence                NUMERIC(5,4)
);

-- Index untuk query riwayat terbaru
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);
