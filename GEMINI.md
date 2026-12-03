# Project Rules: DAMA-DMBOK Credit Risk & Portfolio Optimization Engine

## Tech Stack & Environment
- Gunakan Python 3.10+ di dalam virtual environment `.venv`.
- Gunakan DuckDB (`warehouse/credit_engine.duckdb`) sebagai embedded data warehouse dan feature store.
- Gunakan Scikit-Learn, LightGBM, SciPy (`linprog`), FastAPI, dan OpenPyXL.

## DAMA-DMBOK & CRISP-DM Governance Standards
- Data Security: Wajib melakukan salted SHA-256 hashing pada seluruh kolom PII (`nik`, `full_name`, `phone_number`) sebelum disimpan ke tabel analitik.
- Data Quality: Wajib menghitung 6 dimensi kualitas data ke tabel `gov_dq_scorecard` dan memblokir proses training ML jika skor rata-rata < 95.0%.
- Metadata: Seluruh definisi fitur, klasifikasi PII, dan ambang batas risiko wajib mengacu pada `metadata/data_catalog.yaml`.
- Modeling & Optimization: Terapkan alur CRISP-DM yang membandingkan model baseline (Logistic Regression) dengan LightGBM secara deterministik tanpa data leakage, lalu pisahkan prediksi probabilitas (PD) dari mesin optimasi alokasi modal (SciPy).
- Serving: Dukung mode FastAPI lokal sekaligus ekspor statis (`app/site/index.html` + `data.json`) agar siap di-deploy ke Vercel.
