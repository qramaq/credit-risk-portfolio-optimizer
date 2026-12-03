# DAMA-DMBOK Credit Risk & Loan Portfolio Optimization Engine

Mesin tata kelola data, prediksi risiko kredit (*Probability of Default*), dan optimasi alokasi modal portofolio kredit berbasis Python, DuckDB, LightGBM, dan SciPy (`linprog` HiGHS MILP).

Dokumentasi teknis lengkap tersedia di [`docs/PRD_AND_ARCHITECTURE.md`](docs/PRD_AND_ARCHITECTURE.md) dan [`docs/DAMA_DMBOK_DATA_SPEC.md`](docs/DAMA_DMBOK_DATA_SPEC.md).

---

## 1. Ringkasan Masalah Bisnis & Solusi

Penyaluran kredit perbankan menghadapi kendala *capital rationing*: total permintaan kredit dari **400 pengajuan baru** mencapai **Rp 153,642 Miliar** (`Rp 153.642.000.000`), sementara pagu anggaran modal yang tersedia dibatasi maksimal **Rp 50 Miliar** (`Rp 50.000.000.000`) dengan batas toleransi rata-rata tertimbang gagal bayar (*Weighted Expected NPL*) portofolio maksimal **3,50%**.

Sistem ini memisahkan keputusan kredit ke dalam tiga tahap terintegrasi yang dikendalikan oleh [`metadata/data_catalog.yaml`](metadata/data_catalog.yaml):
1. **Tata Kelola Data DAMA-DMBOK:** Melakukan *column-scoped salted SHA-256 masking* pada seluruh kolom PII (`nik`, `full_name`, `phone_number`) sebelum data masuk ke warehouse, lalu mengevaluasi 6 dimensi kualitas data dengan *hard gate* minimal `95,0%` sebelum pelatihan model ML diizinkan.
2. **Prediksi Risiko Kredit CRISP-DM:** Melatih dan membandingkan model *baseline* (`LogisticRegression_Baseline`) terhadap model utama (`LightGBM_Champion`) menggunakan pemisahan *stratified* 80/20 tanpa *data leakage*, kemudian memprediksi probabilitas gagal bayar (`pd_score`) dan menyusun valuasi ekonomi per pengajuan (NII, Opex, Expected Loss, Expected Net Profit, RAROC).
3. **Optimasi Alokasi Modal MILP:** Menyelesaikan masalah optimasi biner (`APPROVED` / `REJECTED`) menggunakan `scipy.optimize.linprog` (solver HiGHS, `integrality=1`) untuk memaksimalkan total *Expected Net Profit* di bawah batas modal Rp 50 Miliar dan batas NPL `<= 3,50%`, serta mensimulasikan kurva *Efficient Frontier* pada 8 titik batas NPL (`1,5%` hingga `5,0%`).

---

## 2. Arsitektur Sistem & Struktur 4 Layer DuckDB

```mermaid
flowchart LR
    CAT["metadata/data_catalog.yaml"] --> ING["data_pipeline/ (Salted SHA-256 + 6-Dim DQ Gate)"]
    ING --> DW["DuckDB dw_* & gov_* (0 Raw PII, DQ 99.9962%)"]
    DW -->|"Gate >= 95.0%"| ML["ml_engine/ (80/20 Split: LR vs LightGBM)"]
    ML --> SC["ml_application_scores (400 PD + Ekonomi)"]
    SC --> OPT["optimizer/ (SciPy HiGHS MILP + 8-Titik Frontier)"]
    OPT --> MART["DuckDB mart_* (Allocation, Frontier, Summary)"]
    MART --> XLSX["reports/optimal_loan_portfolio.xlsx (5 Sheets)"]
    MART --> SERVE["app/api.py (FastAPI) & app/site/ (Static Vercel)"]
```

Seluruh data persisten disimpan dalam embedded data warehouse [`warehouse/credit_engine.duckdb`](warehouse/credit_engine.duckdb) yang terbagi ke dalam 4 layer logis (total 9 tabel):

| Layer | Nama Tabel DuckDB | Peran & Isi Utama |
| :--- | :--- | :--- |
| **Analytical DW (`dw_`)** | `dw_loans_historical`, `dw_loan_applications` | Menyimpan `1.600` data kredit historis berlabel `is_default` dan `400` pengajuan baru tanpa label target. Seluruh kolom PII mentah telah diganti dengan `nik_hash`, `full_name_hash`, dan `phone_number_hash`. |
| **Governance (`gov_`)** | `gov_dq_scorecard`, `gov_pii_audit_log`, `gov_model_registry` | Menyimpan skor 6 dimensi Data Quality, bukti audit 0 PII mentah + 100% format SHA-256 64-hex, serta catatan metrik perbandingan `LogisticRegression_Baseline` vs `LightGBM_Champion`. |
| **ML Score Store (`ml_`)** | `ml_application_scores` | Menyimpan hasil prediksi `pd_score`, `risk_grade` (`A` hingga `E`), `lgd_rate`, `net_interest_income_idr`, `opex_cost_idr`, `expected_loss_idr`, `expected_net_profit_idr`, dan `raroc_pct` untuk 400 pengajuan baru. |
| **Decision Mart (`mart_`)** | `mart_portfolio_allocation`, `mart_efficient_frontier`, `mart_executive_summary` | Menyimpan keputusan alokasi biner (`APPROVED`/`REJECTED`) pada kebijakan aktif, simulasi 8 titik *Efficient Frontier* (`1,5%` sampai `5,0%`), dan 1 baris ringkasan KPI eksekutif untuk laporan Excel dan UI. |

---

## 3. Hasil Benchmark & Keputusan Terverifikasi

Seluruh angka di bawah ini diambil langsung dari eksekusi pipeline pada [`warehouse/credit_engine.duckdb`](warehouse/credit_engine.duckdb) dan terrekonsiliasi 100% dengan [`reports/optimal_loan_portfolio.xlsx`](reports/optimal_loan_portfolio.xlsx).

### A. Tata Kelola & Kualitas Data (`gov_dq_scorecard` & `gov_pii_audit_log`)
- **Audit Privasi PII:** `0` kolom PII mentah ditemukan di seluruh tabel DuckDB; `100,00%` kolom hash memenuhi format SHA-256 64-hex.
- **Skor Rata-Rata DQ:** **`99,9962%`** (lolos *hard gate* `>= 95,0%` dengan `gate_passed = TRUE`):
  - `Completeness`: `99,98%` (`47.589 / 47.600` sel)
  - `Uniqueness`: `100,00%` (`2.400 / 2.400`)
  - `Validity`: `100,00%` (`42.000 / 42.000`)
  - `Consistency`: `100,00%` (`8.000 / 8.000`)
  - `Accuracy`: `100,00%` (`3.601 / 3.601`)
  - `Timeliness`: `100,00%` (`4.000 / 4.000`)

### B. Evaluasi Model ML CRISP-DM (`gov_model_registry`)
Evaluasi menggunakan pemisahan *stratified* 80/20 (`1.280` data latih / `320` data uji identik) sebelum *imputation*, *scaling*, dan *one-hot encoding*:

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | Test PR-AUC | Test Brier Score | Test KS Statistic | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `LogisticRegression_Baseline` | 0,9174 | 0,9003 | 0,7449 | 0,0786 | 0,6468 | Baseline |
| **`LightGBM_Champion`** | 0,9012 | **0,9121** | **0,7521** | 0,0841 | **0,6644** | **Champion** |

### C. Hasil Optimasi MILP HiGHS (`mart_executive_summary` & `mart_efficient_frontier`)
- **Kredit Disetujui:** `164` dari `400` pengajuan (`236` ditolak).
- **Modal Dialokasikan:** `Rp 49.999.000.000` (`99,998%` dari pagu `Rp 50.000.000.000`).
- **Weighted Expected NPL:** **`3,1013%`** (berhenti pada titik saturasi optimal di bawah batas `3,50%`).
- **Expected Net Profit:** **`Rp 3.767.641.724`** (`Rp 3,767 Miliar`), dengan **Expected Loss** `Rp 494.950.999` dan **Portfolio RAROC** `7,54%`.
- **Titik Saturasi Efficient Frontier:** Pada simulasi 8 titik (`1,5%` hingga `5,0%`), profit meningkat dari `Rp 3,495 Miliar` (NPL `1,5%`) hingga mencapai optimum global `Rp 3,768 Miliar` pada NPL `3,1013%`. Pelonggaran batas NPL di atas `3,5%` tidak mengubah komposisi portofolio karena pinjaman dengan PD lebih tinggi memiliki *Expected Net Profit* lebih rendah akibat lonjakan *Expected Loss*.

---

## 4. Glosarium Lintas-Domain (10 Istilah Kunci)

| Istilah | Bidang | Penjelasan Singkat & Konteks Proyek |
| :--- | :--- | :--- |
| **DAMA-DMBOK** | Data Governance | Kerangka standar manajemen data (*Data Management Body of Knowledge*). Dalam proyek ini diterapkan melalui pilar Data Security, Data Quality, Reference Data, Metadata Catalog, dan Data Warehousing. |
| **Salted SHA-256 PII Masking** | Data Security | Teknik *hashing* satu arah dengan penambahan kunci rahasia (*salt*) per kolom sebelum data disimpan. Kolom `nik`, `full_name`, dan `phone_number` dihapus dari memori setelah diubah menjadi hash 64-hex di DuckDB. |
| **Data Quality Hard Gate** | Data Quality | Mekanisme penghenti otomatis (*circuit breaker*) pada pipeline data. Jika rata-rata skor 6 dimensi DQ di `gov_dq_scorecard` turun di bawah `95,0%`, `DataQualityGateError` memblokir proses pelatihan ML. |
| **CRISP-DM & Data Leakage** | Machine Learning | Standar alur pemodelan data (*Cross-Industry Standard Process for Data Mining*). Pemisahan data latih/uji (`1.280/320`) dilakukan sebelum *imputation* dan *scaling* agar informasi set uji tidak bocor ke proses pelatihan. |
| **PD (Probability of Default)** | Credit Risk | Estimasi probabilitas seorang debitur gagal membayar kewajiban kreditnya dalam rentang waktu tertentu. Dihasilkan oleh `LightGBM_Champion` pada rentang `0` hingga `1` untuk setiap pengajuan baru. |
| **LGD (Loss Given Default)** | Credit Risk | Persentase kerugian bersih terhadap eksposur kredit apabila debitur mengalami gagal bayar, setelah memperhitungkan pemulihan agunan (`DEPOSIT: 10%`, `PROPERTY: 25%`, `VEHICLE: 35%`, `UNSECURED: 55%`). |
| **NPL (Non-Performing Loan)** | Perbankan | Kredit bermasalah atau gagal bayar. Dalam proyek ini, rata-rata tertimbang proyeksi NPL seluruh portofolio yang disetujui dibatasi maksimal `3,50%` dari total modal yang dialokasikan. |
| **RAROC (Risk-Adjusted Return on Capital)** | Perbankan | Rasio imbal hasil bersih setelah dikurangi biaya dana, biaya operasional, dan *Expected Loss* terhadap total modal yang dialokasikan (`Expected Net Profit / Allocated Capital`). Portofolio aktif mencapai `7,54%`. |
| **MILP (Mixed-Integer Linear Programming)** | Operations Research | Metode optimasi matematis dengan variabel keputusan bilangan bulat (`x_i` bernilai `0` atau `1`). Solver HiGHS pada `scipy.optimize.linprog` memilih kombinasi kredit utuh tanpa pembiayaan parsial. |
| **Efficient Frontier** | Manajemen Portofolio | Kurva yang memetakan laba bersih ekspektasian maksimal untuk setiap tingkat batas risiko NPL (`1,5%` hingga `5,0%`), membantu komite kredit memilih titik keseimbangan risiko dan imbal hasil. |

---

## 5. Panduan Instalasi Lokal & Arsitektur Dual-Mode

### A. Instalasi & Eksekusi Pipeline
Pastikan Python 3.10+ tersedia (teruji pada Python 3.14.7 di Windows):

```powershell
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Instal seluruh dependensi
pip install -r requirements.txt

# 3. Jalankan pipeline end-to-end (Ingesti -> DQ Gate -> ML -> MILP -> Excel)
python -m pipeline.run_all

# 4. Bangun snapshot statis untuk deployment Vercel (data.json + salinan Excel)
python -m app.build_static_snapshot

# 5. Jalankan seluruh suite pengujian audit DAMA-DMBOK & API (11/11 passed)
pytest tests/test_dama_audit.py tests/test_api_and_snapshot.py -v
```

### B. Menjalankan Server FastAPI Lokal
```powershell
uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
```
Buka `http://127.0.0.1:8000` untuk mengakses antarmuka **Banking Control Tower**, atau `http://127.0.0.1:8000/docs` untuk dokumentasi interaktif OpenAPI.

### C. Arsitektur Dual-Mode (Live FastAPI vs. Static Vercel)
Antarmuka [`app/site/index.html`](app/site/index.html) mendeteksi lingkungan eksekusi secara otomatis saat halaman dimuat:

| Aspek | Mode Live FastAPI (`app/api.py`) | Mode Static Vercel (`app/site/` + `vercel.json`) |
| :--- | :--- | :--- |
| **Sumber Data** | Membaca langsung `warehouse/credit_engine.duckdb` via `GET /api/overview`. | Membaca snapshot statis `app/site/data.json` (bebas PII mentah). |
| **Simulasi Portofolio** | Menjalankan ulang solver `scipy.optimize.linprog` (HiGHS MILP) secara real-time via `POST /api/simulate-portfolio`. | Menjalankan solver *knapsack-NPL* di sisi browser atas 400 baris `data.json` (kebijakan default Rp 50M / 3,5% identik 100% dengan MILP DuckDB). |
| **Credit Scoring Baru** | Memprediksi PD langsung dengan `models/champion_model.joblib` (LightGBM) via `POST /api/score-borrower`. | Menghitung PD di browser menggunakan koefisien terkalibrasi `LogisticRegression_ClientSnapshot` dan kalkulator anuitas JS. |
| **Ekspor Excel** | Mengunduh `optimal_loan_portfolio.xlsx` atau membentuk file `.xlsx` dinamis sesuai slider via `GET /api/export-excel`. | Mengunduh salinan statis `app/site/optimal_loan_portfolio.xlsx`. |
