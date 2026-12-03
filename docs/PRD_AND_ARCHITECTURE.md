# Product Requirements & Technical Architecture Specification
**Proyek:** DAMA-DMBOK Credit Risk & Loan Portfolio Optimization Engine  
**Versi:** 1.0.0 (Gelombang 1 — Core Data, Governance, ML & Optimization Engine)  
**Sumber Kebenaran Konfigurasi:** [`metadata/data_catalog.yaml`](../metadata/data_catalog.yaml)  
**Data Warehouse:** [`warehouse/credit_engine.duckdb`](../warehouse/credit_engine.duckdb)  

---

## 1. Ringkasan Eksekutif & Latar Belakang Masalah Kredit Perbankan

Dalam penyaluran kredit perbankan ritel dan komersial, keputusan persetujuan pinjaman berbasis *credit scoring* tunggal sering gagal memaksimalkan imbal hasil portofolio ketika dihadapkan pada dua kendala struktural:
1. **Keterbatasan Modal (Capital Rationing):** Total permintaan kredit dari pengajuan baru jauh melampaui pagu anggaran penyaluran. Pada dataset aktif saat ini, **400 pengajuan baru** meminta total modal **Rp 153.642.000.000**, sementara batas anggaran penyaluran ditetapkan sebesar **Rp 50.000.000.000**.
2. **Batas Risiko Gagal Bayar (NPL Appetite):** Bank wajib menjaga rata-rata tertimbang proyeksi gagal bayar (*Weighted Expected NPL*) seluruh portofolio yang disetujui agar tidak melampaui batas selera risiko **3,50%** (`0.035`), sembari memaksimalkan laba bersih ekspektasian (*Expected Net Profit*).
3. **Kepatuhan Tata Kelola Data & Privasi:** Pemrosesan data identitas debitur (`nik`, `full_name`, `phone_number`) wajib bebas dari kebocoran PII mentah ke lapisan analitik (selaras dengan prinsip UU PDP & DAMA-DMBOK), serta kualitas data wajib memenuhi ambang batas kuantitatif sebelum melatih model risiko.

Untuk menjawab ketiga masalah tersebut, sistem ini **memisahkan secara tegas** antara:
- **Prediksi Probabilitas Gagal Bayar (PD)** oleh mesin *Machine Learning* berbasis CRISP-DM (`ml_engine/`), dan
- **Keputusan Alokasi Modal Biner (`APPROVED`/`REJECTED`)** oleh mesin optimasi *Mixed-Integer Linear Programming* (`optimizer/portfolio_lp.py`) menggunakan `scipy.optimize.linprog` (solver HiGHS).

---

## 2. Persona Pengguna & Kebutuhan Produk

### 2.1 Persona Utama: Credit Risk Manager
- **Tujuan:** Menentukan daftar pengajuan kredit optimal yang dapat didanai dalam batas modal Rp 50 Miliar dengan Weighted NPL <= 3,5%, serta mengevaluasi trade-off risiko-imbal hasil melalui kurva *Efficient Frontier*.
- **Kebutuhan Operasional:**
  - Memastikan hanya data yang lolos audit privasi dan 6 dimensi Data Quality (`>= 95,0%`) yang digunakan untuk melatih model.
  - Melihat perbandingan objektif antara model *baseline* (`LogisticRegression_Baseline`) dan model utama (`LightGBM_Champion`) pada set uji yang identik.
  - Mendapatkan daftar keputusan tegas per pengajuan (`APPROVED` / `REJECTED`) beserta alasan penolakan yang terklasifikasi dan laporan multi-sheet Excel yang siap diaudit Komite Kredit.

### 2.2 Stakeholder Sekunder
- **Model Risk Validator:** Memverifikasi tidak adanya *data leakage* pada pipeline CRISP-DM dan merekonsiliasi metrik di `gov_model_registry`.
- **Komite Kredit / Eksekutif:** Meninjau KPI agregat di `mart_executive_summary` dan kurva *Efficient Frontier* (8 titik NPL 1,5%–5,0%).

### 2.3 Kebutuhan Fungsional & Non-Fungsional

| Kode | Kategori | Spesifikasi Terukur | Implementasi Kode |
| :--- | :--- | :--- | :--- |
| **FR-01** | Data Security | 0 kolom PII mentah di seluruh tabel DuckDB; 100% hash SHA-256 64-hex | `data_pipeline/security.py` |
| **FR-02** | Data Quality Gate | Evaluasi 6 dimensi DAMA-DMBOK ke `gov_dq_scorecard`; blokir ML jika `< 95,0%` | `data_pipeline/dq_engine.py` |
| **FR-03** | CRISP-DM Modeling | Stratified split 80/20 (`1.280` train / `320` test) sebelum preprocessing; bandingkan LR vs LightGBM | `ml_engine/train_evaluate.py` |
| **FR-04** | MILP Optimization | Keputusan biner `x_i ∈ {0, 1}` dengan batas modal Rp 50 M dan NPL `<= 3,5%` | `optimizer/portfolio_lp.py` |
| **FR-05** | Efficient Frontier | Simulasi 8 titik NPL (`1,5%`–`5,0%`) dengan profit monotonik tidak menurun | `optimizer/portfolio_lp.py` |
| **FR-06** | Reporting & Audit | Ekspor 5 sheet ke `reports/optimal_loan_portfolio.xlsx` cocok 100% dengan DuckDB | `optimizer/export_excel.py` |
| **NFR-01** | Determinisme | Reproduksi identik antar eksekusi (`random_seed: 42`, `deterministic: True`) | `metadata/data_catalog.yaml` |
| **NFR-02** | Decoupled Serving | Tabel `mart_*` & `gov_*` di DuckDB siap dikonsumsi FastAPI & ekspor statis Gelombang 2 | `warehouse/credit_engine.duckdb` |

---

## 3. Aturan Bisnis & Parameter Kebijakan (`metadata/data_catalog.yaml`)

Seluruh modul membaca parameter kebijakan dari satu sumber kebenaran di `metadata/data_catalog.yaml` melalui `metadata/catalog_loader.py`:

1. **Kebijakan Alokasi Portofolio (`optimization`):**
   - `max_capital_idr`: `50.000.000.000` (Rp 50 Miliar).
   - `max_npl_rate`: `0.035` (3,50% Weighted Expected Default Rate).
   - `integrality`: `1` (keputusan biner tegas per kredit, tanpa pembiayaan parsial).
   - `mip_rel_gap`: `0.0` (optimalitas global HiGHS).
   - `frontier_npl_points`: `[0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]`.
2. **Kebijakan Risk Grading (`modeling.risk_grades`):**
   - **Grade A:** `PD < 0.02` (`< 2,00%`)
   - **Grade B:** `0.02 <= PD < 0.04` (`2,00% – < 4,00%`)
   - **Grade C:** `0.04 <= PD < 0.07` (`4,00% – < 7,00%`)
   - **Grade D:** `0.07 <= PD < 0.12` (`7,00% – < 12,00%`)
   - **Grade E:** `PD >= 0.12` (`>= 12,00%`)
3. **Parameter Ekonomi Pinjaman (`economics`):**
   - `cost_of_funds_annual`: `0.055` (5,50% per tahun atas saldo pokok amortisasi rata-rata).
   - `opex_rate`: `0.010` (1,00% per tahun atas pokok pinjaman).
   - `lgd_by_collateral` (*Loss Given Default* berdasarkan jenis agunan):
     - `DEPOSIT`: `0.10` (10%)
     - `PROPERTY`: `0.25` (25%)
     - `VEHICLE`: `0.35` (35%)
     - `UNSECURED`: `0.55` (55%)

---

## 4. Arsitektur Sistem 4 Lapis & Diagram End-to-End

Sistem dibangun dengan arsitektur 4 lapis modular yang diorkestrasi oleh `pipeline/run_all.py`:

- **Lapis 1 — Metadata & Governance Control Plane (`metadata/`):** `data_catalog.yaml` dan `catalog_loader.py` mendefinisikan skema fitur, batas domain validitas, kolom PII, aturan DQ, hiperparameter ML, dan parameter optimasi.
- **Lapis 2 — Data Ingestion, Security & DQ Gate (`data_pipeline/`):** `generator.py` membangkitkan 1.600 data historis dan 400 pengajuan baru secara deterministik; `security.py` melakukan *column-scoped salted SHA-256 hashing* dan mengaudit 0 PII mentah di DuckDB (`gov_pii_audit_log`); `dq_engine.py` mengevaluasi 6 dimensi DQ (`gov_dq_scorecard`) dan memberlakukan *hard gate* `< 95,0%` (`DataQualityGateError`).
- **Lapis 3 — CRISP-DM Credit Scoring Engine (`ml_engine/`):** `preprocessing.py` melakukan stratified split 80/20 sebelum transformasi fitur; `train_evaluate.py` melatih dan membandingkan `LogisticRegression_Baseline` vs `LightGBM_Champion` (`gov_model_registry`), lalu menyimpan pipeline pemenang ke `models/champion_model.joblib`; `score.py` menghitung `pd_score`, `risk_grade`, dan valuasi ekonomi 400 pengajuan ke `ml_application_scores`.
- **Lapis 4 — Capital Optimization & Reporting (`optimizer/`):** `economics.py` menghitung NII, Opex, EL, Expected Net Profit, dan RAROC; `portfolio_lp.py` menyelesaikan optimasi MILP aktif dan simulasi 8 titik *Efficient Frontier* ke tabel `mart_*`; `export_excel.py` menghasilkan `reports/optimal_loan_portfolio.xlsx` (5 sheet + grafik) langsung dari DuckDB.

```mermaid
flowchart TD
    CAT["Lapis 1: metadata/data_catalog.yaml (Single Source of Truth)"] --> GEN
    CAT --> SEC
    CAT --> DQ
    CAT --> ML
    CAT --> OPT

    subgraph L2["Lapis 2: Data Ingestion, Security & DQ Gate"]
        GEN["data_pipeline/generator.py (1.600 Historis + 400 Pengajuan)"] --> SEC["data_pipeline/security.py (Salted SHA-256 & Drop PII Mentah)"]
        SEC --> ING["data_pipeline/ingest.py (Load dw_loans_historical & dw_loan_applications)"]
        ING --> AUDIT["gov_pii_audit_log (0 Raw PII, 100% 64-hex)"]
        ING --> DQ["data_pipeline/dq_engine.py (6 Dimensi DQ -> gov_dq_scorecard)"]
        DQ --> GATE{"Hard Gate: overall_dq_score >= 95.0%?"}
        GATE -- "Tidak (< 95.0%)" --> ABORT["Blokir ML Training (DataQualityGateError)"]
    end

    subgraph L3["Lapis 3: CRISP-DM Credit Scoring Engine"]
        GATE -- "Ya (99.9962%)" --> SPLIT["ml_engine/preprocessing.py (Stratified Split 80/20: 1280 Train / 320 Test)"]
        SPLIT --> TRAIN["ml_engine/train_evaluate.py (LR Baseline vs LightGBM + 5-Fold CV Train-Only)"]
        TRAIN --> REG["gov_model_registry & models/champion_model.joblib"]
        REG --> SCORE["ml_engine/score.py (PD Scoring 400 Pengajuan -> ml_application_scores)"]
    end

    subgraph L4["Lapis 4: Capital Optimization & Reporting"]
        SCORE --> ECON["optimizer/economics.py (Anuitas NII, Opex, EL, Expected Net Profit, RAROC)"]
        ECON --> OPT["optimizer/portfolio_lp.py (SciPy linprog HiGHS MILP: Cap Rp 50M, NPL <= 3.5%)"]
        OPT --> MART["DuckDB Marts (mart_portfolio_allocation, mart_efficient_frontier, mart_executive_summary)"]
        MART --> XLSX["optimizer/export_excel.py -> reports/optimal_loan_portfolio.xlsx (5 Sheets)"]
    end
```

---

## 5. Alur CRISP-DM Deterministik Tanpa Data Leakage

1. **Verifikasi Gate Pra-Pelatihan:** `train_and_evaluate_models()` memanggil `assert_dq_gate_passed(con, catalog)` terlebih dahulu untuk memastikan `gov_dq_scorecard` memiliki `gate_passed = TRUE` dan `overall_dq_score >= 95.0%`.
2. **Pemisahan Sebelum Transformasi:** `split_train_test()` membagi 1.600 baris `dw_loans_historical` menjadi **1.280 data latih** (`80%`) dan **320 data uji** (`20%`) secara *stratified* (`random_state=42`) **sebelum** `SimpleImputer`, `StandardScaler`, atau `OneHotEncoder` di-fit.
3. **Enkapsulasi Pipeline & Kalibrasi Prior:** Seluruh *preprocessing* dibungkus dalam `ColumnTransformer` di dalam `sklearn.pipeline.Pipeline`. Baik `LogisticRegression_Baseline` maupun `LightGBM_Champion` menggunakan *natural class priors* (tanpa `class_weight="balanced"`) agar probabilitas PD tetap terkalibrasi untuk perhitungan *Expected Loss* dan batas NPL 3,5%.
4. **Penyetelan Threshold Tanpa Test Leakage:** Ambang klasifikasi F1 dipilih menggunakan prediksi *out-of-fold* pada data latih (`cross_val_predict` 5-fold `StratifiedKFold`), bukan pada `X_test`.
5. **Hasil Evaluasi Identik (`gov_model_registry`):**

| Model | Train / Test Rows | CV ROC-AUC (5-Fold) | Test ROC-AUC | Test PR-AUC | Test Brier Score | Test KS Statistic | Test F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression_Baseline` | 1.280 / 320 | 0,9174 | 0,9003 | 0,7449 | 0,0786 | 0,6468 | — | Baseline |
| **`LightGBM_Champion`** | 1.280 / 320 | 0,9012 | **0,9121** | **0,7521** | 0,0841 | **0,6644** | — | **Champion** |

*(Catatan: `LightGBM_Champion` dipilih sebagai Champion berdasarkan `test_roc_auc` tertinggi dengan tie-breaker `-test_brier_score`, kemudian di-refit secara deterministik pada 1.600 baris historis ke `models/champion_model.joblib` untuk melakukan scoring PD pada 400 pengajuan baru.)*

---

## 6. Formulasi Matematis MILP & Analisis Titik Saturasi Efficient Frontier

### 6.1 Valuasi Ekonomi Tingkat Pinjaman (`optimizer/economics.py`)
Untuk setiap pengajuan kredit $i \in \{1, \dots, 400\}$ dengan pokok $L_i$, bunga tahunan $r_i$, tenor $n_i$ bulan, suku bunga bulanan $r_{m,i} = r_i / 12$, dan prediksi probabilitas gagal bayar $\text{PD}_i$:

$$\text{PMT}_i = \frac{L_i \cdot r_{m,i}}{1 - (1 + r_{m,i})^{-n_i}}, \qquad \text{GrossInterest}_i = n_i \cdot \text{PMT}_i - L_i$$

$$\text{FundingCost}_i = \bar{B}_i \cdot c_{\text{fund}} \cdot \frac{n_i}{12}, \qquad \text{NII}_i = \text{GrossInterest}_i - \text{FundingCost}_i$$

$$\text{EL}_i = \text{PD}_i \cdot \text{LGD}_i \cdot L_i, \qquad \text{Opex}_i = c_{\text{ops}} \cdot L_i \cdot \frac{n_i}{12}$$

$$\mathbb{E}[\text{Profit}_i] = (1 - \text{PD}_i) \cdot \text{NII}_i - \text{EL}_i - \text{Opex}_i$$

dengan $\bar{B}_i$ adalah rata-rata saldo pokok sepanjang jadwal amortisasi bulanan, $c_{\text{fund}} = 0.055$, dan $c_{\text{ops}} = 0.010$.

### 6.2 Formulasi MILP Biner (`optimizer/portfolio_lp.py`)
Menggunakan `scipy.optimize.linprog` (`method="highs"`, `integrality=1`, `mip_rel_gap=0.0`):

$$\min_{x \in \{0,1\}^{400}} \sum_{i=1}^{400} \big(-\mathbb{E}[\text{Profit}_i]\big) \cdot x_i$$

dengan dua batasan keras (*hard constraints*):
1. **Batas Modal Maksimal ($B = \text{Rp } 50.000.000.000$):**
   $$\sum_{i=1}^{400} L_i \cdot x_i \le B$$
2. **Batas Weighted Expected NPL ($\tau = 0.035$), dilinearisasi secara eksak:**
   $$\frac{\sum_{i=1}^{400} L_i \cdot \text{PD}_i \cdot x_i}{\sum_{i=1}^{400} L_i \cdot x_i} \le \tau \iff \sum_{i=1}^{400} L_i \cdot (\text{PD}_i - \tau) \cdot x_i \le 0$$

### 6.3 Hasil Kebijakan Aktif & Temuan Titik Saturasi 3,101% NPL

Pada kebijakan aktif ($\tau = 3,50\%$), solver HiGHS menghasilkan:
- **Kredit Disetujui:** `164 / 400` pengajuan (`236` ditolak).
- **Modal Dialokasikan:** `Rp 49.999.000.000` (utilisasi `99,998%`, `<= Rp 50 M`).
- **Weighted Expected NPL:** `3,1013%` (`<= 3,50%`).
- **Total Expected Net Profit:** `Rp 3.767.641.724` | **Total Expected Loss:** `Rp 494.950.999` | **Portfolio RAROC:** `7,5354%`.

Simulasi 8 titik *Efficient Frontier* (`mart_efficient_frontier`):

| Titik | Batas NPL ($\tau$) | Kredit Disetujui | Modal Dialokasikan (IDR) | Weighted NPL Tercapai | Expected Net Profit (IDR) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1,5% | 148 | Rp 49.996.000.000 | 1,500% | Rp 3.494.880.370 | Terkendala NPL |
| 2 | 2,0% | 160 | Rp 49.998.000.000 | 2,000% | Rp 3.671.484.207 | Terkendala NPL |
| 3 | 2,5% | 164 | Rp 49.999.000.000 | 2,500% | Rp 3.742.121.300 | Terkendala NPL |
| 4 | 3,0% | 162 | Rp 50.000.000.000 | 2,989% | Rp 3.766.594.348 | Mendekati Saturasi |
| **5** | **3,5%** | **164** | **Rp 49.999.000.000** | **3,101%** | **Rp 3.767.641.724** | **Kebijakan Aktif (Saturasi)** |
| 6 | 4,0% | 164 | Rp 49.999.000.000 | 3,101% | Rp 3.767.641.724 | Saturasi |
| 7 | 4,5% | 164 | Rp 49.999.000.000 | 3,101% | Rp 3.767.641.724 | Saturasi |
| 8 | 5,0% | 164 | Rp 49.999.000.000 | 3,101% | Rp 3.767.641.724 | Saturasi |

**Makna Ekonomi Titik Saturasi 3,101% NPL:**
1. Pada rentang $\tau \in [1,5\%, 3,0\%]$, kendala NPL bersifat *binding* (aktif membatasi pilihan kredit ber-yield tinggi yang memiliki PD menengah), sehingga pelonggaran $\tau$ meningkatkan laba bersih portofolio dari Rp 3,495 Miliar menjadi Rp 3,767 Miliar.
2. Pada **$\tau \ge 3,5\%$** (`3,5%` hingga `5,0%`), kendala NPL menjadi *non-binding* karena portofolio pemaksimal profit global di dalam anggaran Rp 50 Miliar sudah tercapai pada **Weighted NPL = 3,1013%** (`164` kredit, utilisasi modal `99,998%`).
3. Menukar kredit terpilih dengan pengajuan ber-PD lebih tinggi (> 3,101%) tidak lagi menguntungkan secara ekonomi karena kenaikan *Expected Loss* ($\text{PD}_i \cdot \text{LGD}_i \cdot L_i$) dan reduksi NII oleh faktor $(1 - \text{PD}_i)$ menggerus *Expected Net Profit* di bawah Rp 3,768 Miliar. Dengan demikian, kebijakan **3,50% NPL** secara alami memberikan ruang aman risiko (*risk buffer*) sebesar **39,87 bps** di bawah pagu kebijakan tanpa mengorbankan satu rupiah pun laba optimal.
