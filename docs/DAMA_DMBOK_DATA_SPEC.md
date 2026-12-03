# DAMA-DMBOK Data Specification & Governance Blueprint
**Proyek:** DAMA-DMBOK Credit Risk & Loan Portfolio Optimization Engine  
**Versi:** 1.0.0  
**Data Warehouse:** [`warehouse/credit_engine.duckdb`](../warehouse/credit_engine.duckdb)  
**Metadata Catalog:** [`metadata/data_catalog.yaml`](../metadata/data_catalog.yaml)  

---

## 1. Pemetaan Implementasi 5 Pilar DAMA-DMBOK

| Pilar DAMA-DMBOK | Komponen Implementasi | Bukti Audit & Mekanisme Kontrol |
| :--- | :--- | :--- |
| **1. Data Security** | [`data_pipeline/security.py`](../data_pipeline/security.py) | Normalisasi deterministik (`nik`, `full_name`, `phone_number`) diikuti *column-scoped salted SHA-256* (`SHA256(salt\|col\|normalized)`). Salt diambil dari env `DAMA_PII_SALT` (fallback `default_dev_salt` di katalog). Kolom PII mentah di-`drop` di memori sebelum `INSERT` ke DuckDB, lalu diaudit ulang oleh `audit_duckdb_no_raw_pii()` ke tabel `gov_pii_audit_log` (`0` kolom PII mentah, `100%` format 64-hex). |
| **2. Data Quality** | [`data_pipeline/dq_engine.py`](../data_pipeline/dq_engine.py) | Evaluasi 6 dimensi DAMA-DMBOK (`Completeness`, `Uniqueness`, `Validity`, `Consistency`, `Accuracy`, `Timeliness`) pada `dw_loans_historical` dan `dw_loan_applications`. Hasil ditulis ke `gov_dq_scorecard` **sebelum** pengecekan *hard gate*. Jika `overall_dq_score < 95.0%`, `DataQualityGateError` dilempar dan `assert_dq_gate_passed()` memblokir `ml_engine/train_evaluate.py`. |
| **3. Master & Reference Data** | [`metadata/data_catalog.yaml`](../metadata/data_catalog.yaml) | Mengelola domain enum terkontrol (`employment_status`, `province_tier`, `loan_segment`, `collateral_type`), tabel referensi LGD per agunan (`DEPOSIT: 0.10`, `PROPERTY: 0.25`, `VEHICLE: 0.35`, `UNSECURED: 0.55`), serta ambang batas `risk_grades` A–E. |
| **4. Metadata Management** | [`metadata/catalog_loader.py`](../metadata/catalog_loader.py) | Menyediakan *single source of truth* tervalidasi (`load_catalog()`) untuk definisi fitur numerik/kategorikal, batas domain numerik (`numeric_bounds`), parameter ML, dan batas optimasi. |
| **5. Data Warehousing & BI** | [`warehouse/credit_engine.duckdb`](../warehouse/credit_engine.duckdb) & [`optimizer/export_excel.py`](../optimizer/export_excel.py) | Memisahkan layer tabel DuckDB secara eksplisit (`dw_*` Analytical DW, `gov_*` Governance Audit, `ml_*` Feature/Score Store, `mart_*` Decision Mart) dan memastikan ekspor Excel 5 sheet membaca 100% langsung dari DuckDB. |

### Hasil Audit Data Quality Aktual (`gov_dq_scorecard`)

| Dimensi | Skor (%) | Pemeriksaan Lulus | Total Pemeriksaan | Gate Threshold | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Completeness** | 99,98% | 47.589 | 47.600 | >= 95,00% | PASSED |
| **Uniqueness** | 100,00% | 2.400 | 2.400 | >= 95,00% | PASSED |
| **Validity** | 100,00% | 42.000 | 42.000 | >= 95,00% | PASSED |
| **Consistency** | 100,00% | 8.000 | 8.000 | >= 95,00% | PASSED |
| **Accuracy** | 100,00% | 3.601 | 3.601 | >= 95,00% | PASSED |
| **Timeliness** | 100,00% | 4.000 | 4.000 | >= 95,00% | PASSED |
| **Overall DQ Score** | **99,9962%** | — | — | **>= 95,00%** | **gate_passed = TRUE** |

---

## 2. Entity-Relationship Diagram (ERD) — 9 Tabel Aktual DuckDB

Diagram berikut merepresentasikan seluruh 9 tabel aktual di `warehouse/credit_engine.duckdb` beserta tipe data dan hubungan kuncinya:

```mermaid
erDiagram
    dw_loans_historical {
        VARCHAR loan_id PK
        VARCHAR applicant_id
        VARCHAR nik_hash
        VARCHAR full_name_hash
        VARCHAR phone_number_hash
        BIGINT age
        BIGINT employment_years
        VARCHAR employment_status
        DOUBLE monthly_income_idr
        DOUBLE monthly_debt_idr
        DOUBLE dti_ratio
        BIGINT credit_score_slik
        BIGINT num_existing_loans
        BIGINT past_due_30d_count
        DOUBLE savings_to_loan_ratio
        VARCHAR province_tier
        VARCHAR loan_segment
        VARCHAR collateral_type
        DOUBLE collateral_value_idr
        DOUBLE collateral_coverage_ratio
        DOUBLE loan_amount_idr
        BIGINT tenor_months
        DOUBLE interest_rate_annual
        BIGINT is_default
        VARCHAR origination_date
        VARCHAR ingested_at
        VARCHAR batch_id FK
    }

    dw_loan_applications {
        VARCHAR application_id PK
        VARCHAR applicant_id
        VARCHAR nik_hash
        VARCHAR full_name_hash
        VARCHAR phone_number_hash
        BIGINT age
        BIGINT employment_years
        VARCHAR employment_status
        DOUBLE monthly_income_idr
        DOUBLE monthly_debt_idr
        DOUBLE dti_ratio
        BIGINT credit_score_slik
        BIGINT num_existing_loans
        BIGINT past_due_30d_count
        DOUBLE savings_to_loan_ratio
        VARCHAR province_tier
        VARCHAR loan_segment
        VARCHAR collateral_type
        DOUBLE collateral_value_idr
        DOUBLE collateral_coverage_ratio
        DOUBLE loan_amount_idr
        BIGINT tenor_months
        DOUBLE interest_rate_annual
        VARCHAR application_date
        VARCHAR ingested_at
        VARCHAR batch_id FK
    }

    gov_pii_audit_log {
        VARCHAR run_id PK
        VARCHAR audited_at
        VARCHAR table_name PK
        VARCHAR masked_columns
        BIGINT raw_pii_columns_found
        DOUBLE hash_format_valid_pct
        VARCHAR salt_source
        BOOLEAN audit_passed
    }

    gov_dq_scorecard {
        VARCHAR run_id PK
        VARCHAR evaluated_at
        VARCHAR dimension PK
        DOUBLE score_pct
        BIGINT passed_checks
        BIGINT total_checks
        DOUBLE overall_dq_score
        DOUBLE threshold_pct
        BOOLEAN gate_passed
        VARCHAR details_json
    }

    gov_model_registry {
        VARCHAR run_id PK
        VARCHAR trained_at
        VARCHAR model_name PK
        BOOLEAN is_champion
        BIGINT train_rows
        BIGINT test_rows
        DOUBLE cv_roc_auc_mean
        DOUBLE cv_roc_auc_std
        DOUBLE test_roc_auc
        DOUBLE test_pr_auc
        DOUBLE test_brier_score
        DOUBLE test_log_loss
        DOUBLE test_ks_statistic
        DOUBLE test_f1_score
        DOUBLE decision_threshold
        VARCHAR hyperparams_json
        VARCHAR feature_importance_json
    }

    ml_application_scores {
        VARCHAR application_id PK, FK
        VARCHAR run_id FK
        VARCHAR model_name FK
        DOUBLE pd_score
        VARCHAR risk_grade
        DOUBLE lgd_rate
        DOUBLE net_interest_income_idr
        DOUBLE opex_cost_idr
        DOUBLE expected_loss_idr
        DOUBLE expected_net_profit_idr
        DOUBLE raroc_pct
        VARCHAR scored_at
    }

    mart_portfolio_allocation {
        VARCHAR application_id PK, FK
        VARCHAR run_id FK
        VARCHAR nik_hash
        VARCHAR loan_segment
        VARCHAR collateral_type
        BIGINT credit_score_slik
        DOUBLE dti_ratio
        DOUBLE loan_amount_idr
        BIGINT tenor_months
        DOUBLE interest_rate_annual
        DOUBLE pd_score
        VARCHAR risk_grade
        DOUBLE expected_loss_idr
        DOUBLE expected_net_profit_idr
        DOUBLE raroc_pct
        DOUBLE allocation_weight
        DOUBLE allocated_capital_idr
        VARCHAR decision
        VARCHAR decision_reason
        DOUBLE target_max_capital_idr
        DOUBLE target_max_npl_rate
    }

    mart_efficient_frontier {
        VARCHAR run_id PK
        BIGINT point_order PK
        DOUBLE max_npl_cap
        DOUBLE max_capital_cap_idr
        VARCHAR solver_status
        BIGINT approved_loans
        DOUBLE total_allocated_idr
        DOUBLE capital_utilization_pct
        DOUBLE achieved_weighted_npl
        DOUBLE total_expected_loss_idr
        DOUBLE total_expected_profit_idr
        DOUBLE portfolio_raroc_pct
        BOOLEAN is_active_policy
    }

    mart_executive_summary {
        VARCHAR run_id PK
        VARCHAR generated_at
        DOUBLE overall_dq_score
        BOOLEAN dq_gate_passed
        VARCHAR champion_model FK
        DOUBLE champion_test_roc_auc
        DOUBLE champion_test_pr_auc
        DOUBLE champion_test_brier_score
        DOUBLE champion_test_ks_statistic
        BIGINT total_applications_scored
        DOUBLE total_requested_capital_idr
        BIGINT approved_loans
        BIGINT rejected_loans
        DOUBLE max_capital_cap_idr
        DOUBLE total_allocated_idr
        DOUBLE capital_utilization_pct
        DOUBLE max_npl_cap
        DOUBLE achieved_weighted_npl
        DOUBLE total_expected_loss_idr
        DOUBLE total_expected_profit_idr
        DOUBLE portfolio_raroc_pct
    }

    dw_loan_applications ||--|| ml_application_scores : "application_id"
    dw_loan_applications ||--|| mart_portfolio_allocation : "application_id"
    ml_application_scores ||--|| mart_portfolio_allocation : "application_id"
    gov_dq_scorecard ||--o{ gov_model_registry : "run_id (gate_passed=TRUE)"
    gov_model_registry ||--o{ ml_application_scores : "model_name"
    gov_pii_audit_log }o--|| dw_loans_historical : "audits table_name"
    gov_pii_audit_log }o--|| dw_loan_applications : "audits table_name"
    mart_executive_summary ||--|| mart_efficient_frontier : "run_id (is_active_policy)"
    mart_executive_summary ||--o{ mart_portfolio_allocation : "run_id"
```

---

## 3. Data Dictionary Lengkap & Klasifikasi Keamanan PII

### 3.1 Kebijakan Kolom PII Mentah (Dihapus Sebelum Persistensi)
Kolom berikut hanya ada di memori saat generasi/ingesti awal dan **dilarang keras** masuk ke DuckDB atau Excel:
- `nik` (`PII_RESTRICTED` — dinormalisasi hapus spasi -> di-hash menjadi `nik_hash`)
- `full_name` (`PII_RESTRICTED` — dinormalisasi lowercase & single-space -> di-hash menjadi `full_name_hash`)
- `phone_number` (`PII_RESTRICTED` — dinormalisasi digit awalan `62` -> di-hash menjadi `phone_number_hash`)

### 3.2 Layer Analytical Data Warehouse (`dw_loans_historical` [1.600 baris] & `dw_loan_applications` [400 baris])

| Kolom | Tipe Data DuckDB | Tabel | Klasifikasi | Domain / Deskripsi |
| :--- | :--- | :--- | :--- | :--- |
| `loan_id` | `VARCHAR` | `dw_loans_historical` | `INTERNAL_KEY` | Primary key historis (`HIST-0001`..`HIST-1600`) |
| `application_id` | `VARCHAR` | `dw_loan_applications` | `INTERNAL_KEY` | Primary key pengajuan baru (`APP-0001`..`APP-0400`) |
| `applicant_id` | `VARCHAR` | Keduanya | `INTERNAL_KEY` | ID entitas pemohon (`CUST-00001`..`CUST-02000`) |
| `nik_hash` | `VARCHAR` | Keduanya | `PII_HASHED` | Salted SHA-256 64-hex dari NIK |
| `full_name_hash` | `VARCHAR` | Keduanya | `PII_HASHED` | Salted SHA-256 64-hex dari nama lengkap |
| `phone_number_hash` | `VARCHAR` | Keduanya | `PII_HASHED` | Salted SHA-256 64-hex dari nomor telepon |
| `age` | `BIGINT` | Keduanya | `CONFIDENTIAL_INTERNAL` | Usia pemohon (`21..65` tahun) |
| `employment_years` | `BIGINT` | Keduanya | `CONFIDENTIAL_INTERNAL` | Lama bekerja (`0..45`, `<= age - 17`) |
| `employment_status` | `VARCHAR` | Keduanya | `INTERNAL_ANALYTICS` | Enum: `PERMANENT`, `CONTRACT`, `SELF_EMPLOYED`, `BUSINESS_OWNER` |
| `monthly_income_idr` | `DOUBLE` | Keduanya | `CONFIDENTIAL_INTERNAL` | Pendapatan bulanan (`3.000.000..500.000.000` IDR) |
| `monthly_debt_idr` | `DOUBLE` | Keduanya | `CONFIDENTIAL_INTERNAL` | Cicilan utang bulanan (`0..400.000.000` IDR) |
| `dti_ratio` | `DOUBLE` | Keduanya | `INTERNAL_ANALYTICS` | Rasio `monthly_debt_idr / monthly_income_idr` (`0.0..1.5`) |
| `credit_score_slik` | `BIGINT` | Keduanya | `CONFIDENTIAL_INTERNAL` | Skor kredit SLIK (`300..850`) |
| `num_existing_loans` | `BIGINT` | Keduanya | `INTERNAL_ANALYTICS` | Jumlah fasilitas kredit aktif (`0..15`) |
| `past_due_30d_count` | `BIGINT` | Keduanya | `INTERNAL_ANALYTICS` | Frekuensi tunggakan >= 30 hari (`0..12`) |
| `savings_to_loan_ratio` | `DOUBLE` | Keduanya | `INTERNAL_ANALYTICS` | Rasio tabungan terhadap plafon (`0.0..5.0`, ~0,5% missing diuji imputer) |
| `province_tier` | `VARCHAR` | Keduanya | `INTERNAL_ANALYTICS` | Enum: `TIER_1_METRO`, `TIER_2_URBAN`, `TIER_3_REGIONAL` |
| `loan_segment` | `VARCHAR` | Keduanya | `INTERNAL_ANALYTICS` | Enum: `KPR_MORTGAGE`, `SME_WORKING_CAPITAL`, `MULTI_PURPOSE`, `AUTO_FINANCE` |
| `collateral_type` | `VARCHAR` | Keduanya | `INTERNAL_ANALYTICS` | Enum: `PROPERTY`, `VEHICLE`, `DEPOSIT`, `UNSECURED` |
| `collateral_value_idr` | `DOUBLE` | Keduanya | `CONFIDENTIAL_INTERNAL` | Nilai taksasi agunan (`0` jika `UNSECURED`, `> 0` jika beragunan) |
| `collateral_coverage_ratio` | `DOUBLE` | Keduanya | `INTERNAL_ANALYTICS` | Rasio `collateral_value_idr / loan_amount_idr` (`0.0..10.0`) |
| `loan_amount_idr` | `DOUBLE` | Keduanya | `CONFIDENTIAL_INTERNAL` | Pokok pinjaman (`10.000.000..2.500.000.000` IDR) |
| `tenor_months` | `BIGINT` | Keduanya | `INTERNAL_ANALYTICS` | Tenor kredit (`12..60` bulan) |
| `interest_rate_annual` | `DOUBLE` | Keduanya | `INTERNAL_ANALYTICS` | Suku bunga tahunan (`0.06..0.30`) |
| `is_default` | `BIGINT` | `dw_loans_historical` | `CONFIDENTIAL_TARGET` | Label target historis (`0` = lancar, `1` = gagal bayar) |
| `origination_date` | `VARCHAR` | `dw_loans_historical` | `INTERNAL_ANALYTICS` | Tanggal realisasi historis (ISO-8601) |
| `application_date` | `VARCHAR` | `dw_loan_applications` | `INTERNAL_ANALYTICS` | Tanggal pengajuan kredit baru (ISO-8601) |
| `ingested_at` | `VARCHAR` | Keduanya | `AUDIT_METADATA` | Timestamp UTC proses ingesti |
| `batch_id` | `VARCHAR` | Keduanya | `AUDIT_METADATA` | ID eksekusi batch (`run_id`) |

### 3.3 Layer Governance (`gov_pii_audit_log`, `gov_dq_scorecard`, `gov_model_registry`)

| Tabel | Kolom & Tipe Data DuckDB | Klasifikasi | Deskripsi |
| :--- | :--- | :--- | :--- |
| `gov_pii_audit_log` | `run_id` (`VARCHAR`), `audited_at` (`VARCHAR`), `table_name` (`VARCHAR`), `masked_columns` (`VARCHAR`), `raw_pii_columns_found` (`BIGINT`), `hash_format_valid_pct` (`DOUBLE`), `salt_source` (`VARCHAR`), `audit_passed` (`BOOLEAN`) | `GOVERNANCE_AUDIT` | Jejak audit kepatuhan privasi per tabel DW; wajib `raw_pii_columns_found = 0` dan `hash_format_valid_pct = 100.0`. |
| `gov_dq_scorecard` | `run_id` (`VARCHAR`), `evaluated_at` (`VARCHAR`), `dimension` (`VARCHAR`), `score_pct` (`DOUBLE`), `passed_checks` (`BIGINT`), `total_checks` (`BIGINT`), `overall_dq_score` (`DOUBLE`), `threshold_pct` (`DOUBLE`), `gate_passed` (`BOOLEAN`), `details_json` (`VARCHAR`) | `GOVERNANCE_AUDIT` | 6 baris dimensi DQ per `run_id`; menjadi penentu *hard gate* `>= 95.0%` sebelum pelatihan ML. |
| `gov_model_registry` | `run_id` (`VARCHAR`), `trained_at` (`VARCHAR`), `model_name` (`VARCHAR`), `is_champion` (`BOOLEAN`), `train_rows` (`BIGINT`), `test_rows` (`BIGINT`), `cv_roc_auc_mean` (`DOUBLE`), `cv_roc_auc_std` (`DOUBLE`), `test_roc_auc` (`DOUBLE`), `test_pr_auc` (`DOUBLE`), `test_brier_score` (`DOUBLE`), `test_log_loss` (`DOUBLE`), `test_ks_statistic` (`DOUBLE`), `test_f1_score` (`DOUBLE`), `decision_threshold` (`DOUBLE`), `hyperparams_json` (`VARCHAR`), `feature_importance_json` (`VARCHAR`) | `GOVERNANCE_AUDIT` | Registri perbandingan model CRISP-DM pada 1.280 train / 320 test identik. |

### 3.4 Layer ML Score Store & Decision Mart (`ml_application_scores`, `mart_*`)

| Tabel | Kolom & Tipe Data DuckDB | Klasifikasi | Deskripsi |
| :--- | :--- | :--- | :--- |
| `ml_application_scores` | `application_id` (`VARCHAR`), `run_id` (`VARCHAR`), `model_name` (`VARCHAR`), `pd_score` (`DOUBLE`), `risk_grade` (`VARCHAR`), `lgd_rate` (`DOUBLE`), `net_interest_income_idr` (`DOUBLE`), `opex_cost_idr` (`DOUBLE`), `expected_loss_idr` (`DOUBLE`), `expected_net_profit_idr` (`DOUBLE`), `raroc_pct` (`DOUBLE`), `scored_at` (`VARCHAR`) | `INTERNAL_ANALYTICS` | Output *scoring* PD dan valuasi ekonomi 400 pengajuan baru (terpisah dari mesin optimasi). |
| `mart_portfolio_allocation` | `application_id` (`VARCHAR`), `run_id` (`VARCHAR`), `nik_hash` (`VARCHAR`), `loan_segment` (`VARCHAR`), `collateral_type` (`VARCHAR`), `credit_score_slik` (`BIGINT`), `dti_ratio` (`DOUBLE`), `loan_amount_idr` (`DOUBLE`), `tenor_months` (`BIGINT`), `interest_rate_annual` (`DOUBLE`), `pd_score` (`DOUBLE`), `risk_grade` (`VARCHAR`), `expected_loss_idr` (`DOUBLE`), `expected_net_profit_idr` (`DOUBLE`), `raroc_pct` (`DOUBLE`), `allocation_weight` (`DOUBLE`), `allocated_capital_idr` (`DOUBLE`), `decision` (`VARCHAR`), `decision_reason` (`VARCHAR`), `target_max_capital_idr` (`DOUBLE`), `target_max_npl_rate` (`DOUBLE`) | `DECISION_MART` | Keputusan alokasi modal biner (`APPROVED`/`REJECTED`) untuk 400 pengajuan pada kebijakan aktif (Rp 50 M, NPL `<= 3.5%`). |
| `mart_efficient_frontier` | `run_id` (`VARCHAR`), `point_order` (`BIGINT`), `max_npl_cap` (`DOUBLE`), `max_capital_cap_idr` (`DOUBLE`), `solver_status` (`VARCHAR`), `approved_loans` (`BIGINT`), `total_allocated_idr` (`DOUBLE`), `capital_utilization_pct` (`DOUBLE`), `achieved_weighted_npl` (`DOUBLE`), `total_expected_loss_idr` (`DOUBLE`), `total_expected_profit_idr` (`DOUBLE`), `portfolio_raroc_pct` (`DOUBLE`), `is_active_policy` (`BOOLEAN`) | `DECISION_MART` | 8 titik simulasi kurva *Efficient Frontier* (NPL `1.5%`–`5.0%`). |
| `mart_executive_summary` | `run_id` (`VARCHAR`), `generated_at` (`VARCHAR`), `overall_dq_score` (`DOUBLE`), `dq_gate_passed` (`BOOLEAN`), `champion_model` (`VARCHAR`), `champion_test_roc_auc` (`DOUBLE`), `champion_test_pr_auc` (`DOUBLE`), `champion_test_brier_score` (`DOUBLE`), `champion_test_ks_statistic` (`DOUBLE`), `total_applications_scored` (`BIGINT`), `total_requested_capital_idr` (`DOUBLE`), `approved_loans` (`BIGINT`), `rejected_loans` (`BIGINT`), `max_capital_cap_idr` (`DOUBLE`), `total_allocated_idr` (`DOUBLE`), `capital_utilization_pct` (`DOUBLE`), `max_npl_cap` (`DOUBLE`), `achieved_weighted_npl` (`DOUBLE`), `total_expected_loss_idr` (`DOUBLE`), `total_expected_profit_idr` (`DOUBLE`), `portfolio_raroc_pct` (`DOUBLE`) | `EXECUTIVE_KPI` | Sumber kebenaran tunggal (1 baris per `run_id`) untuk laporan Excel dan konsumsi dashboard Gelombang 2. |

---

## 4. End-to-End Data Lineage

```mermaid
flowchart LR
    RAW["In-Memory Raw Data (generator.py: 1.600 Historis + 400 Pengajuan, PII Mentah)"] --> MASK["security.py (Salted SHA-256 + Drop nik, full_name, phone_number)"]
    MASK --> DW_H["dw_loans_historical (1.600 baris)"]
    MASK --> DW_A["dw_loan_applications (400 baris)"]

    DW_H --> PII_LOG["gov_pii_audit_log (0 Raw PII)"]
    DW_A --> PII_LOG
    DW_H --> DQ_TBL["gov_dq_scorecard (99.9962% >= 95.0%)"]
    DW_A --> DQ_TBL

    DQ_TBL -->|"Gate Passed"| ML_TRAIN["train_evaluate.py (80/20 Stratified Split -> LR vs LightGBM)"]
    DW_H --> ML_TRAIN
    ML_TRAIN --> ML_REG["gov_model_registry & champion_model.joblib"]

    ML_REG --> SCORE["score.py + economics.py"]
    DW_A --> SCORE
    SCORE --> ML_SCORES["ml_application_scores (400 baris PD & Expected Profit)"]

    DW_A --> LP["portfolio_lp.py (SciPy linprog HiGHS MILP)"]
    ML_SCORES --> LP
    LP --> MART_ALLOC["mart_portfolio_allocation (400 baris)"]
    LP --> MART_EF["mart_efficient_frontier (8 titik)"]
    LP --> MART_EXEC["mart_executive_summary (1 baris KPI)"]
    DQ_TBL --> MART_EXEC
    ML_REG --> MART_EXEC

    MART_ALLOC --> XLSX["export_excel.py -> reports/optimal_loan_portfolio.xlsx (5 Sheets + Chart)"]
    MART_EF --> XLSX
    MART_EXEC --> XLSX
    DQ_TBL --> XLSX
    PII_LOG --> XLSX
    ML_REG --> XLSX
```
