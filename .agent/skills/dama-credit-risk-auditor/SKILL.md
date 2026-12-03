---
name: dama-credit-risk-auditor
description: Standar validasi tata kelola DAMA-DMBOK, pencegahan data leakage CRISP-DM, dan verifikasi batasan optimasi portofolio kredit SciPy. Gunakan skill ini saat membuat, memodifikasi, atau menguji skrip di data_pipeline/, ml_engine/, atau optimizer/.
---

# Standar Audit DAMA-DMBOK, CRISP-DM & Optimasi Kredit

Setiap kali membangun atau mengubah pipa data, model ML, maupun mesin optimasi alokasi modal, wajib verifikasi empat aturan berikut sebelum menyatakan tugas selesai:

1. **Kepatuhan Privasi & Kualitas Data (DAMA-DMBOK):**
   - Pastikan tidak ada kolom PII mentah (`nik`, `full_name`, `phone_number`) yang lolos ke tabel analitik DuckDB; seluruhnya wajib berupa hash SHA-256.
   - Pastikan 6 dimensi kualitas data tercatat di `gov_dq_scorecard` dan proses pelatihan ML otomatis berhenti jika `overall_dq_score < 95.0%`.

2. **Integritas Pemodelan CRISP-DM (Zero Data Leakage):**
   - Pastikan pemisahan `train` dan `test` (80/20 stratified) dilakukan **sebelum** proses *imputation*, *scaling*, atau *feature encoding*.
   - Wajib membandingkan metrik model utama (LightGBM) terhadap model *baseline* (Logistic Regression) menggunakan data uji yang identik.

3. **Validasi Batasan Matematis Optimizer (SciPy `linprog`):**
   - Periksa hasil solusi optimasi di `mart_portfolio_allocation` dan pastikan dua batasan keras (*hard constraints*) tidak pernah terlampaui:
     - Total modal dialokasikan `<= 50.000.000.000` IDR (atau sesuai parameter aktif).
     - Rata-rata tertimbang proyeksi gagal bayar (*Weighted Expected Default Rate*) `<= 3.5%`.
   - Pastikan kurva *Efficient Frontier* (8 titik simulasi NPL dari `1.5%` hingga `5.0%`) menunjukkan hubungan monotonik yang masuk akal antara batas risiko dan potensi profit bersih.

4. **Integritas Ekspor Excel (`.xlsx`):**
   - Pastikan file `reports/optimal_loan_portfolio.xlsx` dapat dibuka tanpa error oleh `openpyxl` dan seluruh angka ringkasannya cocok 100% dengan tabel di `warehouse/credit_engine.duckdb`.
