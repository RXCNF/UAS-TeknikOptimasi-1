# Replikasi LP Multi-Periode: Mix Produksi & Pengadaan Bahan Baku Pupuk NPK

Proyek UAS Teknik Optimasi — replikasi komputasional artikel
*Integrated Multi-Period Linear Programming for Production Mix and Raw-Material Procurement in an NPK Fertilizer Plant*
(Waluyo & Astuti, ZERO: Jurnal Sains, Matematika dan Terapan, 10(2), 2026, DOI 10.30829/zero.v10i2.32147).

Cakupan: skenario S0–S3 tahun 2024 (RQ1–RQ2 artikel). Forecasting/rolling horizon (RQ3) tidak dikerjakan.

Pembeda dari artikel:
1. **Simpleks dua fase dibuat sendiri** (revised simplex, NumPy) dan divalidasi terhadap HiGHS.
2. **Perbandingan metode solver** (HiGHS dual simplex, interior point, otomatis, simpleks sendiri) + uji skala horizon 12–60 bulan.
3. **Analisis dualitas lengkap**: model dual eksplisit, strong duality, complementary slackness,
   harga bayangan bahan baku per bulan, nilai gudang, nilai band mix (artikel hanya membahas kapasitas).

## Struktur
```
src/preprocess.py   bersihkan harga realisasi + CRU -> data_clean/
src/data_model.py   parameter Tabel 1 artikel (rasio konsumsi, kapasitas, produksi 2024)
src/model_lp.py     model LP (pers. 4-9), skenario S0-S3, Tabel 3 & 4, shadow price
src/dualitas.py     dual eksplisit, strong duality, complementary slackness, interpretasi dual, sensitivitas
src/simpleks.py     revised simplex dua fase from scratch + validasi vs HiGHS
src/banding_solver.py  perbandingan metode solver & uji skala horizon
src/grafik.py       grafik untuk laporan/salindia -> output/gambar/
run_all.py          jalankan semua langkah di atas sekaligus
replikasi_lp_npk.ipynb  notebook mandiri (reproducible) berisi seluruh alur replikasi & perluasan
app.py              dasbor interaktif Streamlit (hasil S0-S3 per halaman & analisis sensitivitas)
data_raw/           3 file Excel mentah (realisasi bahan baku + CRU)
data_clean/         harga bulanan bersih (USD/t) + log sumber tiap sel
output/             hasil replikasi (CSV)
```

## Cara menjalankan
Butuh Python 3.10 atau lebih baru.
```
pip install -r requirements.txt
python run_all.py
```
Untuk menjalankan dasbor interaktif Streamlit saat demonstrasi/presentasi:
```
streamlit run app.py
```
`run_all.py` menjalankan semua langkah berurutan (total sekitar 2 menit, paling lama di `banding_solver.py`).
Bisa juga dijalankan satu per satu:
```
python src/preprocess.py
cd src
python model_lp.py        # Tabel 3 & 4
python dualitas.py        # analisis dual (ringkasan di output/ringkasan_dualitas.txt)
python simpleks.py        # validasi simpleks sendiri
python banding_solver.py  # +- 1-2 menit (simpleks sendiri lambat di horizon 60 bulan)
python grafik.py
```
Semua hasil (CSV dan grafik) ditulis ke `output/`.

## Langkah preprocessing (mengikuti Bagian 2.1 artikel)
1. Ambil baris "Total" per komoditas per bulan dari file realisasi 2014–2025.
2. Harga 2025 yang tercatat dalam Rupiah (amonia, asam sulfat) dikonversi dengan kurs bulanan FRED `CCUSMA02IDM618N`.
3. Asam fosfat 2015–2016 (per ton P2O5) dikali 0,546.
4. Nilai nol dan outlier (>5× atau <1/5 median bergulir 13 bulan) dianggap kosong.
5. Seri CRU dikalibrasi ke harga realisasi: rasio median (pers. 1), aditif untuk asam sulfat (pers. 2).
6. Celah ≤ 2 bulan diinterpolasi; celah lebih panjang diisi proxy CRU terkalibrasi.
7. Urea dihargai CRU FOB Indonesia (opportunity cost). Nilai produk dari CRU (pers. 3).

## Asumsi kami (tidak disebut eksplisit di artikel)
| Item | Seri CRU yang dipilih | Hasil kalibrasi |
|---|---|---|
| Amonia | Ammonia CFR Southeast Asia | ρ = 0,987 |
| Asam fosfat | Phos. acid CFR India (100% P2O5) × 0,52 | ρ = 1,050 (artikel: 1,050) |
| Asam sulfat | Sulphuric acid FOB Japan/South Korea | β = 17,45 (artikel: 17,34) |
| KCl | Potash standard CFR Southeast Asia | ρ = 1,015 |
| ZA | Ammonium sulphate CFR SE Asia (caprolactam) | ρ = 0,966 |
| Batuan fosfat | Phosphate rock CFR India 65–70% BPL | ρ = 1,170 |
| Urea | Urea prilled FOB Indonesia | — |
| NPK 16-16-16 (dasar) | CFR SE Asia, disambung FOB Baltic × rasio median | — |
| TSP / SP-36 | TSP CFR Brazil | — |
| NPS, DAP, SP-20 | NPK 20-20-0-13 CFR India, DAP CFR India, SSP CPT Brazil × 20/19 | — |
| Kapasitas gudang | 1 bulan kebutuhan pada produksi aktual | — |
| Biaya simpan | 2% × rata-rata harga tahun sebelumnya | — |

## Hasil replikasi 2024 vs artikel
| | Replikasi | Artikel |
|---|---|---|
| Margin S0 (juta USD) | 248,92 | 256,98 |
| ΔZ S1 (timing) | +5,51 (+2,21%) | +6,04 (+2,35%) |
| ΔZ S2 (mix) | +3,36 (+1,35%) | +3,54 (+1,38%) |
| ΔZ S3 (integrasi) | +8,87 (+3,56%) | +9,58 (+3,73%) |
| Porsi timing | 62% | 63% |
| Aditif (S1+S2 = S3) | ya | ya |
| Shadow price kapasitas | 52–135, rata-rata 104,0 | 56–135, rata-rata 107,5 |
| Ukuran model | 240 variabel, 96 kendala | 240 variabel, 96 kendala |

## Hasil pembeda

**Simpleks sendiri vs HiGHS (2024)** — `output/validasi_simpleks_vs_highs.csv`
| Skenario | Selisih Z (USD) | Maks selisih x | Iterasi fase 1 + 2 |
|---|---|---|---|
| S0 | 2e-7 | 7e-12 | 84 + 0 |
| S1 | 2e-7 | 1e-11 | 84 + 23 |
| S2 | 5e-7 | 1e-11 | 84 + 43 |
| S3 | 9e-7 | 1e-11 | 84 + 59 |

Dual kapasitas identik. Dual keseimbangan stok di S1 berbeda (maks 17,86) karena solusi S1 degenerate
sehingga dual tidak unik; Z dan x tetap identik.

**Dualitas S3 (2024)** — `output/ringkasan_dualitas.txt`
- Strong duality: primal = dual = 257.786.425,53 USD (selisih relatif 3e-15). Dual: 492 variabel × 240 kendala.
- Complementary slackness terpenuhi (pelanggaran maks 1e-13).
- Harga bayangan bahan baku = harga beli di setiap bulan ada pembelian. Asam fosfat (1 bulan) dan amonia (2 bulan)
  dipasok dari stok, hemat sampai 10,84 dan 7,14 USD/t.
- Nilai +1 t gudang setahun: batuan fosfat 45,7; asam sulfat 35,8; asam fosfat 26,9; ZA 26,1; amonia 14,5; KCl 0 USD.
- Band mix: NPK 15-15-15 (59,7 USD/t), SP-36 (70,2) dan SP-20 (173,8) tertahan di batas atas;
  NPS (100,4) dan DAP (120,8) di batas bawah.
- Shadow price kapasitas unik di 12/12 bulan (beda hingga ±100 t); linear sampai kapasitas +16%.

**Perbandingan solver (S3)** — `output/perbandingan_solver.csv`
| Horizon | Variabel | highs-ds | highs-ipm | simpleks sendiri |
|---|---|---|---|---|
| 12 bln | 240 | 3,0 ms / 35 it | 3,5 ms / 11 it | 94 ms / 143 it |
| 36 bln | 720 | 7,7 ms / 217 it | 9,3 ms / 12 it | 4,5 s / 462 it |
| 60 bln | 1200 | 11,9 ms / 369 it | 15,3 ms / 13 it | 30,8 s / 813 it |

Semua metode mencapai Z yang sama (selisih < 1e-5 USD). Simpleks sendiri lambat karena memakai matriks padat
dan faktorisasi LU ulang tiap iterasi (HiGHS memakai matriks sparse, presolve, dan update faktorisasi).
Waktu bergantung pada komputer.

## Catatan data
File CRU berhak cipta dan data realisasi adalah data internal perusahaan.
Karena itu repositori ini dibuat **private** dan hanya dibagikan ke dosen pengampu untuk keperluan penilaian.
Mohon tidak menyebarkan isi `data_raw/` dan `data_clean/`.
