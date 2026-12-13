"""Preprocessing harga bahan baku & nilai produk (replikasi Bagian 2.1 artikel).

Input  : data_raw/Realisasi Bahan Baku 2015-2024.xlsx
         data_raw/Realisasi Bahan Baku  2025 - 17 Sep 25.xlsx
         data_raw/CRU 30 Oktober 2025 Majalah Inter.xlsx
Output : data_clean/harga_bahan_baku.csv   (USD/t, bulanan 2015-01..2025-09)
         data_clean/nilai_produk.csv       (USD/t, bulanan)
         data_clean/log_pengisian.csv      (sumber tiap sel: realisasi / interpolasi / proxy CRU)
"""
from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data_clean"
# file mentah dicari di data_raw/; jika tidak ada, di folder induk (folder Project)
RAW = ROOT / "data_raw" if any((ROOT / "data_raw").glob("*.xlsx")) else ROOT.parent
CLEAN.mkdir(exist_ok=True)
F_REAL = [RAW / "Realisasi Bahan Baku 2015-2024.xlsx", RAW / "Realisasi Bahan Baku  2025 - 17 Sep 25.xlsx"]
F_CRU = RAW / "CRU 30 Oktober 2025 Majalah Inter.xlsx"
START, END = "2015-01-01", "2025-09-01"
IDX = pd.date_range(START, END, freq="MS")

# Kurs rata-rata bulanan IDR/USD (FRED CCUSMA02IDM618N), untuk data 2025 yang tercatat dalam Rupiah
KURS_2025 = {1: 16259.48, 2: 16337.90, 3: 16468.71, 4: 16768.41, 5: 16444.68,
             6: 16309.14, 7: 16276.43, 8: 16299.29, 9: 16508.18}

# ---------------------------------------------------------------- 1. realisasi
def baca_realisasi():
    out = []
    for f in F_REAL:
        x = pd.ExcelFile(f)
        for sh in x.sheet_names:
            if sh == "Rekap":
                continue
            d = pd.read_excel(f, sh, header=None)
            hr = next(i for i in range(10) if d.iloc[i].astype(str).str.contains("Komoditi").any())
            namecol = [c for c, v in d.iloc[hr].items() if v == "Komoditi"][0]
            months = {c: pd.Timestamp(v) for c, v in d.iloc[hr].items() if isinstance(v, (dt.datetime, pd.Timestamp))}
            cur = None
            for i in range(hr + 2, len(d)):
                r = d.iloc[i]; nm = r[namecol]
                if pd.notna(r[namecol - 1]) and isinstance(nm, str):
                    cur = nm.strip(); continue
                if isinstance(nm, str) and cur and nm.strip() in ("Total", "Total ZA BB"):
                    for c, m in months.items():
                        out.append(dict(komoditas=cur, baris=nm.strip(), bulan=m,
                                        kuantum=pd.to_numeric(r[c], errors="coerce"),
                                        harga=pd.to_numeric(r[c + 1], errors="coerce")))
    return pd.DataFrame(out)

real_long = baca_realisasi()
real_long.to_csv(CLEAN / "realisasi_long.csv", index=False)
piv = real_long.pivot_table(index="bulan", columns="komoditas", values="harga", aggfunc="first")
real = pd.DataFrame(index=IDX)
real["Amonia"] = piv["Ammonia"]
real["Asam fosfat"] = piv["Phosphoric Acid"]
real["Asam sulfat"] = piv["Sulfuric Acid"]
real["KCl"] = piv["KCl/MOP"]
real["ZA"] = piv["ZA Bahan Baku"].combine_first(piv["ZA"])      # ZA BB (2019+), ZA gabungan (sebelumnya)
real["Batuan fosfat"] = piv["Phosphate Rock"]
real = real.reindex(IDX)

# (ii-a) konversi Rupiah 2025 -> USD
for col in real:
    for m, k in KURS_2025.items():
        t = pd.Timestamp(2025, m, 1)
        if pd.notna(real.at[t, col]) and real.at[t, col] > 10_000:
            real.at[t, col] /= k
# (i) asam fosfat 2015-2016 tercatat per ton P2O5 -> per ton asam produk
real.loc[real.index.year <= 2016, "Asam fosfat"] *= 0.546
# (ii-b) nol -> missing; outlier >5x atau <1/5 median bergulir 13 bulan -> missing
real = real.where(real > 0)
med = real.rolling(13, center=True, min_periods=3).median()
outlier = (real > 5 * med) | (real < med / 5)
real_obs = real.mask(outlier)

# ---------------------------------------------------------------- 2. CRU
def baca_cru():
    import openpyxl
    wb = openpyxl.load_workbook(F_CRU, read_only=True)
    rows = list(wb["All_M"].iter_rows(values_only=True))
    h0, h1, h2, h3 = rows[:4]
    series = {}
    for c in range(4, len(h3)):
        if h3[c] == "Avg":
            key = f"{h0[c-2]} | {h1[c-2]} | {h2[c-2]}"
            vals = {pd.Timestamp(int(r[0]), int(r[2]), 1): float(r[c])
                    for r in rows[4:] if isinstance(r[c], (int, float)) and r[0] and r[2]}
            if vals:
                series[key] = pd.Series(vals)
    return pd.DataFrame(series).sort_index()

cru = baca_cru()
CRU_PROXY = {   # seri CRU yang dipakai sebagai proxy tiap bahan baku (pilihan kami, lihat README)
    "Amonia": "Ammonia Bulk CFR | Southeast Asia Spot | USD/t",
    "Asam fosfat": "Phosphoric Acid Bulk CFR | India Quarterly 100% P2O5 Contract | USD/t",
    "Asam sulfat": "Sulphuric Acid Bulk FOB | Japan/South Korea Spot/Contract | USD/t",
    "KCl": "Potash Standard Bulk CFR | Southeast Asia Spot | USD/t",
    "ZA": "Ammonium Sulphate Standard Bulk CFR | Southeast Asia - caprolactam Spot | USD/t",
    "Batuan fosfat": "Phosphate Rock Bulk CFR | India (65-70% BPL) Spot/Contract | USD/t",
}
UREA = "Urea Prilled Bulk FOB | Indonesia Spot | USD/t"

# (iii) kalibrasi: rasio median (pers. 1) atau aditif untuk asam sulfat (pers. 2)
kalib, proxy = {}, pd.DataFrame(index=IDX)
for col, key in CRU_PROXY.items():
    q = cru[key].reindex(IDX)
    if col == "Asam fosfat":
        q = q * 0.52                      # per ton P2O5 -> per ton asam produk
    ok = real_obs[col].notna() & q.notna()
    if col == "Asam sulfat":
        beta = float(np.median(real_obs[col][ok] - q[ok])); proxy[col] = q + beta
        kalib[col] = ("aditif", beta)
    else:
        rho = float(np.median(real_obs[col][ok] / q[ok])); proxy[col] = rho * q
        kalib[col] = ("rasio", rho)

# (iv) celah <=2 bulan diinterpolasi; celah lebih panjang diisi proxy terkalibrasi
harga, sumber = pd.DataFrame(index=IDX), pd.DataFrame(index=IDX)
for col in real_obs:
    s = real_obs[col]
    interp = s.interpolate(limit=2, limit_area="inside")
    # pastikan hanya celah yang panjangnya <=2 yang diisi interpolasi
    isna = s.isna(); grp = (isna != isna.shift()).cumsum()
    runlen = isna.groupby(grp).transform("sum")
    interp = interp.where(~(isna & (runlen > 2)))
    filled = interp.combine_first(proxy[col])
    harga[col] = filled
    sumber[col] = np.select([s.notna(), interp.notna(), proxy[col].notna()],
                            ["realisasi", "interpolasi", "proxy CRU"], "kosong")
harga["Urea"] = cru[UREA].reindex(IDX)
sumber["Urea"] = np.where(harga["Urea"].notna(), "CRU (opportunity cost)", "kosong")

# ---------------------------------------------------------------- 3. nilai produk
c = lambda k: cru[k].reindex(IDX)
# Dasar NPK 16-16-16: CFR Asia Tenggara (berhenti Feb 2024), disambung FOB Baltik x rasio median
se = cru["NPKs Bulk CFR | Southeast Asia 16-16-16 Spot | USD/t"]
bl = cru["NPKs Bulk FOB | Baltic Sea 16-16-16 Spot | USD/t"]
rho_B = float(np.median((se / bl)["2015":].dropna()))
kalib["NPK 16-16-16 (sambungan)"] = ("rasio", rho_B)
NPK_B = se.reindex(IDX).combine_first(rho_B * bl.reindex(IDX))
TSP = c("TSP Granular Bulk CFR | Brazil Spot | USD/t")
u = pd.DataFrame({"N": c(UREA) / 46,
                  "P": TSP / 46,
                  "K": c(CRU_PROXY["KCl"]) / 60})
def npk(n, p, k):   # pers. (3): nilai dari NPK 16-16-16 dengan rasio nilai hara
    return NPK_B * (n * u.N + p * u.P + k * u.K) / (16 * u.N + 16 * u.P + 16 * u.K)
nilai = pd.DataFrame(index=IDX)
nilai["NPK 15-10-12"] = npk(15, 10, 12)
nilai["NPK 15-15-15"] = npk(15, 15, 15)
nilai["NPS"] = c("NPKs Bulk CFR | India 20-20-0-13 Spot | USD/t")
nilai["DAP"] = c("DAP Bulk CFR | India Spot | USD/t")
nilai["SP-36"] = TSP * 36 / 46
nilai["SP-20"] = c("SSP Bulk CPT | Brazil inland 18-20% P2O5 Spot | USD/t") * 20 / 19

# celah kecil seri nilai produk (mis. NPS Des 2021) diinterpolasi linear, maks 2 bulan
nilai = nilai.interpolate(limit=2, limit_area="inside")
harga.index.name = nilai.index.name = sumber.index.name = "bulan"
harga.round(2).to_csv(CLEAN / "harga_bahan_baku.csv")
nilai.round(2).to_csv(CLEAN / "nilai_produk.csv")
sumber.to_csv(CLEAN / "log_pengisian.csv")
pd.DataFrame(kalib, index=["metode", "nilai"]).T.to_csv(CLEAN / "kalibrasi_cru.csv")

if __name__ == "__main__":
    print("Kalibrasi:", {k: (m, round(v, 3)) for k, (m, v) in kalib.items()})
    print("Outlier dibuang:", int(outlier.sum().sum()), outlier.stack()[lambda s: s].index.tolist())
    print("\nRata-rata harga 2024:\n", harga.loc["2024"].mean().round(1))
    print("\nSumber data 2015-2024:\n", sumber.loc[:"2024"].apply(pd.Series.value_counts).fillna(0).astype(int))
    print("\nNilai produk 2024 (rata-rata):\n", nilai.loc["2024"].mean().round(1))
    print("Sel kosong harga:", int(harga.isna().sum().sum()), "| nilai:", int(nilai.isna().sum().sum()))
