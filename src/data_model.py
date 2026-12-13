"""Parameter model (Tabel 1 artikel)."""
import pandas as pd
PRODUK = ["NPK 15-10-12", "NPK 15-15-15", "NPS", "DAP", "SP-36", "SP-20"]
BAHAN = ["Urea", "ZA", "Asam sulfat", "KCl", "Asam fosfat", "Amonia", "Batuan fosfat"]
# a[m][p]: ton bahan m per ton produk p
A = pd.DataFrame({
    "NPK 15-10-12": [0.001, 0.27, 0.25, 0.21, 0.23, 0.12, 0],
    "NPK 15-15-15": [0.03, 0.13, 0.20, 0.255, 0.285, 0.137, 0],
    "NPS":          [0.04, 0.25, 0.24, 0, 0.38, 0.17, 0],
    "DAP":          [0, 0.08, 0.06, 0, 0.84, 0.21, 0],
    "SP-36":        [0, 0, 0.15, 0, 0.40, 0, 0.53],
    "SP-20":        [0, 0, 0.03, 0, 0.08, 0, 0.556],
}, index=BAHAN)
KAPPA = {"NPK 15-10-12": 0.95, "NPK 15-15-15": 1.00, "NPS": 0.70, "DAP": 2 / 3}   # lini NPK
PRODUKSI = {2024: {"NPK 15-10-12": 2_138_918, "NPK 15-15-15": 59_560, "NPS": 32_012,
                   "DAP": 85_960, "SP-36": 6_899, "SP-20": 0}}
KAPASITAS = {2024: 207_144}      # t T15-eq per bulan
ETA, DELTA = 0.02, 0.20
