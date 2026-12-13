"""Jalankan seluruh alur replikasi secara berurutan.

Pemakaian (dari folder utama repositori):
    pip install -r requirements.txt
    python run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
LANGKAH = [
    "preprocess.py",      # data_raw/ -> data_clean/
    "model_lp.py",        # Tabel 3 & 4, shadow price kapasitas
    "dualitas.py",        # analisis dual + sensitivitas
    "simpleks.py",        # simpleks dua fase buatan sendiri vs HiGHS
    "banding_solver.py",  # perbandingan solver (+- 1-2 menit)
    "grafik.py",          # grafik -> output/gambar/
]

(ROOT / "output" / "gambar").mkdir(parents=True, exist_ok=True)
for skrip in LANGKAH:
    print(f"\n=== {skrip} ===", flush=True)
    subprocess.run([sys.executable, skrip], cwd=SRC, check=True)
print("\nSelesai. Hasil ada di folder output/.")
