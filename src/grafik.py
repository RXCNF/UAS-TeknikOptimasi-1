"""Grafik untuk laporan & salindia (PNG, 200 dpi) -> output/gambar/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_lp import load_data, solve
from data_model import BAHAN

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output"; FIG = OUT / "gambar"; FIG.mkdir(exist_ok=True)
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"      # urutan kategorikal tetap
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": TXT,
                     "axes.titleweight": "bold", "axes.axisbelow": True, "axes.titlelocation": "left", "legend.frameon": False})


def simpan(fig, nama):
    fig.tight_layout(); fig.savefig(FIG / nama, dpi=200); plt.close(fig); print("  ", nama)


def g1_konvergensi():
    lg = pd.read_csv(OUT / "konvergensi_simpleks.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for sc, col in zip(["S1", "S3", "S2"], [S1, S3, S2]):     # S2 digambar terakhir: lintasannya awal S3
        d = lg[(lg.skenario == sc) & (lg.fase == 1)]
        ax[0].plot(np.arange(len(d)), d.objektif / 1e3, color=col, lw=2, ls="--" if sc == "S2" else "-",
                   label="S2 (fase 1 sama dengan S3)" if sc == "S2" else sc)
        d = lg[(lg.skenario == sc) & (lg.fase == 2)]
        ax[1].plot(np.arange(len(d)), d.objektif / 1e6, color=col, lw=2, ls="--" if sc == "S2" else "-", label=sc)
        ax[1].annotate(f"{sc}: {d.objektif.iloc[-1] / 1e6:.2f}", (len(d) - 1, d.objektif.iloc[-1] / 1e6),
                       xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TXT)
    ax[0].set(title="Fase 1: jumlah variabel artifisial", xlabel="Iterasi pivot", ylabel="Ketaklayakan (ribu ton)")
    ax[1].set(title="Fase 2: margin Z", xlabel="Iterasi pivot", ylabel="Z (juta USD)")
    ax[0].legend(); ax[1].legend(loc="lower right")
    simpan(fig, "01_konvergensi_simpleks.png")


def g2_pembelian():
    c_all, v_all = load_data()
    r0, r3 = solve(2024, "S0", c_all, v_all), solve(2024, "S3", c_all, v_all)
    pilih = ["Asam fosfat", "Amonia", "ZA"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    x = np.arange(12)
    for j, nm in enumerate(pilih):
        m = BAHAN.index(nm)
        ax[0, j].plot(x, r3["mdl"]["c"][:, m], color=TXT2, lw=2, marker="o", ms=4)
        ax[0, j].set_title(nm); ax[0, j].set_ylabel("Harga (USD/t)" if j == 0 else "")
        ax[1, j].bar(x - .2, r0["y"][m] / 1e3, .38, color=S1, label="S0 (tepat waktu)")
        ax[1, j].bar(x + .2, r3["y"][m] / 1e3, .38, color=S2, label="S3 (terintegrasi)")
        ax[1, j].set_ylabel("Pembelian (ribu t)" if j == 0 else "")
        ax[1, j].set_xticks(x, BULAN, fontsize=8)
    ax[1, 0].legend(loc="upper left", fontsize=8)
    simpan(fig, "02_harga_dan_pembelian_2024.png")


def g3_kapasitas():
    sp = pd.read_csv(OUT / "dual_kapasitas_beda_hingga.csv")
    pr = pd.read_csv(OUT / "sensitivitas_parametrik.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(np.arange(12), sp["Dual (HiGHS)"], color=S1, width=.6)
    ax[0].plot(np.arange(12), sp["Beda hingga kanan"], ls="none", marker="D", ms=6, color=S2, label="Beda hingga ±100 t")
    ax[0].set_xticks(np.arange(12), BULAN, fontsize=8)
    ax[0].set(title="Shadow price kapasitas lini NPK (S3, 2024)", ylabel="USD per t T15-eq"); ax[0].legend()
    k = pr[pr.parameter == "kapasitas_K"]
    ax[1].plot(k.nilai * 100, k.Z_juta, color=S1, lw=2, marker="o", ms=4)
    ax[1].axvline(100, color=TXT2, lw=1, ls=":"); ax[1].annotate("kapasitas aktual", (100, k.Z_juta.min()), xytext=(4, 0), textcoords="offset points", fontsize=8, color=TXT2)
    ax[1].set(title="Margin Z vs kapasitas", xlabel="Kapasitas (% dari 207.144 t/bulan)", ylabel="Z (juta USD)")
    simpan(fig, "03_shadow_price_kapasitas.png")


def g4_sensitivitas():
    pr = pd.read_csv(OUT / "sensitivitas_parametrik.csv")
    spec = [("band_delta", "Lebar band mix δ (%)", 100, 20), ("gudang_bulan", "Kapasitas gudang (bulan kebutuhan)", 1, 1),
            ("holding_eta", "Biaya simpan η (%/bulan)", 100, 2)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for a, (p, lab, f, base) in zip(ax, spec):
        d = pr[pr.parameter == p]
        a.plot(d.nilai * f, d.Z_juta, color=S1, lw=2, marker="o", ms=4)
        a.axvline(base, color=TXT2, lw=1, ls=":"); a.set_xlabel(lab)
    ax[0].set_ylabel("Z (juta USD)"); ax[0].set_title("Sensitivitas margin S3 (2024)")
    simpan(fig, "04_sensitivitas_parametrik.png")


def g5_solver():
    d = pd.read_csv(OUT / "perbandingan_solver.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for met, col in zip(["highs-ds", "highs-ipm", "highs", "simpleks sendiri"], [S1, S2, S3, S4]):
        g = d[d.metode == met]
        ls = "--" if met == "highs" else "-"
        lab = "highs (otomatis = dual simplex)" if met == "highs" else met
        ax[0].plot(g.variabel, g.waktu_ms, color=col, lw=2, ls=ls, marker="o", ms=5, label=lab)
        ax[1].plot(g.variabel, g.iterasi, color=col, lw=2, ls=ls, marker="o", ms=5, label=lab)
    ax[0].set(yscale="log", title="Waktu penyelesaian", xlabel="Jumlah variabel (horizon 12–60 bulan)", ylabel="Waktu (ms, skala log)")
    ax[1].set(title="Jumlah iterasi", xlabel="Jumlah variabel (horizon 12–60 bulan)", ylabel="Iterasi")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    simpan(fig, "05_perbandingan_solver.png")


if __name__ == "__main__":
    for g in (g1_konvergensi, g2_pembelian, g3_kapasitas, g4_sensitivitas, g5_solver): g()
