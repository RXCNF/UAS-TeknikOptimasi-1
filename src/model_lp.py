"""Model LP multi-periode (pers. 4-9 artikel) dan skenario S0-S3.

Variabel (urutan vektor): x[p,t] produksi, y[m,t] pembelian, I[m,t] stok akhir bulan.
Kendala kesetaraan : keseimbangan stok (5)            -> 7 x 12 = 84 baris
Kendala <=         : kapasitas lini NPK (7)            -> 12 baris
Batas variabel     : band mix (8), gudang & stok akhir (6), non-negatif (9)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from data_model import A, BAHAN, PRODUK, KAPPA, PRODUKSI, KAPASITAS, ETA, DELTA

ROOT = Path(__file__).resolve().parents[1]
T = 12


def load_data():
    c = pd.read_csv(ROOT / "data_clean/harga_bahan_baku.csv", index_col=0, parse_dates=True)
    v = pd.read_csv(ROOT / "data_clean/nilai_produk.csv", index_col=0, parse_dates=True)
    return c, v


def build(year, c_all, v_all, eta=ETA, delta=DELTA, K=None, storage_months=1.0, T=12, start=None):
    """year: tahun parameter (R, K). start/T: opsional, horizon bulan mulai `start` sepanjang T bulan
    (dipakai untuk uji skala; default = Jan-Des `year`)."""
    P, M = len(PRODUK), len(BAHAN)
    start = pd.Timestamp(f"{year}-01-01") if start is None else pd.Timestamp(start)
    months = pd.date_range(start, periods=T, freq="MS")
    prev = pd.date_range(start - pd.DateOffset(months=12), periods=12, freq="MS")
    nx, ny = P * T, M * T
    n = nx + 2 * ny
    ix = lambda p, t: p * T + t
    iy = lambda m, t: nx + m * T + t
    iI = lambda m, t: nx + ny + m * T + t

    c = c_all.loc[months, BAHAN].to_numpy()             # T x M
    v = v_all.loc[months, PRODUK].to_numpy()             # T x P
    h = eta * c_all.loc[prev, BAHAN].mean().to_numpy()  # biaya simpan per ton per bulan (rata-rata 12 bln sebelumnya)
    R = np.array([PRODUKSI[year][p] for p in PRODUK])
    K = KAPASITAS[year] if K is None else K
    a = A[PRODUK].to_numpy()                              # M x P
    S = storage_months * a @ R / 12                       # kapasitas gudang = 1 bulan kebutuhan

    # fungsi objektif (linprog meminimumkan -> pakai tanda negatif)
    obj = np.zeros(n)
    for t in range(T):
        for p in range(P): obj[ix(p, t)] = -v[t, p]
        for m in range(M):
            obj[iy(m, t)] = c[t, m]
            obj[iI(m, t)] = h[m]

    # (5) I_t - I_{t-1} - y_t + sum_p a x_t = 0
    Aeq = np.zeros((M * T, n)); beq = np.zeros(M * T)
    for m in range(M):
        for t in range(T):
            r = m * T + t
            Aeq[r, iI(m, t)] = 1
            if t > 0: Aeq[r, iI(m, t - 1)] = -1
            Aeq[r, iy(m, t)] = -1
            for p in range(P): Aeq[r, ix(p, t)] = a[m, p]

    # (7) sum_{p in NPK} x/kappa <= K
    Aub = np.zeros((T, n)); bub = np.full(T, float(K))
    for t in range(T):
        for p, nm in enumerate(PRODUK):
            if nm in KAPPA: Aub[t, ix(p, t)] = 1 / KAPPA[nm]

    # batas variabel: (8) band mix, (6) gudang, stok akhir 0, urea tidak bisa disimpan
    bounds = [None] * n
    for p in range(P):
        for t in range(T): bounds[ix(p, t)] = ((1 - delta) * R[p] / 12, (1 + delta) * R[p] / 12)
    for m, nm in enumerate(BAHAN):
        for t in range(T):
            bounds[iy(m, t)] = (0, None)
            ub = 0 if (nm == "Urea" or t == T - 1) else S[m]
            bounds[iI(m, t)] = (0, ub)
    return dict(obj=obj, Aeq=Aeq, beq=beq, Aub=Aub, bub=bub, bounds=bounds, n=n, T=T,
                ix=ix, iy=iy, iI=iI, c=c, v=v, h=h, R=R, K=K, S=S, a=a)


def apply_scenario(mdl, sc):
    """S0: mix R/12 & beli tepat waktu; S1: optimasi pembelian; S2: optimasi mix; S3: keduanya."""
    b = list(mdl["bounds"]); P, M = len(PRODUK), len(BAHAN); T = mdl["T"]
    if sc in ("S0", "S1"):
        for p in range(P):
            for t in range(T):
                val = mdl["R"][p] / 12; b[mdl["ix"](p, t)] = (val, val)
    if sc in ("S0", "S2"):
        for m in range(M):
            for t in range(T): b[mdl["iI"](m, t)] = (0, 0)
    return b


def solve(year, sc, c_all, v_all, method="highs-ds", **kw):
    mdl = build(year, c_all, v_all, **kw)
    res = linprog(mdl["obj"], A_ub=mdl["Aub"], b_ub=mdl["bub"], A_eq=mdl["Aeq"], b_eq=mdl["beq"],
                  bounds=apply_scenario(mdl, sc), method=method)
    assert res.status == 0, res.message
    P, M = len(PRODUK), len(BAHAN); T = mdl["T"]; nx, ny = P * T, M * T
    x = res.x[:nx].reshape(P, T); y = res.x[nx:nx + ny].reshape(M, T); I = res.x[nx + ny:].reshape(M, T)
    nilai = (mdl["v"].T * x).sum(); beli = (mdl["c"].T * y).sum(); simpan = (mdl["h"][:, None] * I).sum()
    return dict(res=res, mdl=mdl, x=x, y=y, I=I, nilai=nilai, beli=beli, simpan=simpan,
                Z=nilai - beli - simpan, shadow_kap=-res.ineqlin.marginals)


if __name__ == "__main__":
    c_all, v_all = load_data()
    rows, out = [], {}
    for sc in ["S0", "S1", "S2", "S3"]:
        r = solve(2024, sc, c_all, v_all); out[sc] = r
        rows.append([sc, r["nilai"] / 1e6, r["beli"] / 1e6, r["simpan"] / 1e6, r["Z"] / 1e6])
    tab = pd.DataFrame(rows, columns=["Skenario", "Nilai produk", "Biaya beli", "Biaya simpan", "Margin Z"])
    z0 = tab.loc[0, "Margin Z"]
    tab["dZ vs S0 (juta)"] = tab["Margin Z"] - z0
    tab["dZ vs S0 (%)"] = 100 * tab["dZ vs S0 (juta)"] / z0
    tab["Perubahan biaya beli (%)"] = 100 * (tab["Biaya beli"] / tab.loc[0, "Biaya beli"] - 1)
    print("Tabel 3 replikasi (juta USD, 2024):\n", tab.round(2).to_string(index=False))
    print("\nArtikel: S0 936.80/679.82/0/256.98 | S1 +2.35% | S2 +1.38% | S3 +3.73% (USD 9.58 juta)")
    d1, d2, d3 = (tab["dZ vs S0 (juta)"][i] for i in (1, 2, 3))
    print(f"Aditivitas: S1+S2 = {d1 + d2:.2f} vs S3 = {d3:.2f}; porsi timing = {100 * d1 / d3:.0f}% (artikel 63%)")

    r3 = out["S3"]
    mix = pd.DataFrame({"Aktual": r3["mdl"]["R"], "Optimal S3": r3["x"].sum(1)}, index=PRODUK)
    mix["Perubahan (%)"] = 100 * (mix["Optimal S3"] / mix["Aktual"].replace(0, np.nan) - 1)
    print("\nTabel 4 replikasi:\n", mix.round(1).to_string())
    sp = r3["shadow_kap"]
    print(f"\nShadow price kapasitas S3: min {sp.min():.1f}, maks {sp.max():.1f}, rata-rata {sp.mean():.1f} USD/t (artikel 56-135, rata-rata 107.5)")
    tab.to_csv(ROOT / "output/tabel3_replikasi.csv", index=False)
    mix.to_csv(ROOT / "output/tabel4_replikasi.csv")
    pd.Series(sp, index=range(1, 13), name="shadow_price_kapasitas").to_csv(ROOT / "output/shadow_price_kapasitas_S3.csv")
