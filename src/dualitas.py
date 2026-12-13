"""Analisis dualitas lengkap untuk skenario S3 tahun 2024 (pembeda proyek dari artikel).

1. Menurunkan & menyelesaikan model DUAL secara eksplisit -> cek strong duality.
2. Cek complementary slackness pada solusi primal HiGHS.
3. Interpretasi semua harga bayangan: bahan baku per bulan, gudang, band mix, kapasitas.
4. Verifikasi harga bayangan dengan beda hingga (+-100 t) dan kurva parametrik.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from model_lp import load_data, build, apply_scenario, solve
from data_model import BAHAN, PRODUK, KAPPA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
YEAR, SC = 2024, "S3"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def solve_lp(mdl, bounds, method="highs-ds"):
    return linprog(mdl["obj"], A_ub=mdl["Aub"], b_ub=mdl["bub"], A_eq=mdl["Aeq"], b_eq=mdl["beq"],
                   bounds=bounds, method=method)


def dual_eksplisit(mdl, bounds):
    """Primal (min): c'z, A_eq z = b_eq, A_ub z <= b_ub, l <= z <= u.
    Dual  (max): b_eq'lam + b_ub'mu + l'alpha + u'beta
                 s.t. A_eq'lam + A_ub'mu + alpha + beta = c,  lam bebas, mu<=0, alpha>=0, beta<=0."""
    c, Aeq, beq, Aub, bub = mdl["obj"], mdl["Aeq"], mdl["beq"], mdl["Aub"], mdl["bub"]
    n = len(c); meq, mub = Aeq.shape[0], Aub.shape[0]
    lo = np.array([b[0] for b in bounds], float)
    up = np.array([np.inf if b[1] is None else b[1] for b in bounds], float)
    fin_u = np.where(np.isfinite(up))[0]
    nu = len(fin_u)
    # kolom variabel dual: [lam (meq) | mu (mub) | alpha (n) | beta (nu)]
    Ad = np.hstack([Aeq.T, Aub.T, np.eye(n), np.eye(n)[:, fin_u]])
    obj = -np.concatenate([beq, bub, lo, up[fin_u]])          # max -> min dengan tanda negatif
    bnd = [(None, None)] * meq + [(None, 0)] * mub + [(0, None)] * n + [(None, 0)] * nu
    r = linprog(obj, A_eq=Ad, b_eq=c, bounds=bnd, method="highs-ds")
    assert r.status == 0, r.message
    return -r.fun, r


def main():
    c_all, v_all = load_data()
    mdl = build(YEAR, c_all, v_all)
    bounds = apply_scenario(mdl, SC)
    res = solve_lp(mdl, bounds)
    T, P, M = mdl["T"], len(PRODUK), len(BAHAN)
    z = res.x; Z = -res.fun
    lines = []
    p = lambda s="": (print(s), lines.append(s))

    # ---- 1. strong duality
    D, rdual = dual_eksplisit(mdl, bounds)
    p("=== 1. STRONG DUALITY (S3, 2024) ===")
    p(f"Primal: min (-Z) = {res.fun:,.2f}  ->  Z* = {Z:,.2f} USD")
    p(f"Dual  : max      = {D:,.2f}")
    p(f"Selisih primal-dual = {abs(res.fun - D):.6f} USD  (relatif {abs(res.fun - D) / abs(res.fun):.2e})")
    p(f"Ukuran: primal {mdl['n']} variabel x {mdl['Aeq'].shape[0] + mdl['Aub'].shape[0]} kendala; "
      f"dual {len(rdual.x)} variabel x {mdl['n']} kendala")

    # ---- 2. complementary slackness
    lo = np.array([b[0] for b in bounds]); up = np.array([np.inf if b[1] is None else b[1] for b in bounds])
    slack_cap = mdl["bub"] - mdl["Aub"] @ z
    cs = {
        "kapasitas: mu_t x slack_t": np.max(np.abs(res.ineqlin.marginals * slack_cap)),
        "batas bawah: alpha_j x (z_j - l_j)": np.max(np.abs(res.lower.marginals * (z - lo))),
        "batas atas: beta_j x (u_j - z_j)": np.max(np.abs(res.upper.marginals * np.where(np.isfinite(up), up - z, 0))),
    }
    rc = mdl["obj"] - mdl["Aeq"].T @ res.eqlin.marginals - mdl["Aub"].T @ res.ineqlin.marginals \
         - res.lower.marginals - res.upper.marginals
    cs["kelayakan dual: |c - A'y - alpha - beta|"] = np.max(np.abs(rc))
    p("\n=== 2. COMPLEMENTARY SLACKNESS (nilai maks pelanggaran, idealnya ~0) ===")
    for k, v in cs.items(): p(f"  {k:45s} {v:.2e}")

    # ---- 3a. harga bayangan bahan baku per bulan (dual keseimbangan stok)
    lam = -res.eqlin.marginals.reshape(M, T)          # USD per ton tambahan bahan m di bulan t
    harga = mdl["c"].T
    y = z[P * T:P * T + M * T].reshape(M, T); I = z[P * T + M * T:].reshape(M, T)
    hb = pd.DataFrame(lam, index=BAHAN, columns=BULAN)
    hb.round(2).to_csv(OUT / "dual_harga_bayangan_bahan.csv")
    p("\n=== 3a. HARGA BAYANGAN BAHAN BAKU (dual pers. 5), USD/t ===")
    p("Aturan: jika dibeli di bulan t (y>0) maka harga bayangan = harga beli; jika < harga beli, bahan bulan itu")
    p("lebih murah dipasok dari stok bulan sebelumnya (beli lebih awal + biaya simpan).")
    rows = []
    for m, nm in enumerate(BAHAN):
        gap = harga[m] - lam[m]
        rows.append([nm, harga[m].mean(), lam[m].mean(), int((gap > 1e-6).sum()), gap.max(),
                     int((y[m] > 1e-6).sum()), int((I[m] > 1e-6).sum())])
    tb = pd.DataFrame(rows, columns=["Bahan", "Harga beli rata2", "Harga bayangan rata2",
                                     "Bulan dipasok dari stok", "Hemat maks/t", "Bulan beli", "Bulan ada stok"])
    p(tb.round(2).to_string(index=False)); tb.round(3).to_csv(OUT / "dual_ringkasan_bahan.csv", index=False)
    cek = np.max(np.abs((harga - lam)[y > 1e-6]))
    p(f"Cek teori: maks |harga - harga bayangan| pada bulan yang ada pembelian = {cek:.2e}")

    # ---- 3b. nilai kapasitas gudang (dual batas atas I)
    iI = lambda m, t: mdl["iI"](m, t)
    gud = np.array([[-res.upper.marginals[iI(m, t)] if t < T - 1 else 0 for t in range(T)] for m in range(M)])
    gd = pd.DataFrame(gud, index=BAHAN, columns=BULAN)
    gd.round(3).to_csv(OUT / "dual_gudang.csv")
    p("\n=== 3b. NILAI GUDANG (dual batas atas stok), USD per ton ruang per bulan ===")
    full = pd.Series({nm: int(((I[m] >= mdl['S'][m] - 1e-6) & (mdl['S'][m] > 0)).sum()) for m, nm in enumerate(BAHAN)})
    gs = pd.DataFrame({"Kapasitas gudang (t)": mdl["S"].round(0), "Bulan gudang penuh": full,
                       "Nilai +1 t gudang sepanjang tahun (USD)": gud.sum(1).round(2)}, index=BAHAN)
    gs = gs.astype(object); gs.loc["Urea"] = ["n/a (tidak bisa disimpan)", "-", "-"]
    gs.to_csv(OUT / "dual_gudang_ringkasan.csv")
    p(gs.to_string())

    # ---- 3c. nilai band mix (dual batas x)
    ix = lambda pp, t: mdl["ix"](pp, t)
    up_v = np.array([[-res.upper.marginals[ix(pp, t)] for t in range(T)] for pp in range(P)])
    lo_v = np.array([[res.lower.marginals[ix(pp, t)] for t in range(T)] for pp in range(P)])
    mx = pd.DataFrame({
        "Bulan di batas atas": (up_v > 1e-6).sum(1), "Nilai +1 t batas atas (USD/t, rata2)": np.where((up_v > 1e-6).any(1), up_v.sum(1) / np.maximum((up_v > 1e-6).sum(1), 1), 0),
        "Bulan di batas bawah": (lo_v > 1e-6).sum(1), "Biaya +1 t batas bawah (USD/t, rata2)": np.where((lo_v > 1e-6).any(1), lo_v.sum(1) / np.maximum((lo_v > 1e-6).sum(1), 1), 0),
    }, index=PRODUK)
    p("\n=== 3c. HARGA BAYANGAN BAND MIX (dual pers. 8) ===")
    p(mx.round(2).to_string()); mx.round(3).to_csv(OUT / "dual_band_mix.csv")
    p("Catatan: SP-20 punya band [0,0] karena tidak diproduksi di 2024 (R=0); dualnya = margin yang 'hilang' per ton.")

    # ---- 3d. kapasitas: dual vs beda hingga
    mu = -res.ineqlin.marginals
    fd = []
    for t in range(T):
        b2 = mdl["bub"].copy()
        z_ = []
        for d in (-100, 100):
            b2[t] = mdl["bub"][t] + d
            r = linprog(mdl["obj"], A_ub=mdl["Aub"], b_ub=b2, A_eq=mdl["Aeq"], b_eq=mdl["beq"], bounds=bounds, method="highs-ds")
            z_.append(-r.fun)
        fd.append([BULAN[t], mu[t], (Z - z_[0]) / 100, (z_[1] - Z) / 100])
    fd = pd.DataFrame(fd, columns=["Bulan", "Dual (HiGHS)", "Beda hingga kiri", "Beda hingga kanan"])
    p("\n=== 3d. SHADOW PRICE KAPASITAS: dual vs beda hingga +-100 t (USD per t T15-eq) ===")
    p(fd.round(2).to_string(index=False)); fd.round(3).to_csv(OUT / "dual_kapasitas_beda_hingga.csv", index=False)
    p(f"Unik (kiri = kanan = dual) di {int(np.isclose(fd.iloc[:,1], fd.iloc[:,2], atol=.01).__and__(np.isclose(fd.iloc[:,1], fd.iloc[:,3], atol=.01)).sum())} dari 12 bulan")

    # ---- 4. kurva parametrik (sensitivitas)
    par = []
    for f in np.round(np.arange(0.80, 1.201, 0.02), 2):
        par.append(("kapasitas_K", f, solve(YEAR, SC, c_all, v_all, K=mdl["K"] * f)["Z"]))
    for d in [0, .05, .1, .15, .2, .25, .3, .4, .5]:
        par.append(("band_delta", d, solve(YEAR, SC, c_all, v_all, delta=d)["Z"]))
    for s in [0, .25, .5, .75, 1, 1.5, 2, 3]:
        par.append(("gudang_bulan", s, solve(YEAR, SC, c_all, v_all, storage_months=s)["Z"]))
    for e in [.005, .01, .02, .03, .04, .05]:
        par.append(("holding_eta", e, solve(YEAR, SC, c_all, v_all, eta=e)["Z"]))
    pr = pd.DataFrame(par, columns=["parameter", "nilai", "Z"]); pr["Z_juta"] = pr.Z / 1e6
    pr.to_csv(OUT / "sensitivitas_parametrik.csv", index=False)
    p("\n=== 4. SENSITIVITAS PARAMETRIK (Z, juta USD) ===")
    for k, g in pr.groupby("parameter", sort=False):
        p(f"  {k:13s}: " + ", ".join(f"{a:g}->{b:.2f}" for a, b in zip(g.nilai, g.Z_juta)))
    (OUT / "ringkasan_dualitas.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
