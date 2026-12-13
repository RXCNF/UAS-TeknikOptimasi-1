"""Revised simplex dua fase dibuat sendiri (from scratch, NumPy + faktorisasi LU).

Langkah:
  1. Ubah LP berbatas ke bentuk standar  A x = b, x >= 0, b >= 0:
     - geser batas bawah (z = l + z'), variabel tetap (l = u) dihapus,
     - batas atas berhingga jadi baris  z'_j + w_j = u_j - l_j,
     - kendala <= diberi slack, baris dengan b < 0 dikali -1.
  2. Fase 1: minimalkan jumlah variabel artifisial -> basis layak awal.
  3. Fase 2: minimalkan fungsi objektif asli dari basis layak tsb.
  Pricing Dantzig (reduced cost paling negatif); jika objektif tidak membaik selama
  `stall` iterasi (degenerasi), pindah ke aturan Bland (anti-cycling).
"""
import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve


def ke_bentuk_standar(c, Aeq, beq, Aub, bub, bounds):
    n = len(c)
    lo = np.array([b[0] for b in bounds], float)
    up = np.array([np.inf if b[1] is None else b[1] for b in bounds], float)
    bebas = np.where(up - lo > 1e-12)[0]                 # variabel yang tidak tetap
    const = c @ lo
    rows, rhs, tipe = [], [], []                          # tipe: 'eq', 'ub', 'bnd'
    for A, b, t in ((Aeq, beq, "eq"), (Aub, bub, "ub")):
        for i in range(A.shape[0]):
            rows.append(A[i, bebas]); rhs.append(b[i] - A[i] @ lo); tipe.append(t)
    ub_idx = [k for k, j in enumerate(bebas) if np.isfinite(up[j])]
    for k in ub_idx:
        r = np.zeros(len(bebas)); r[k] = 1
        rows.append(r); rhs.append(up[bebas[k]] - lo[bebas[k]]); tipe.append("bnd")
    A = np.array(rows); b = np.array(rhs); m = len(b)
    n_slack = sum(t != "eq" for t in tipe)
    S = np.zeros((m, n_slack)); k = 0
    for i, t in enumerate(tipe):
        if t != "eq": S[i, k] = 1; k += 1
    A = np.hstack([A, S]); cc = np.concatenate([c[bebas], np.zeros(n_slack)])
    tanda = np.where(b < 0, -1.0, 1.0)
    A *= tanda[:, None]; b *= tanda
    return dict(A=A, b=b, c=cc, const=const, bebas=bebas, lo=lo, n_asli=n, n_var=len(bebas),
                tipe=np.array(tipe), tanda=tanda, n_eq=Aeq.shape[0], n_ub=Aub.shape[0])


def _simplex(A, b, c, basis, max_iter, tol, stall, log, fase, offset=0.0, sense=1.0):
    m, n = A.shape
    best, no_imp, bland = np.inf, 0, False
    for it in range(max_iter):
        lu = lu_factor(A[:, basis])
        xB = lu_solve(lu, b)
        pi = lu_solve(lu, c[basis], trans=1)
        obj = c[basis] @ xB
        log.append((fase, len(log), sense * (obj + offset), bland))
        if obj < best - 1e-9 * max(1, abs(best)): best, no_imp = obj, 0
        else: no_imp += 1
        if no_imp > stall: bland = True
        rc = c - A.T @ pi
        rc[basis] = 0
        cand = np.where(rc < -tol)[0]
        if len(cand) == 0:
            return basis, xB, pi, "optimal", it
        e = cand[0] if bland else cand[np.argmin(rc[cand])]
        d = lu_solve(lu, A[:, e])
        pos = d > tol
        if not pos.any():
            return basis, xB, pi, "unbounded", it
        ratio = np.full(m, np.inf); ratio[pos] = xB[pos] / d[pos]
        rmin = ratio.min()
        ties = np.where(ratio <= rmin + 1e-12 * max(1, rmin))[0]
        r = ties[np.argmin(np.array(basis)[ties])] if bland else ties[np.argmax(d[ties])]
        basis[r] = e
        if bland and obj < best - 1e-9 * max(1, abs(best)): bland = False
    return basis, xB, pi, "max_iter", max_iter


def revised_simplex(c, Aeq, beq, Aub, bub, bounds, max_iter=20000, tol=1e-9, stall=50):
    t0 = time.perf_counter()
    sf = ke_bentuk_standar(c, Aeq, beq, Aub, bub, bounds)
    A, b, cs = sf["A"], sf["b"], sf["c"]
    m, n = A.shape
    n_struct = sf["n_var"]
    # basis awal: slack (koefisien +1) bila ada; sisanya artifisial
    basis, art_rows = [], []
    for i in range(m):
        col = n_struct + np.sum(sf["tipe"][:i] != "eq") if sf["tipe"][i] != "eq" else None
        if col is not None and sf["tanda"][i] > 0: basis.append(col)
        else: basis.append(None); art_rows.append(i)
    Aart = np.zeros((m, len(art_rows)))
    for k, i in enumerate(art_rows): Aart[i, k] = 1; basis[i] = n + k
    A1 = np.hstack([A, Aart]); c1 = np.concatenate([np.zeros(n), np.ones(len(art_rows))])
    log = []
    # ---------------- Fase 1
    basis, xB, _, st, it1 = _simplex(A1, b, c1, basis, max_iter, tol, stall, log, 1)
    if c1[basis] @ xB > 1e-6 * max(1, np.abs(b).max()):
        raise RuntimeError("LP tidak layak (fase 1 > 0)")
    # keluarkan artifisial yang masih di basis (nilainya 0)
    keep = np.ones(m, bool)
    for r, j in enumerate(list(basis)):
        if j >= n:
            lu = lu_factor(A1[:, basis]); row = lu_solve(lu, np.eye(m)[r], trans=1) @ A
            cand = [k for k in np.where(np.abs(row) > 1e-9)[0] if k not in basis]
            if cand: basis[r] = cand[0]
            else: keep[r] = False                       # baris redundan
    A2, b2 = A[keep], b[keep]; basis = [j for j, k in zip(basis, keep) if k]
    # ---------------- Fase 2  (objektif dicatat sebagai Z = -(c'x + const))
    basis, xB, pi, st, it2 = _simplex(A2, b2, cs, basis, max_iter, tol, stall, log, 2,
                                      offset=sf["const"], sense=-1.0)
    x = np.zeros(n); x[basis] = xB
    z = sf["lo"].copy(); z[sf["bebas"]] += x[:n_struct]
    # dual untuk baris asli (kembalikan tanda baris yang tadi dikali -1)
    pi_full = np.zeros(m); pi_full[keep] = pi; pi_full *= sf["tanda"]
    return dict(z=z, fun=c @ z, status=st, iter_fase1=it1, iter_fase2=it2, log=log,
                dual_eq=pi_full[:sf["n_eq"]], dual_ub=pi_full[sf["n_eq"]:sf["n_eq"] + sf["n_ub"]],
                waktu=time.perf_counter() - t0, ukuran=(m, n + len(art_rows)))


if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path
    from scipy.optimize import linprog
    from model_lp import load_data, build, apply_scenario
    OUT = Path(__file__).resolve().parents[1] / "output"
    c_all, v_all = load_data()
    rows, logs = [], []
    for sc in ["S0", "S1", "S2", "S3"]:
        mdl = build(2024, c_all, v_all); bnd = apply_scenario(mdl, sc)
        h = linprog(mdl["obj"], A_ub=mdl["Aub"], b_ub=mdl["bub"], A_eq=mdl["Aeq"], b_eq=mdl["beq"], bounds=bnd, method="highs-ds")
        s = revised_simplex(mdl["obj"], mdl["Aeq"], mdl["beq"], mdl["Aub"], mdl["bub"], bnd)
        rows.append(dict(Skenario=sc, Z_HiGHS=-h.fun, Z_simpleks=-s["fun"], selisih_Z=abs(h.fun - s["fun"]),
                         maks_selisih_x=np.abs(h.x - s["z"]).max(),
                         maks_selisih_dual_kapasitas=np.abs(h.ineqlin.marginals - s["dual_ub"]).max(),
                         maks_selisih_dual_stok=np.abs(h.eqlin.marginals - s["dual_eq"]).max(),
                         iter_fase1=s["iter_fase1"], iter_fase2=s["iter_fase2"], iter_HiGHS=h.nit,
                         waktu_s=s["waktu"], ukuran_std=f"{s['ukuran'][0]}x{s['ukuran'][1]}", status=s["status"]))
        logs += [(sc, f, i, o, bl) for f, i, o, bl in s["log"]]
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    tab.to_csv(OUT / "validasi_simpleks_vs_highs.csv", index=False)
    pd.DataFrame(logs, columns=["skenario", "fase", "iterasi", "objektif", "bland"]).to_csv(OUT / "konvergensi_simpleks.csv", index=False)
