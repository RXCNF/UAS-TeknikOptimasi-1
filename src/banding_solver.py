"""Perbandingan metode solver & uji skala horizon (skenario S3).

Metode: HiGHS dual simplex (highs-ds), HiGHS interior point (highs-ipm), HiGHS otomatis (highs),
dan revised simplex buatan sendiri. Horizon T = 12, 24, 36, 48, 60 bulan yang berakhir Des 2024
(parameter pabrik 2024; harga historis). Uji skala ini murni komputasi, bukan skenario bisnis.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from model_lp import load_data, build, apply_scenario
from simpleks import revised_simplex

OUT = Path(__file__).resolve().parents[1] / "output"
ULANG = 3


def main():
    c_all, v_all = load_data()
    rows = []
    for T in [12, 24, 36, 48, 60]:
        start = pd.Timestamp("2024-12-01") - pd.DateOffset(months=T - 1)
        mdl = build(2024, c_all, v_all, T=T, start=start); bnd = apply_scenario(mdl, "S3")
        args = dict(A_ub=mdl["Aub"], b_ub=mdl["bub"], A_eq=mdl["Aeq"], b_eq=mdl["beq"], bounds=bnd)
        ref = None
        for metode in ["highs-ds", "highs-ipm", "highs", "simpleks sendiri"]:
            waktu = []
            for _ in range(ULANG if (metode != 'simpleks sendiri' or T <= 24) else 1):
                t0 = time.perf_counter()
                if metode == "simpleks sendiri":
                    s = revised_simplex(mdl["obj"], mdl["Aeq"], mdl["beq"], mdl["Aub"], mdl["bub"], bnd)
                    fun, nit = s["fun"], s["iter_fase1"] + s["iter_fase2"]
                else:
                    r = linprog(mdl["obj"], method=metode, **args); fun, nit = r.fun, r.nit
                waktu.append(time.perf_counter() - t0)
            ref = fun if ref is None else ref
            rows.append(dict(horizon_bulan=T, variabel=mdl["n"], kendala=mdl["Aeq"].shape[0] + mdl["Aub"].shape[0],
                             metode=metode, iterasi=nit, waktu_ms=1000 * np.median(waktu),
                             Z_juta=-fun / 1e6, selisih_Z_vs_ds=abs(fun - ref)))
            print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(OUT / "perbandingan_solver.csv", index=False)
    print(df.pivot(index="horizon_bulan", columns="metode", values="waktu_ms").round(1))
    print(df.pivot(index="horizon_bulan", columns="metode", values="iterasi"))


if __name__ == "__main__":
    main()
