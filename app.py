"""Dasbor Streamlit Sederhana — Hasil S0–S3 & Analisis Sensitivitas LP Pupuk NPK.

Menjalankan:
    streamlit run app.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linprog
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_model import BAHAN, PRODUK, KAPASITAS  # noqa: E402
from model_lp import build, apply_scenario, solve  # noqa: E402

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
PALET = {
    "biru": "#257de0",
    "oranye": "#f47230",
    "hijau": "#00b894",
    "kuning": "#f2a600",
    "abu": "#64748b",
    "merah": "#e11d48",
}

DESKRIPSI_SC = {
    "S0": ("S0 — Baseline", "Produksi tetap (R/12) dan pembelian tepat waktu (tanpa stok gudang)."),
    "S1": ("S1 — Timing Pembelian", "Produksi tetap (R/12), pembelian & stok gudang dioptimalkan."),
    "S2": ("S2 — Bauran Produksi", "Bauran produksi fleksibel ±20%, pembelian tepat waktu (tanpa stok)."),
    "S3": ("S3 — Terintegrasi", "Kombinasi optimal bauran produksi ±20% dan timing pembelian + stok."),
}

st.set_page_config(
    page_title="LP Multi-Periode Pupuk NPK",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(37, 125, 224, 0.05);
        border: 1px solid rgba(37, 125, 224, 0.16);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def muat_data():
    c = pd.read_csv(ROOT / "data_clean/harga_bahan_baku.csv", index_col=0, parse_dates=True)
    v = pd.read_csv(ROOT / "data_clean/nilai_produk.csv", index_col=0, parse_dates=True)
    return c, v


@st.cache_data
def hitung_skenario(sc, K_val=None, delta_val=0.20, gudang_bln=1.0, eta_val=0.02):
    c_all, v_all = muat_data()
    K_pakai = KAPASITAS[2024] if K_val is None else K_val
    mdl = build(2024, c_all, v_all, eta=eta_val, delta=delta_val, K=K_pakai, storage_months=gudang_bln)
    bnd = apply_scenario(mdl, sc)
    res = linprog(
        mdl["obj"], A_ub=mdl["Aub"], b_ub=mdl["bub"],
        A_eq=mdl["Aeq"], b_eq=mdl["beq"], bounds=bnd, method="highs-ds",
    )
    if res.status != 0:
        return {"feasible": False, "message": res.message}

    P, M, T = len(PRODUK), len(BAHAN), mdl["T"]
    nx, ny = P * T, M * T
    x = res.x[:nx].reshape(P, T)
    y = res.x[nx : nx + ny].reshape(M, T)
    I = res.x[nx + ny :].reshape(M, T)
    nilai = float((mdl["v"].T * x).sum())
    beli = float((mdl["c"].T * y).sum())
    simpan = float((mdl["h"][:, None] * I).sum())
    return {
        "feasible": True,
        "x": x,
        "y": y,
        "I": I,
        "R": mdl["R"],
        "S": mdl["S"],
        "c": mdl["c"],
        "nilai": nilai,
        "beli": beli,
        "simpan": simpan,
        "Z": nilai - beli - simpan,
        "shadow_kap": -res.ineqlin.marginals,
    }


@st.cache_data
def hitung_kurva_sensitivitas():
    c_all, v_all = muat_data()
    K0 = KAPASITAS[2024]
    return {
        "K": pd.DataFrame([
            {"x": f * 100.0, "Z_juta": solve(2024, "S3", c_all, v_all, K=K0 * f)["Z"] / 1e6}
            for f in np.round(np.arange(0.80, 1.251, 0.025), 3)
        ]),
        "delta": pd.DataFrame([
            {"x": d * 100.0, "Z_juta": solve(2024, "S3", c_all, v_all, delta=d)["Z"] / 1e6}
            for d in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        ]),
        "gudang": pd.DataFrame([
            {"x": s, "Z_juta": solve(2024, "S3", c_all, v_all, storage_months=s)["Z"] / 1e6}
            for s in [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
        ]),
        "eta": pd.DataFrame([
            {"x": e * 100.0, "Z_juta": solve(2024, "S3", c_all, v_all, eta=e)["Z"] / 1e6}
            for e in [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
        ]),
    }


# ==============================================================================
# NAVIGASI SIDEBAR (1 HALAMAN PER BAGIAN)
# ==============================================================================
with st.sidebar:
    st.markdown("## 📊 LP Pupuk NPK")
    halaman = st.radio(
        "Pilih Halaman",
        options=[
            "Ringkasan S0–S3",
            "S0 — Baseline",
            "S1 — Timing Pembelian",
            "S2 — Bauran Produksi",
            "S3 — Terintegrasi",
            "Sensitivitas",
        ],
        key="nav_halaman",
    )
    st.divider()
    st.caption("Model LP Multi-Periode 2024  \nReplikasi Waluyo & Astuti (2026)")


# Hitung keempat skenario standar
hasil_standar = {sc: hitung_skenario(sc) for sc in ["S0", "S1", "S2", "S3"]}
r_s0 = hasil_standar["S0"]


# ==============================================================================
# HALAMAN 1: RINGKASAN S0–S3
# ==============================================================================
if halaman == "Ringkasan S0–S3":
    st.markdown("## Ringkasan Hasil Optimasi S0–S3 (2024)")
    st.caption("Perbandingan empat skenario evaluasi: Baseline (S0), Timing (S1), Mix (S2), dan Integrasi (S3).")

    cols = st.columns(4)
    for col, sc in zip(cols, ["S0", "S1", "S2", "S3"]):
        rk = hasil_standar[sc]
        dz = (rk["Z"] - r_s0["Z"]) / 1e6
        pct = 100.0 * (rk["Z"] - r_s0["Z"]) / r_s0["Z"]
        col.metric(
            DESKRIPSI_SC[sc][0],
            f"${rk['Z'] / 1e6:,.2f} Juta",
            "Tolok ukur" if sc == "S0" else f"{dz:+.2f} Juta ({pct:+.2f}%)",
            delta_color="off" if sc == "S0" else "normal",
        )

    rows = []
    for sc in ["S0", "S1", "S2", "S3"]:
        rk = hasil_standar[sc]
        rows.append({
            "Skenario": DESKRIPSI_SC[sc][0],
            "Nilai Produk (Juta USD)": round(rk["nilai"] / 1e6, 2),
            "Biaya Beli (Juta USD)": round(rk["beli"] / 1e6, 2),
            "Biaya Simpan (Juta USD)": round(rk["simpan"] / 1e6, 2),
            "Margin Z* (Juta USD)": round(rk["Z"] / 1e6, 2),
            "ΔZ vs S0 (Juta USD)": round((rk["Z"] - r_s0["Z"]) / 1e6, 2),
            "ΔZ vs S0 (%)": round(100.0 * (rk["Z"] - r_s0["Z"]) / r_s0["Z"], 2),
        })
    df_ringkas = pd.DataFrame(rows)

    kiri, kanan = st.columns([1.2, 1.0])
    with kiri:
        st.markdown("#### Tabel Perbandingan Skenario")
        st.dataframe(df_ringkas, use_container_width=True, hide_index=True)

    with kanan:
        fig = go.Figure(go.Bar(
            x=["S0", "S1", "S2", "S3"],
            y=[r["Margin Z* (Juta USD)"] for r in rows],
            text=[f"${r['Margin Z* (Juta USD)']:.2f}M" for r in rows],
            textposition="outside",
            marker_color=[PALET["abu"], PALET["biru"], PALET["oranye"], PALET["hijau"]],
        ))
        fig.update_layout(
            title="Margin Kontribusi Z* per Skenario",
            yaxis_title="Juta USD",
            yaxis_range=[240, 263],
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# HALAMAN 2–5: SATU HALAMAN PER SKENARIO (S0, S1, S2, S3)
# ==============================================================================
elif halaman.startswith(("S0", "S1", "S2", "S3")):
    sc = halaman.split("—")[0].strip()
    judul, ket = DESKRIPSI_SC[sc]
    rk = hasil_standar[sc]

    st.markdown(f"## {judul}")
    st.caption(ket)

    dz = (rk["Z"] - r_s0["Z"]) / 1e6
    pct = 100.0 * (rk["Z"] - r_s0["Z"]) / r_s0["Z"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Margin Kontribusi Z*",
        f"${rk['Z'] / 1e6:,.2f} Juta",
        "Tolok ukur" if sc == "S0" else f"{dz:+.2f} Juta ({pct:+.2f}%)",
        delta_color="off" if sc == "S0" else "normal",
    )
    c2.metric("Nilai Produk", f"${rk['nilai'] / 1e6:,.2f} Juta")
    c3.metric("Biaya Pembelian", f"${rk['beli'] / 1e6:,.2f} Juta")
    c4.metric("Biaya Simpan", f"${rk['simpan'] / 1e6:,.2f} Juta")

    kol_kiri, kol_kanan = st.columns(2)

    # Panel Kiri: Produksi (Tabel Ringkas + Grafik Produksi Bulanan)
    with kol_kiri:
        st.markdown("#### Bauran Produksi")
        fig_x = go.Figure()
        warna = [PALET["biru"], PALET["hijau"], PALET["oranye"], PALET["kuning"], PALET["merah"]]
        for idx, p_nm in enumerate(PRODUK):
            seri = rk["x"][idx]
            if seri.sum() > 0:
                fig_x.add_trace(go.Bar(
                    name=p_nm, x=BULAN, y=seri / 1e3,
                    marker_color=warna[idx % len(warna)],
                ))
        fig_x.update_layout(
            barmode="stack",
            title=dict(text="Produksi Bulanan (Ribu Ton)", y=0.96, x=0, xanchor="left"),
            yaxis_title="Ribu ton",
            height=370,
            margin=dict(l=20, r=20, t=50, b=75),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_x, use_container_width=True)

        df_prod = pd.DataFrame({
            "Produk": PRODUK,
            "Aktual (t)": np.round(rk["R"], 0),
            f"Optimal {sc} (t)": np.round(rk["x"].sum(1), 0),
            "Perubahan (%)": [
                round(100.0 * (rk["x"][i].sum() / rk["R"][i] - 1.0), 1) if rk["R"][i] > 0 else 0.0
                for i in range(len(PRODUK))
            ],
        })
        st.dataframe(df_prod, use_container_width=True, hide_index=True)

    # Panel Kanan: Pengadaan & Stok (1 bahan terpilih agar tidak ramai)
    with kol_kanan:
        st.markdown("#### Pengadaan & Stok Bahan Baku")
        bahan_pilih = st.selectbox("Pilih Bahan Baku", BAHAN, index=BAHAN.index("Asam fosfat"), key=f"bh_{sc}")
        m = BAHAN.index(bahan_pilih)

        fig_y = make_subplots(specs=[[{"secondary_y": True}]])
        fig_y.add_trace(
            go.Bar(x=BULAN, y=rk["y"][m] / 1e3, name="Pembelian (rb ton)", marker_color=PALET["biru"]),
            secondary_y=False,
        )
        fig_y.add_trace(
            go.Scatter(
                x=BULAN, y=rk["I"][m] / 1e3, mode="lines+markers",
                name="Stok Akhir (rb ton)", line=dict(color=PALET["hijau"], width=2.5),
            ),
            secondary_y=False,
        )
        fig_y.add_trace(
            go.Scatter(
                x=BULAN, y=rk["c"][:, m], mode="lines+markers",
                name="Harga (USD/t)", line=dict(color=PALET["oranye"], width=2, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_y.update_layout(
            title=dict(text=f"{bahan_pilih}: Pembelian, Stok & Harga", y=0.96, x=0, xanchor="left"),
            height=370,
            margin=dict(l=20, r=20, t=50, b=75),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        fig_y.update_yaxes(title_text="Ribu ton", secondary_y=False)
        fig_y.update_yaxes(title_text="USD/t", secondary_y=True)
        st.plotly_chart(fig_y, use_container_width=True)

        df_beli_ringkas = pd.DataFrame({
            "Bahan Baku": BAHAN,
            "Total Pembelian (t)": np.round(rk["y"].sum(1), 0),
            "Stok Puncak (t)": np.round(rk["I"].max(1), 0),
        })
        st.dataframe(df_beli_ringkas, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 6: SENSITIVITAS
# ==============================================================================
else:
    st.markdown("## Analisis Sensitivitas (Skenario S3)")
    st.caption("Geser parameter di bawah untuk melihat pengaruhnya terhadap margin optimal S3.")

    DEFAULTS = {"s_kap": 100, "s_delta": 20, "s_gud": 1.0, "s_eta": 2.0}
    for _k, _v in DEFAULTS.items():
        st.session_state.setdefault(_k, _v)

    def reset_sens():
        for _k, _v in DEFAULTS.items():
            st.session_state[_k] = _v

    p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 0.7])
    kap_pct = p1.slider("Kapasitas K (%)", 80, 125, step=5, key="s_kap")
    delta_pct = p2.slider("Pita Bauran δ (±%)", 0, 50, step=5, key="s_delta")
    gud_bln = p3.slider("Gudang (bulan)", 0.0, 3.0, step=0.25, key="s_gud")
    eta_pct = p4.slider("Biaya Simpan η (%/bln)", 0.0, 5.0, step=0.5, key="s_eta")
    p5.write("")
    p5.button("Reset", on_click=reset_sens, use_container_width=True)

    K_val = KAPASITAS[2024] * (kap_pct / 100.0)
    hasil_sens = hitung_skenario("S3", K_val=K_val, delta_val=delta_pct / 100.0, gudang_bln=gud_bln, eta_val=eta_pct / 100.0)

    if not hasil_sens["feasible"]:
        st.error(
            f"Kombinasi parameter tidak layak: kapasitas {kap_pct}% terlalu kecil untuk batas bawah pita δ = ±{delta_pct}%."
        )
    else:
        dz_standar = (hasil_sens["Z"] - hasil_standar["S3"]["Z"]) / 1e6
        m1, m2, m3 = st.columns(3)
        m1.metric("Margin Z* (S3 Simulasi)", f"${hasil_sens['Z'] / 1e6:,.2f} Juta", f"{dz_standar:+.2f} Juta vs S3 standar")
        m2.metric("Kapasitas Aktif", f"{K_val:,.0f} t/bln", f"{kap_pct}% dari standar")
        m3.metric("Biaya Simpan", f"${hasil_sens['simpan'] / 1e6:,.2f} Juta", f"Gudang {gud_bln:g} bln | η={eta_pct:g}%")

    kurva = hitung_kurva_sensitivitas()
    fig_s = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Margin Z* vs Kapasitas K (%)",
            "Margin Z* vs Lebar Pita δ (±%)",
            "Margin Z* vs Kapasitas Gudang (Bulan)",
            "Margin Z* vs Biaya Simpan η (%/bln)",
        ),
    )
    spek = [
        ("K", 1, 1, 100.0, float(kap_pct)),
        ("delta", 1, 2, 20.0, float(delta_pct)),
        ("gudang", 2, 1, 1.0, float(gud_bln)),
        ("eta", 2, 2, 2.0, float(eta_pct)),
    ]
    for kunci, r_i, c_i, base_x, cur_x in spek:
        dk = kurva[kunci]
        fig_s.add_trace(
            go.Scatter(x=dk["x"], y=dk["Z_juta"], mode="lines+markers", line=dict(color=PALET["biru"], width=2.5), showlegend=False),
            row=r_i, col=c_i,
        )
        fig_s.add_vline(x=base_x, line_dash="dot", line_color=PALET["abu"], row=r_i, col=c_i)
        if abs(cur_x - base_x) > 1e-6:
            fig_s.add_vline(x=cur_x, line_dash="dash", line_color=PALET["merah"], row=r_i, col=c_i)
        fig_s.update_yaxes(title_text="Juta USD", row=r_i, col=c_i)

    fig_s.update_layout(height=520, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_s, use_container_width=True)
