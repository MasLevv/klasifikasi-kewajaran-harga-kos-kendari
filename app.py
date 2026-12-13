"""Aplikasi demo: Klasifikasi Kewajaran Harga Kos Mahasiswa Kendari.

Menggabungkan Decision Tree + KNN (machine learning) dengan
Forward Chaining + Certainty Factor (AI klasik).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rules  # noqa: E402  (rules.py berada di folder yang sama)

URUTAN_KELAS = ["Murah", "Wajar", "Mahal"]
HARGA_MIN_DATA, HARGA_MAKS_DATA = 300000, 1500000

st.set_page_config(
    page_title="Kewajaran Harga Kos Kendari",
    page_icon="🏠",
    layout="wide",
)


# ---------------------------------------------------------------- sumber daya
@st.cache_resource
def muat_sumber():
    """Memuat model, encoder, fitur, dan CF hasil kalibrasi notebook."""
    cf_path = BASE / "cf_terkalibrasi.json"
    if not cf_path.exists():
        raise FileNotFoundError(
            "cf_terkalibrasi.json tidak ditemukan. Jalankan notebook untuk "
            "menghasilkan file CF terbaru."
        )

    return {
        "dt": joblib.load(BASE / "model_dt.joblib"),
        "knn": joblib.load(BASE / "model_knn.joblib"),
        "fitur": joblib.load(BASE / "daftar_fitur.joblib"),
        "kamus": joblib.load(BASE / "kamus_encoding.joblib"),
        "cf": json.loads(cf_path.read_text(encoding="utf-8")),
    }


def olah_fitur(d, kamus):
    """Sama dengan olah_fitur pada notebook (18 fitur)."""
    o = pd.DataFrame(index=d.index)
    o["jarak"] = d["jarak"].map(kamus["peta_jarak"])
    o["harga_sewa"] = d["harga_sewa"]
    o["ukuran_kamar"] = d["ukuran_kamar"].map(kamus["peta_ukuran"])
    o["kondisi"] = d["kondisi_bangunan"].map(kamus["peta_kondisi"])

    for t in ["Putra", "Putri", "Campur"]:
        o["tipe_" + t.lower()] = (d["tipe_penghuni"] == t).astype(int)

    for f in kamus["daftar_fasilitas"]:
        nama = "f_" + f.split(" (")[0].lower().replace(" ", "_")
        o[nama] = d["fasilitas"].fillna("Tidak ada fasilitas").apply(
            lambda s: int(f in [x.strip() for x in s.split(",")])
        )

    kol_f = [c for c in o.columns if c.startswith("f_")]
    o["jumlah_fasilitas"] = o[kol_f].sum(axis=1)
    o["harga_per_fasilitas"] = o["harga_sewa"] / (1 + o["jumlah_fasilitas"])
    return o


def analisis(masukan, sumber, cf_aturan):
    """Menjalankan model, aturan, dan penggabungan untuk satu input."""
    kamus = sumber["kamus"]
    baris = pd.DataFrame([{
        "jarak": masukan["jarak"],
        "harga_sewa": masukan["harga"],
        "tipe_penghuni": masukan["tipe"],
        "ukuran_kamar": masukan["ukuran"],
        "fasilitas": ", ".join(masukan["fasilitas"])
        if masukan["fasilitas"] else "Tidak ada fasilitas",
        "kondisi_bangunan": masukan["kondisi"],
    }])

    X = olah_fitur(baris, kamus)[sumber["fitur"]]

    # Machine Learning: rata-rata probabilitas Decision Tree dan KNN.
    kelas_dt = list(sumber["dt"].classes_)
    kelas_knn = list(sumber["knn"].classes_)
    if kelas_dt != kelas_knn:
        raise ValueError(
            "Urutan kelas Decision Tree dan KNN berbeda. Periksa artefak model."
        )

    p_dt = sumber["dt"].predict_proba(X)[0]
    p_knn = sumber["knn"].predict_proba(X)[0]
    p_gab = (p_dt + p_knn) / 2
