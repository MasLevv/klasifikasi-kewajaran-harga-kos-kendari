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
HARGA_MIN_DATA, HARGA_MAKS_DATA = 300000, 1500000   # rentang harga pada data latih

st.set_page_config(page_title="Kewajaran Harga Kos Kendari", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- sumber daya
@st.cache_resource
def muat_sumber():
    return {
        "dt": joblib.load(BASE / "model_dt.joblib"),
        "knn": joblib.load(BASE / "model_knn.joblib"),
        "fitur": joblib.load(BASE / "daftar_fitur.joblib"),
        "kamus": joblib.load(BASE / "kamus_encoding.joblib"),
        "cf": json.loads((BASE / "cf_terkalibrasi.json").read_text()),
    }


def olah_fitur(d, kamus):
    """Sama persis dengan olah_fitur di notebook (bagian 5.3)."""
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
    """Menjalankan seluruh alur untuk satu input: model, aturan, lalu penggabungan."""
    kamus = sumber["kamus"]
    baris = pd.DataFrame([{
        "jarak": masukan["jarak"],
        "harga_sewa": masukan["harga"],
        "tipe_penghuni": masukan["tipe"],
        "ukuran_kamar": masukan["ukuran"],
        "fasilitas": ", ".join(masukan["fasilitas"]) if masukan["fasilitas"] else "Tidak ada fasilitas",
        "kondisi_bangunan": masukan["kondisi"],
    }])
    X = olah_fitur(baris, kamus)[sumber["fitur"]]

    kelas = list(sumber["dt"].classes_)
    p_dt = sumber["dt"].predict_proba(X)[0]
    p_knn = sumber["knn"].predict_proba(X)[0]
    p_gab = (p_dt + p_knn) / 2
    idx = int(p_gab.argmax())
    kelas_model, prob_model = kelas[idx], float(p_gab[idx])

    fakta = rules.turunkan_fakta(
        harga=masukan["harga"],
        fasilitas=masukan["fasilitas"],
        ukuran=kamus["peta_ukuran"][masukan["ukuran"]],
        kondisi=kamus["peta_kondisi"][masukan["kondisi"]],
        jarak=kamus["peta_jarak"][masukan["jarak"]],
    )
    kelas_aturan, cf, cf_kelas, menyala, memori = rules.forward_chaining(fakta, cf_aturan)
    keputusan = rules.gabungkan(kelas_model, prob_model, kelas_aturan, cf)

    return {
        "kelas": kelas, "p_dt": p_dt, "p_knn": p_knn, "p_gab": p_gab,
        "pred_dt": sumber["dt"].predict(X)[0], "pred_knn": sumber["knn"].predict(X)[0],
        "kelas_model": kelas_model, "prob_model": prob_model,
        "fakta": {k: v for k, v in fakta.items() if not k.startswith("_")},
        "isi": memori.get("isi"), "kelas_aturan": kelas_aturan, "cf": cf,
        "cf_kelas": cf_kelas, "menyala": menyala, "keputusan": keputusan,
    }


sumber = muat_sumber()
kamus = sumber["kamus"]

# ---------------------------------------------------------------- sidebar: ubah CF
with st.sidebar:
    st.header("Ubah nilai CF aturan")
    st.caption("Untuk eksperimen dan demo. Hasil di halaman utama langsung ikut berubah. "
               "Muat ulang halaman untuk mengembalikan nilai awal.")
    cf_aturan = dict(sumber["cf"])
    for id_, syarat, attr, nilai, _ in rules.ATURAN:
        if attr != "kelas":
            continue
        cf_aturan[id_] = st.slider(
            rules.teks_aturan(id_), 0.0, 1.0, float(sumber["cf"][id_]), 0.01, key="cf_" + id_
        )

# ---------------------------------------------------------------- judul
st.title("🏠 Kewajaran Harga Kos Mahasiswa Kendari")
st.caption(
    "Klasifikasi Murah / Wajar / Mahal dengan Decision Tree dan KNN, dipadukan dengan "
    "Forward Chaining dan Certainty Factor. Proyek Final Kecerdasan Buatan."
)

# ---------------------------------------------------------------- form input
with st.form("form_kos"):
    st.subheader("Data kos")
    k1, k2 = st.columns(2)
    with k1:
        harga = st.number_input("Biaya sewa per bulan (Rp)", min_value=100000, max_value=5000000,
                                value=600000, step=25000)
        jarak = st.selectbox("Jarak ke tempat beraktivitas utama", list(kamus["peta_jarak"].keys()), index=1)
        ukuran = st.selectbox("Perkiraan ukuran kamar", list(kamus["peta_ukuran"].keys()), index=1)
    with k2:
        kondisi = st.selectbox("Kondisi bangunan dan kamar", list(kamus["peta_kondisi"].keys()), index=1)
        tipe = st.selectbox("Tipe penghuni kos", ["Putra", "Putri", "Campur"])
        fasilitas = st.multiselect("Fasilitas yang sudah termasuk dalam harga sewa",
                                   kamus["daftar_fasilitas"],
                                   default=["Air", "Kamar mandi dalam", "Parkir motor"])
    dikirim = st.form_submit_button("Analisis")

if dikirim:
    st.session_state["masukan"] = {
        "harga": int(harga), "jarak": jarak, "ukuran": ukuran, "kondisi": kondisi,
        "tipe": tipe, "fasilitas": list(fasilitas),
    }

# ---------------------------------------------------------------- hasil
if "masukan" not in st.session_state:
    st.info("Isi data kos di atas, lalu klik **Analisis**.")
else:
    masukan = st.session_state["masukan"]
    hasil = analisis(masukan, sumber, cf_aturan)
    kp = hasil["keputusan"]

    if not (HARGA_MIN_DATA <= masukan["harga"] <= HARGA_MAKS_DATA):
        st.warning("Harga ini berada di luar rentang data latih "
                   f"(Rp{HARGA_MIN_DATA:,} sampai Rp{HARGA_MAKS_DATA:,}), sehingga hasilnya kurang andal.")

    st.subheader("Keputusan sistem")
    if kp["status"] == "Sepakat":
        st.success(f"**{kp['kelas']}**. Model dan aturan sepakat. "
                   f"Tingkat keyakinan sistem: {kp['keyakinan']:.2f}")
    elif kp["status"] == "Perlu ditinjau":
        st.warning(f"**Perlu ditinjau.** Model menilai **{kp['model']}**, "
                   f"sedangkan aturan menilai **{kp['aturan']}**. "
                   "Dua pendekatan memberi hasil berbeda, jadi sistem tidak memaksakan satu kesimpulan.")
    else:
        st.info(f"Tidak ada aturan yang menyala. Hasil hanya dari model: **{kp['kelas']}** "
                f"(probabilitas {kp['keyakinan']:.2f}).")
    st.caption("Tingkat keyakinan adalah ukuran kepercayaan sistem, bukan probabilitas bahwa hasilnya benar.")

    kolom_model, kolom_aturan = st.columns(2)

    with kolom_model:
        st.subheader("Machine learning")
        st.write(f"Decision Tree: **{hasil['pred_dt']}**")
        st.write(f"KNN: **{hasil['pred_knn']}**")
        st.write(f"Rata-rata keduanya: **{hasil['kelas_model']}** (probabilitas {hasil['prob_model']:.2f})")
        grafik = pd.DataFrame({"Probabilitas": hasil["p_gab"]}, index=hasil["kelas"]).loc[URUTAN_KELAS]
        st.bar_chart(grafik)

    with kolom_aturan:
        st.subheader("Forward chaining dan CF")
        st.write(f"Isi kos (fasilitas, kondisi, ukuran): **{hasil['isi']}**")
        if hasil["kelas_aturan"] is None:
            st.write("Tidak ada aturan yang menyala.")
        else:
            st.write(f"Kesimpulan aturan: **{hasil['kelas_aturan']}** (CF {hasil['cf']:.2f})")
            st.write("CF gabungan tiap kelas:")
            st.dataframe(pd.DataFrame(
                {"CF": {k: round(v, 3) for k, v in hasil["cf_kelas"].items()}}
            ).reindex([k for k in URUTAN_KELAS if k in hasil["cf_kelas"]]))
        with st.expander("Aturan yang menyala"):
            for id_ in hasil["menyala"]:
                st.write(f"- {rules.teks_aturan(id_)}  (CF {cf_aturan[id_]:.2f})")
        with st.expander("Fakta yang diturunkan dari input"):
            st.write(hasil["fakta"])

# ---------------------------------------------------------------- catatan
with st.expander("Tentang sistem dan batasannya"):
    st.markdown(
        "- Data berasal dari **126 responden** survei mahasiswa di Kendari (anonim, tanpa identitas "
        "responden maupun pemilik kos) dan hanya dipakai untuk keperluan akademik.\n"
        "- Label Murah, Wajar, dan Mahal adalah **persepsi responden**, bukan standar harga resmi.\n"
        "- Sampel tidak acak dan relatif kecil, sehingga hasil tidak mewakili seluruh mahasiswa Kendari.\n"
        "- Bobot fasilitas dan nilai CF awal adalah penilaian perancang, lalu dikalibrasi dengan data latih.\n"
        "- Hasil ini hanya alat bantu pertimbangan, **bukan keputusan**. Bandingkan juga dengan kondisi "
        "nyata dan penawaran kos lain."
    )