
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
import rules  # noqa: E402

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
        "fasilitas": (
            ", ".join(masukan["fasilitas"])
            if masukan["fasilitas"]
            else "Tidak ada fasilitas"
        ),
        "kondisi_bangunan": masukan["kondisi"],
    }])

    X = olah_fitur(baris, kamus)[sumber["fitur"]]

    # Machine Learning: rata-rata probabilitas Decision Tree dan KNN.
    kelas_dt = list(sumber["dt"].classes_)
    kelas_knn = list(sumber["knn"].classes_)

    if kelas_dt != kelas_knn:
        raise ValueError(
            "Urutan kelas Decision Tree dan KNN berbeda. "
            "Periksa artefak model."
        )

    p_dt = sumber["dt"].predict_proba(X)[0]
    p_knn = sumber["knn"].predict_proba(X)[0]
    p_gab = (p_dt + p_knn) / 2

    idx = int(p_gab.argmax())
    kelas_model, prob_model = kelas_dt[idx], float(p_gab[idx])

    # Fakta untuk Forward Chaining + CF.
    fakta = rules.turunkan_fakta(
        harga=masukan["harga"],
        fasilitas=masukan["fasilitas"],
        ukuran=kamus["peta_ukuran"][masukan["ukuran"]],
        kondisi=kamus["peta_kondisi"][masukan["kondisi"]],
        jarak=kamus["peta_jarak"][masukan["jarak"]],
    )

    kelas_aturan, cf, cf_kelas, menyala, memori = (
        rules.forward_chaining(fakta, cf_aturan)
    )

    # Membedakan tidak ada aturan aktif, CF nol, dan konflik CF.
    aturan_kelas_aktif = [
        id_ for id_ in menyala
        if any(
            r[0] == id_ and r[2] == "kelas"
            for r in rules.ATURAN
        )
    ]

    if kelas_aturan is not None:
        alasan_aturan = "Kesimpulan tersedia"
    elif not aturan_kelas_aktif:
        alasan_aturan = "Tidak ada aturan klasifikasi yang aktif"
    elif not cf_kelas:
        alasan_aturan = "Aturan aktif, tetapi tidak ada dukungan CF positif"
    else:
        alasan_aturan = "Tidak konklusif karena nilai CF tertinggi seri"

    keputusan = rules.gabungkan(
        kelas_model,
        prob_model,
        kelas_aturan,
        cf
    )

    return {
        "kelas": kelas_dt,
        "p_dt": p_dt,
        "p_knn": p_knn,
        "p_gab": p_gab,
        "pred_dt": sumber["dt"].predict(X)[0],
        "pred_knn": sumber["knn"].predict(X)[0],
        "kelas_model": kelas_model,
        "prob_model": prob_model,
        "fakta": {
            k: v for k, v in fakta.items()
            if not k.startswith("_")
        },
        "isi": memori.get("isi"),
        "kelas_aturan": kelas_aturan,
        "cf": cf,
        "cf_kelas": cf_kelas,
        "menyala": menyala,
        "aturan_kelas_aktif": aturan_kelas_aktif,
        "alasan_aturan": alasan_aturan,
        "keputusan": keputusan,
    }


# ---------------------------------------------------------------- muat sumber daya
try:
    sumber = muat_sumber()
except Exception as exc:
    st.error(f"Gagal memuat komponen sistem: {exc}")
    st.stop()

kamus = sumber["kamus"]

# Periksa kelengkapan file CF.
aturan_kelas_ids = [
    id_ for id_, _, attr, _, _ in rules.ATURAN
    if attr == "kelas"
]

cf_hilang = [
    id_ for id_ in aturan_kelas_ids
    if id_ not in sumber["cf"]
]

if cf_hilang:
    st.error(
        "File cf_terkalibrasi.json belum lengkap. "
        f"Aturan yang belum memiliki nilai CF: {', '.join(cf_hilang)}. "
        "Jalankan ulang kalibrasi CF di notebook."
    )
    st.stop()


# ---------------------------------------------------------------- sidebar: ubah CF
with st.sidebar:
    st.header("Ubah nilai CF aturan")

    st.caption(
        "Slider mengatur kekuatan dukungan setiap aturan. "
        "Nilai 0 berarti aturan tidak memberikan dukungan terhadap kelas. "
        "Nilai awal berasal dari cf_terkalibrasi.json."
    )

    cf_aturan = dict(sumber["cf"])

    for id_, syarat, attr, nilai, cf_awal in rules.ATURAN:
        if attr != "kelas":
            continue

        nilai_default = float(
            sumber["cf"].get(id_, cf_awal)
        )

        cf_aturan[id_] = st.slider(
            rules.teks_aturan(id_),
            min_value=0.0,
            max_value=1.0,
            value=nilai_default,
            step=0.01,
            key="cf_" + id_,
        )

    st.caption(
        "Untuk memuat file CF baru setelah mengganti JSON, "
        "restart aplikasi atau bersihkan cache Streamlit."
    )


# ---------------------------------------------------------------- judul
st.title("🏠 Kewajaran Harga Kos Mahasiswa Kendari")

st.caption(
    "Klasifikasi Murah / Wajar / Mahal dengan Decision Tree dan KNN, "
    "dipadukan dengan Forward Chaining dan Certainty Factor. "
    "Proyek Final Kecerdasan Buatan."
)


# ---------------------------------------------------------------- form input
with st.form("form_kos"):
    st.subheader("Data kos")

    k1, k2 = st.columns(2)

    with k1:
        harga = st.number_input(
            "Biaya sewa per bulan (Rp)",
            min_value=100000,
            max_value=5000000,
            value=600000,
            step=25000,
        )

        jarak = st.selectbox(
            "Jarak ke tempat beraktivitas utama",
            list(kamus["peta_jarak"].keys()),
            index=1,
        )

        ukuran = st.selectbox(
            "Perkiraan ukuran kamar",
            list(kamus["peta_ukuran"].keys()),
            index=1,
        )

    with k2:
        kondisi = st.selectbox(
            "Kondisi bangunan dan kamar",
            list(kamus["peta_kondisi"].keys()),
            index=1,
        )

        tipe = st.selectbox(
            "Tipe penghuni kos",
            ["Putra", "Putri", "Campur"],
        )

        fasilitas = st.multiselect(
            "Fasilitas yang sudah termasuk dalam harga sewa",
            kamus["daftar_fasilitas"],
            default=["Air", "Kamar mandi dalam", "Parkir motor"],
        )

    dikirim = st.form_submit_button("Analisis")

if dikirim:
    st.session_state["masukan"] = {
        "harga": int(harga),
        "jarak": jarak,
        "ukuran": ukuran,
        "kondisi": kondisi,
        "tipe": tipe,
        "fasilitas": list(fasilitas),
    }


# ---------------------------------------------------------------- hasil
if "masukan" not in st.session_state:
    st.info("Isi data kos di atas, lalu klik **Analisis**.")

else:
    masukan = st.session_state["masukan"]
    hasil = analisis(masukan, sumber, cf_aturan)
    kp = hasil["keputusan"]

    if not (
        HARGA_MIN_DATA <= masukan["harga"] <= HARGA_MAKS_DATA
    ):
        st.warning(
            "Harga ini berada di luar rentang data latih "
            f"(Rp{HARGA_MIN_DATA:,} sampai Rp{HARGA_MAKS_DATA:,}), "
            "sehingga hasilnya kurang andal."
        )

    st.subheader("Keputusan sistem")

    if kp["status"] == "Sepakat":
        st.success(
            f"**{kp['kelas']}**. Model dan aturan sepakat. "
            f"Tingkat dukungan sistem: {kp['keyakinan']:.2f}"
        )

    elif kp["status"] == "Perlu ditinjau":
        st.warning(
            f"**Perlu ditinjau.** Model menilai **{kp['model']}**, "
            f"sedangkan aturan menilai **{kp['aturan']}**. "
            "Dua pendekatan memberi hasil berbeda, "
            "jadi sistem tidak memaksakan satu kesimpulan."
        )

    else:
        st.info(
            f"**Hanya model.** {hasil['alasan_aturan']}. "
            f"Hasil Machine Learning: **{kp['kelas']}** "
            f"(skor probabilitas model {kp['keyakinan']:.2f})."
        )

    st.caption(
        "Skor dukungan sistem bukan probabilitas statistik "
        "bahwa hasil prediksi benar."
    )

    kolom_model, kolom_aturan = st.columns(2)

    with kolom_model:
        st.subheader("Machine learning")

        st.write(f"Decision Tree: **{hasil['pred_dt']}**")
        st.write(f"KNN: **{hasil['pred_knn']}**")

        st.write(
            f"Rata-rata keduanya: **{hasil['kelas_model']}** "
            f"(probabilitas {hasil['prob_model']:.2f})"
        )

        grafik = pd.DataFrame(
            {"Probabilitas": hasil["p_gab"]},
            index=hasil["kelas"],
        ).loc[URUTAN_KELAS]

        st.bar_chart(grafik)

    with kolom_aturan:
        st.subheader("Forward chaining dan CF")

        st.write(
            f"Isi kos (fasilitas, kondisi, ukuran): "
            f"**{hasil['isi']}**"
        )

        if hasil["kelas_aturan"] is not None:
            st.write(
                f"Kesimpulan aturan: **{hasil['kelas_aturan']}** "
                f"(CF {hasil['cf']:.2f})"
            )
        else:
            st.warning(hasil["alasan_aturan"])

        if hasil["cf_kelas"]:
            st.write("CF gabungan tiap kelas:")

            tabel_cf = pd.DataFrame({
                "CF": {
                    k: round(v, 3)
                    for k, v in hasil["cf_kelas"].items()
                }
            }).reindex([
                k for k in URUTAN_KELAS
                if k in hasil["cf_kelas"]
            ])

            st.dataframe(tabel_cf)

        else:
            st.caption(
                "Belum ada kelas yang memperoleh dukungan CF positif."
            )

        with st.expander("Aturan yang menyala"):
            if hasil["menyala"]:
                for id_ in hasil["menyala"]:
                    nilai_cf = float(cf_aturan.get(id_, 1.0))

                    if id_ in aturan_kelas_ids:
                        status_cf = (
                            "memberikan dukungan"
                            if nilai_cf > 0
                            else "tidak memberikan dukungan karena CF = 0"
                        )

                        st.write(
                            f"- {rules.teks_aturan(id_)} "
                            f"(CF {nilai_cf:.2f}; {status_cf})"
                        )
                    else:
                        st.write(f"- {rules.teks_aturan(id_)}")
            else:
                st.write("Tidak ada aturan yang aktif.")

        with st.expander("Fakta yang diturunkan dari input"):
            st.write(hasil["fakta"])


# ---------------------------------------------------------------- catatan
with st.expander("Tentang sistem dan batasannya"):
    st.markdown(
        "- Data berasal dari **126 responden** survei mahasiswa di Kendari "
        "(anonim, tanpa identitas responden maupun pemilik kos) dan hanya "
        "dipakai untuk keperluan akademik.\n"
        "- Label Murah, Wajar, dan Mahal adalah **persepsi responden**, "
        "bukan standar harga resmi.\n"
        "- Sampel tidak acak dan relatif kecil, sehingga hasil tidak "
        "mewakili seluruh mahasiswa Kendari.\n"
        "- Bobot fasilitas dan CF awal merupakan heuristik perancang; "
        "CF akhir dikalibrasi menggunakan data latih.\n"
        "- Apabila hasil aturan tidak konklusif, sistem menampilkan "
        "hasil Machine Learning tanpa memaksakan kesimpulan aturan.\n"
        "- Hasil ini hanya alat bantu pertimbangan, **bukan keputusan**. "
        "Bandingkan juga dengan kondisi nyata dan penawaran kos lain."
    )
