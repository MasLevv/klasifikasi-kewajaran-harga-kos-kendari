"""Forward chaining dan Certainty Factor untuk kewajaran harga kos mahasiswa Kendari."""

# Bobot fasilitas berdasarkan penilaian pakar (nilai guna bagi penghuni)
BOBOT_FASILITAS = {
    "AC": 3, "Kamar mandi dalam": 2, "Perabot (kasur/lemari)": 2,
    "Wifi": 1, "Listrik": 1, "Air": 1, "Dapur bersama": 1,
    "Tempat jemur pakaian": 1, "Parkir motor": 1,
}

# Batas kategori, dihitung dari data latih (kuantil 33% dan 67%)
BATAS_HARGA_RENDAH = 541750
BATAS_HARGA_TINGGI = 600000
BATAS_SKOR_SEDIKIT = 5
BATAS_SKOR_LENGKAP = 7


def turunkan_fakta(harga, fasilitas, ukuran, kondisi, jarak):
    """Mengubah input menjadi fakta kategorikal.
    ukuran (0-3), kondisi (0-2), dan jarak (0-3) berupa kode ordinal."""
    skor = sum(BOBOT_FASILITAS.get(f, 0) for f in fasilitas)
    fakta = {}
    fakta["harga"] = ("rendah" if harga <= BATAS_HARGA_RENDAH
                      else "tinggi" if harga > BATAS_HARGA_TINGGI else "sedang")
    fakta["fasilitas"] = ("sedikit" if skor <= BATAS_SKOR_SEDIKIT
                          else "lengkap" if skor > BATAS_SKOR_LENGKAP else "sedang")
    fakta["ukuran"] = "kecil" if ukuran <= 1 else "sedang" if ukuran == 2 else "besar"
    fakta["kondisi"] = ["kurang", "cukup", "terawat"][kondisi]
    fakta["jarak"] = "dekat" if jarak <= 1 else "sedang" if jarak == 2 else "jauh"
    fakta["_poin_isi"] = (
        {"sedikit": 0, "sedang": 1, "lengkap": 2}[fakta["fasilitas"]]
        + kondisi
        + {"kecil": 0, "sedang": 1, "besar": 2}[fakta["ukuran"]]
    )
    return fakta


# (id, syarat, atribut kesimpulan, nilai kesimpulan, CF pakar)
ATURAN = [
    # Tahap 1: menyimpulkan "isi" kos dari fasilitas, kondisi, dan ukuran (pasti, CF 1.0)
    ("I1", {"_isi_buruk": True}, "isi", "buruk", 1.0),
    ("I2", {"_isi_sedang": True}, "isi", "sedang", 1.0),
    ("I3", {"_isi_baik": True}, "isi", "baik", 1.0),
    # Tahap 2: membandingkan harga dengan isi
    ("R1", {"harga": "tinggi", "isi": "buruk"}, "kelas", "Mahal", 0.85),
    ("R2", {"harga": "tinggi", "isi": "sedang"}, "kelas", "Mahal", 0.75),
    ("R3", {"harga": "tinggi", "isi": "baik"}, "kelas", "Wajar", 0.55),
    ("R4", {"harga": "sedang", "isi": "buruk"}, "kelas", "Wajar", 0.50),
    ("R5", {"harga": "sedang", "isi": "sedang"}, "kelas", "Wajar", 0.70),
    ("R6", {"harga": "sedang", "isi": "baik"}, "kelas", "Murah", 0.65),
    ("R7", {"harga": "rendah", "isi": "buruk"}, "kelas", "Wajar", 0.50),
    ("R8", {"harga": "rendah", "isi": "sedang"}, "kelas", "Murah", 0.50),
    ("R9", {"harga": "rendah", "isi": "baik"}, "kelas", "Murah", 0.80),
    # Tahap 2: penguat dari satu faktor
    ("R10", {"harga": "tinggi", "ukuran": "kecil"}, "kelas", "Mahal", 0.70),
    ("R11", {"harga": "rendah", "kondisi": "terawat"}, "kelas", "Murah", 0.70),
    ("R12", {"harga": "rendah", "jarak": "dekat"}, "kelas", "Murah", 0.50),
    ("R13", {"harga": "sedang", "jarak": "dekat"}, "kelas", "Wajar", 0.60),
]


def teks_aturan(id_aturan):
    """Menuliskan aturan dalam bentuk kalimat JIKA-MAKA."""
    for id_, syarat, attr, nilai, _ in ATURAN:
        if id_ == id_aturan:
            kondisi = " DAN ".join(
                (k.strip("_").replace("_", " ") + " = " + str(v)) for k, v in syarat.items()
            )
            return f"{id_}: JIKA {kondisi} MAKA {attr} = {nilai}"
    return id_aturan


def gabung_cf(cf1, cf2):
    """Menggabungkan dua CF untuk kesimpulan yang sama."""
    return cf1 + cf2 * (1 - cf1)


def forward_chaining(fakta, cf_aturan=None):
    """Menjalankan forward chaining.
    Mengembalikan (kelas, cf kelas, cf semua kelas, aturan yang menyala, memori kerja)."""
    cf_aturan = cf_aturan or {r[0]: r[4] for r in ATURAN}
    memori = dict(fakta)
    poin = memori["_poin_isi"]
    memori["_isi_buruk"] = poin <= 2
    memori["_isi_sedang"] = poin == 3
    memori["_isi_baik"] = poin >= 4

    menyala = []
    ada_baru = True
    while ada_baru:                      # ulangi sampai tidak ada aturan baru yang menyala
        ada_baru = False
        for id_, syarat, attr, nilai, _ in ATURAN:
            if id_ in menyala:
                continue
            if all(memori.get(k) == v for k, v in syarat.items()):
                menyala.append(id_)
                ada_baru = True
                if attr == "isi":        # fakta baru yang dipakai aturan tahap 2
                    memori["isi"] = nilai

    cf_kelas = {}
    for id_, syarat, attr, nilai, _ in ATURAN:
        if id_ in menyala and attr == "kelas":
            cf = cf_aturan[id_]
            cf_kelas[nilai] = gabung_cf(cf_kelas[nilai], cf) if nilai in cf_kelas else cf

    if not cf_kelas:
        return None, 0.0, cf_kelas, menyala, memori
    kelas = max(cf_kelas, key=cf_kelas.get)
    return kelas, cf_kelas[kelas], cf_kelas, menyala, memori


def gabungkan(kelas_model, prob_model, kelas_aturan, cf_aturan):
    """Menggabungkan hasil model dan aturan menjadi satu keputusan."""
    if kelas_aturan is None:
        return {"status": "Hanya model", "kelas": kelas_model,
                "keyakinan": round(float(prob_model), 3)}
    if kelas_model == kelas_aturan:
        # rata-rata, karena model dan aturan memakai fitur yang sama (bukan bukti independen)
        return {"status": "Sepakat", "kelas": kelas_model,
                "keyakinan": round(float((prob_model + cf_aturan) / 2), 3)}
    return {"status": "Perlu ditinjau", "kelas": None, "keyakinan": None,
            "model": kelas_model, "aturan": kelas_aturan}
