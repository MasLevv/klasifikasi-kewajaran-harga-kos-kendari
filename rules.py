"""Forward chaining dan Certainty Factor untuk kewajaran harga kos mahasiswa Kendari."""

# Bobot fasilitas berdasarkan heuristik perancang dan kegunaan bagi penghuni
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


# (id, syarat, atribut kesimpulan, nilai kesimpulan, CF awal heuristik)
ATURAN = [
    # Tahap 1: menyimpulkan "isi" kos dari fasilitas, kondisi, dan ukuran (pasti, CF 1.0)
    ("I1", {"_isi_buruk": True}, "isi", "buruk", 1.0),
    ("I2", {"_isi_sedang": True}, "isi", "sedang", 1.0),
    ("I3", {"_isi_baik": True}, "isi", "baik", 1.0),

    # Tahap 2: membandingkan harga dengan isi
    ("R1", {"harga": "tinggi", "isi": "buruk"}, "kelas", "Mahal", 0.85),
    ("R2", {"harga": "tinggi", "isi": "sedang"}, "kelas", "Mahal", 0.75),
    ("R3", {"harga": "tinggi", "isi": "baik"}, "kelas", "Wajar", 0.55),
    ("R4", {"harga": "sedang", "isi": "buruk"}, "kelas", "Mahal", 0.50),
    ("R5", {"harga": "sedang", "isi": "sedang"}, "kelas", "Wajar", 0.70),
    ("R6", {"harga": "sedang", "isi": "baik"}, "kelas", "Murah", 0.65),
    ("R7", {"harga": "rendah", "isi": "buruk"}, "kelas", "Wajar", 0.50),
    ("R8", {"harga": "rendah", "isi": "sedang"}, "kelas", "Murah", 0.50),
    ("R9", {"harga": "rendah", "isi": "baik"}, "kelas", "Murah", 0.80),

    # Tahap 2: aturan pendukung dengan premis lebih terbatas; CF awal lebih rendah
    ("R10", {"harga": "tinggi", "ukuran": "kecil"}, "kelas", "Mahal", 0.30),
    ("R11", {"harga": "rendah", "kondisi": "terawat"}, "kelas", "Murah", 0.30),
    ("R12", {"harga": "rendah", "jarak": "dekat"}, "kelas", "Murah", 0.30),
    ("R13", {"harga": "sedang", "jarak": "dekat"}, "kelas", "Wajar", 0.30),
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
    """Menjalankan forward chaining dan Certainty Factor.
    Mengembalikan (kelas, cf kelas, cf semua kelas, aturan yang menyala, memori kerja).
    """
    # Gunakan CF awal aturan sebagai default.
    cf_default = {r[0]: float(r[4]) for r in ATURAN}

    # Nilai slider/override menggantikan default untuk aturan terkait.
    # Nilai 0 dipertahankan sebagai override yang valid.
    if cf_aturan is None:
        cf_aturan = cf_default
    else:
        cf_lengkap = cf_default.copy()
        cf_lengkap.update({k: float(v) for k, v in cf_aturan.items()})
        cf_aturan = cf_lengkap

    # Validasi rentang CF.
    for id_, nilai_cf in cf_aturan.items():
        if not 0.0 <= nilai_cf <= 1.0:
            raise ValueError(f"CF untuk {id_} harus berada pada rentang 0 sampai 1.")

    memori = dict(fakta)
    poin = memori["_poin_isi"]
    memori["_isi_buruk"] = poin <= 2
    memori["_isi_sedang"] = poin == 3
    memori["_isi_baik"] = poin >= 4

    menyala = []
    ada_baru = True
    while ada_baru:
        ada_baru = False
        for id_, syarat, attr, nilai, _ in ATURAN:
            if id_ in menyala:
                continue
            if all(memori.get(k) == v for k, v in syarat.items()):
                menyala.append(id_)
                ada_baru = True
                if attr == "isi":
                    memori["isi"] = nilai

    # Agregasikan CF positif per kelas. CF = 0 berarti tidak memberi dukungan.
    cf_kelas = {}
    for id_, syarat, attr, nilai, _ in ATURAN:
        if id_ in menyala and attr == "kelas":
            cf = float(cf_aturan.get(id_, 0.0))
            if cf <= 0.0:
                continue
            if nilai in cf_kelas:
                cf_kelas[nilai] = gabung_cf(cf_kelas[nilai], cf)
            else:
                cf_kelas[nilai] = cf

    # Tidak ada aturan kelas yang memberi dukungan positif.
    if not cf_kelas:
        return None, 0.0, cf_kelas, menyala, memori

    cf_tertinggi = max(cf_kelas.values())
    kandidat = [
        kelas for kelas, nilai_cf in cf_kelas.items()
        if abs(nilai_cf - cf_tertinggi) < 1e-9
    ]

    # Jangan memilih kelas berdasarkan urutan dictionary jika nilai tertinggi seri.
    if len(kandidat) != 1:
        return None, cf_tertinggi, cf_kelas, menyala, memori

    kelas = kandidat[0]
    return kelas, cf_tertinggi, cf_kelas, menyala, memori


def gabungkan(kelas_model, prob_model, kelas_aturan, cf_aturan):
    """Menggabungkan hasil model dan aturan menjadi satu keputusan."""
    if kelas_aturan is None:
        return {
            "status": "Hanya model",
            "kelas": kelas_model,
            "keyakinan": round(float(prob_model), 3)
        }

    if kelas_model == kelas_aturan:
        # Rata-rata, karena model dan aturan memakai fitur yang sama
        # (bukan bukti independen).
        return {
            "status": "Sepakat",
            "kelas": kelas_model,
            "keyakinan": round(float((prob_model + cf_aturan) / 2), 3)
        }

    return {
        "status": "Perlu ditinjau",
        "kelas": None,
        "keyakinan": None,
        "model": kelas_model,
        "aturan": kelas_aturan
    }

