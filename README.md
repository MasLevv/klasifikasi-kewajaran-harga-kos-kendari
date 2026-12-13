# 🏠 Sistem Klasifikasi Kewajaran Harga Kos Mahasiswa Kendari

**Kota Kendari, Sulawesi Tenggara**

## Deskripsi Proyek

Proyek ini merupakan prototipe sistem klasifikasi yang dikembangkan untuk membantu memberikan gambaran awal mengenai kewajaran harga kos mahasiswa berdasarkan biaya sewa, fasilitas, ukuran kamar, kondisi bangunan, dan jarak ke tempat beraktivitas utama.

Sistem menggunakan dua algoritma Machine Learning, yaitu **Decision Tree** dan **K-Nearest Neighbors (KNN)**. Proyek ini juga dilengkapi komponen AI klasik menggunakan metode **Forward Chaining** dan **Certainty Factor**.

## Demo Aplikasi

Aplikasi dapat diakses melalui Streamlit Community Cloud:

**[Buka Aplikasi Klasifikasi Kewajaran Harga Kos](https://klasifikasi-kewajaran-harga-kos-kendari-9pjsefvk6nnhapp6bwrylk.streamlit.app/)**

## Kategori Klasifikasi

Sistem mengklasifikasikan kewajaran harga kos ke dalam tiga kategori:

- Murah
- Wajar
- Mahal

## Metode yang Digunakan

- **Decision Tree:** Algoritma klasifikasi berdasarkan pembentukan pohon keputusan.
- **K-Nearest Neighbors (KNN):** Algoritma klasifikasi berdasarkan kedekatan data dengan sejumlah tetangga terdekat.
- **GridSearchCV:** Digunakan untuk mencari kombinasi parameter model terbaik.
- **Stratified 5-Fold Cross-Validation:** Digunakan untuk mengevaluasi model pada beberapa pembagian data latih.
- **Forward Chaining:** Penarikan kesimpulan berdasarkan fakta dan aturan IF–THEN.
- **Certainty Factor:** Perhitungan tingkat dukungan terhadap kesimpulan berdasarkan nilai CF aturan.

Komponen AI klasik terdiri dari 13 aturan klasifikasi (R1–R13) dan tiga aturan antara (I1–I3). Hasil penalaran aturan dibandingkan dengan hasil Machine Learning untuk menghasilkan status **Sepakat**, **Perlu ditinjau**, atau **Hanya model**.

## Dataset

Dataset dikumpulkan secara mandiri melalui survei Google Form kepada mahasiswa di Kota Kendari.

Dataset akhir terdiri dari **126 responden** dengan tujuh atribut utama:

- Jarak kos ke tempat beraktivitas utama.
- Biaya sewa per bulan.
- Tipe penghuni kos.
- Ukuran kamar.
- Fasilitas yang termasuk dalam harga sewa.
- Kondisi bangunan dan kamar.
- Label kewajaran harga (Murah, Wajar, atau Mahal).

Distribusi label pada dataset:

- Wajar: 61 responden.
- Murah: 38 responden.
- Mahal: 27 responden.

Data dibagi menjadi data latih dan data uji dengan rasio 80:20 menggunakan stratified split. Evaluasi model mencakup confusion matrix, accuracy, precision, recall, dan F1-score.

**Sumber data:** survei mandiri melalui Google Form. Dataset bukan berasal dari dataset publik pihak ketiga.

## Teknologi

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Struktur Proyek

```text
klasifikasi-kewajaran-harga-kos-kendari/
├── data/
│   ├── data_latih.csv
│   └── data_uji.csv
├── hasil/
│   ├── confusion_matrix_dt.png
│   ├── confusion_matrix_knn.png
│   ├── hasil_evaluasi_model.csv
│   └── pohon_keputusan.png
├── notebooks/
│   └── Klasifikasi_Kost_Final.ipynb
├── app.py
├── rules.py
├── cf_terkalibrasi.json
├── model_dt.joblib
├── model_knn.joblib
├── daftar_fitur.joblib
├── kamus_encoding.joblib
├── requirements.txt
└── README.md
```

## Model Machine Learning

Model Decision Tree dan KNN, daftar fitur, serta kamus encoding disimpan dalam repository dalam format Joblib. Aplikasi memuat berkas tersebut saat dijalankan.

Hasil evaluasi dan visualisasi model disimpan di folder `hasil/`.

## Menjalankan Aplikasi

Instal library yang diperlukan:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

Aplikasi akan terbuka melalui alamat lokal yang ditampilkan oleh Streamlit.

## Tujuan

Mengembangkan prototipe sistem kecerdasan buatan yang menggabungkan Machine Learning dan penalaran berbasis aturan untuk memberikan referensi awal mengenai kewajaran harga kos mahasiswa di Kota Kendari.

## Kontribusi terhadap Sustainable Development Goals (SDGs)

Proyek ini memiliki keterkaitan dengan **SDG 11: Kota dan Permukiman yang Berkelanjutan (Sustainable Cities and Communities)**, terutama dalam konteks keterjangkauan hunian dan kualitas lingkungan tempat tinggal.

Sistem diharapkan dapat memberikan informasi awal untuk membantu pengguna mempertimbangkan harga kos berdasarkan fasilitas dan kondisi yang tersedia. Kontribusi ini masih berada pada tahap prototipe akademik dan belum menunjukkan dampak langsung terhadap keterjangkauan hunian di Kota Kendari.

## Etika dan Batasan

- Label Murah, Wajar, dan Mahal merupakan persepsi responden, bukan standar harga resmi.
- Jumlah responden dan metode pengambilan sampel membatasi generalisasi hasil ke seluruh mahasiswa di Kendari.
- Data responden perlu dijaga kerahasiaannya dan tidak digunakan untuk mengidentifikasi individu.
- Hasil klasifikasi dapat keliru sehingga hanya digunakan sebagai alat bantu pertimbangan, bukan keputusan final.

## Pernyataan Penggunaan AI

AI generatif digunakan sebagai alat bantu dalam proses pembelajaran, penyusunan kode, penjelasan algoritma, dokumentasi, dan perbaikan kesalahan program. Pengembangan, pengujian, serta pemahaman sistem dilakukan oleh penulis.

---

**Proyek Final Kecerdasan Buatan**  
**Klasifikasi Kewajaran Harga Kos Mahasiswa Kendari**
