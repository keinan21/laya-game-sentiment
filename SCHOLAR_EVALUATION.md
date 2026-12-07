# ScholarEval: Evaluasi Naskah

**Naskah:** `draf_makalah_v2.md` (versi 2.1)
**Jenis:** artikel jurnal empiris
**Target:** SINTA 2 / Q4 Scopus, Ilmu Komputer dan NLP
**Tanggal evaluasi:** 7 Desember 2026

## Skor per Dimensi

| Dimensi | Bobot | Skor | Dasar penilaian |
|---|---:|---:|---|
| Problem Formulation & Research Questions | 15% | 4 | Tiga rumusan masalah eksplisit; celah literatur dijelaskan; kontribusi terbedakan. Ruang lingkup dibatasi 13 gim dan teks berbahasa Inggris. |
| Literature Review | 15% | 4 | 22 sumber terverifikasi, mutakhir (2024 sampai 2026) ditambah karya dasar. Ada sintesis tematik, bukan sekadar daftar. Beberapa subbagian masih deskriptif. |
| Methodology & Research Design | 20% | 4 | Protokol latih dan uji rinci, hiperparameter kunci disebut, seed dan artefak tersedia. Belum ada pengulangan seed dan analisis daya. |
| Data Collection & Sources | 10% | 4 | Steam Web API resmi, 7.079 baris dari 13 judul, komposisi kelas dilaporkan. Ukuran per gim tidak seragam dan label berasal dari rekomendasi pengguna. |
| Analysis & Interpretation | 15% | 5 | Friedman, permutasi dengan koreksi Holm, bootstrap 10.000 resampel, Kendall's W, interval pasangan, dan penjelasan alternatif. Klaim sejalan dengan bukti. |
| Results & Findings | 10% | 4 | Tabel utama, tabel komposisi, tiga gambar, hasil nol dan negatif dilaporkan. Tabel pivot per gim masih padat. |
| Scholarly Writing & Presentation | 10% | 4 | Abstrak 223 kata memuat angka, struktur IMRaD, bahasa Indonesia resmi. Beberapa paragraf panjang dan ada pengulangan kecil. |
| Citations & References | 5% | 4 | Semua sumber nyata dan terverifikasi; konsistensi format baik. Tiga entri belum memuat volume atau halaman. |

**Skor terbobot:** 4,15
**Kategori:** Strong (4,0 sampai 4,4), layak publikasi dengan revisi minor.

## Kekuatan Utama

1. Uji eksternal lintas 13 judul dengan protokol identik untuk tujuh model dari 66 juta sampai 421 juta parameter.
2. Pelaporan ketidakpastian yang jujur: uji Friedman (χ² = 58,07; p < 0,001), Kendall's W = 0,744, koreksi Holm, dan bootstrap pasangan.
3. Klaim imbal hasil menurun dibatasi dengan hati-hati sebagai temuan kondisi tugas, bukan pembantahan hukum skala.
4. Keterbatasan dinyatakan eksplisit, termasuk ukuran sampel kecil, label rekomendasi pengguna, dan presisi pelatihan yang tidak seragam.
5. Seluruh sitasi berasal dari sumber nyata yang dibuka atau diverifikasi pada sesi kerja.

## Kelemahan Kritis

1. Setiap model dilatih dan diuji satu kali (seed tunggal); variasi pelatihan tidak diukur.
2. Ukuran data uji per gim berkisar 126 sampai 1.000 baris, sehingga interval per gim lebar.
3. Label uji berasal dari rekomendasi Steam dan skor PlayStation Store, bukan anotasi ahli.
4. 13 gim tidak independen; genre dan popularitas saling tumpang tindih tanpa stratifikasi.
5. Tiga entri pustaka belum lengkap (volume atau halaman).

## Rekomendasi Berprioritas

1. Ulangi pelatihan dengan minimal tiga seed untuk model utama dan laporkan simpangan baku.
2. Anotasi manusia pada subset 200 sampai 300 ulasan uji untuk mengukur derau label.
3. Tambahkan stratifikasi genre atau model efek campuran dengan judul sebagai efek acak.
4. Lengkapi metadata pustaka yang kurang dan samakan gaya sitasi.
5. Kalibrasi LaYA pada domain ulasan gim sebelum menyimpulkan keunggulan strukturnya.

## Kesiapan Publikasi

Naskah memenuhi ambang Strong (4,15) untuk target SINTA 2 / Q4 Scopus. Revisi minor yang disarankan tidak mengubah temuan utama. Kekurangan pada pengulangan seed dan anotasi manusia sebaiknya dinyatakan sebagai agenda penelitian lanjutan bila tidak dapat dikerjakan sebelum submisi.

## Revisi v3: LaYA sebagai subjek utama

Setelah masukan penulis, naskah difokuskan pada LaYA dan hipotesis kategori System One, dengan tambahan tinjauan Nazir (2026) dan catatan pengembang Nandakishor (2026). Skor yang berubah:

| Dimensi | v2.1 | v3 | Alasan |
|---|---:|---:|---|
| Problem Formulation | 4 | 5 | Hipotesis dan empat rumusan masalah eksplisit, dipisahkan dari klaim efisiensi |
| Literature Review | 4 | 4 | Tambahan kerangka System One; sintesis genre masih terbatas |
| Methodology | 4 | 4 | Tidak berubah; seed tunggal tetap |
| Data Collection | 4 | 4 | Tidak berubah |
| Analysis | 5 | 5 | Tidak berubah |
| Results | 4 | 4 | Tidak berubah |
| Writing | 4 | 4 | Alur lebih fokus, beberapa paragraf masih panjang |
| Citations | 4 | 4 | 25 entri, tiga entri masih tanpa volume/halaman |

**Skor terbobot v3: 4,30 (Strong).** Dua temuan mayor yang tersisa adalah pengulangan seed dan anotasi manusia.
