# Rigor Review: ARA Seal Level 2 (Semantic Epistemic Review)

**Naskah:** `draf_makalah_v2.md`
**Kerangka:** `orchestra-research/AI-research-SKILLs` → `22-agent-native-research-artifact/rigor-reviewer`
**Tanggal:** 7 Desember 2026

## Skor Enam Dimensi

| Dimensi | Skor | Ringkas |
|---|---:|---|
| D1. Evidence Relevance | 4 | Setiap klaim utama tertaut ke tabel atau uji yang substantif; klaim tentang genre belum punya bukti genre. |
| D2. Falsifiability Quality | 5 | Kriteria klaim kini eksplisit: uji Holm bertanda sama dan interval bootstrap tidak memuat nol. |
| D3. Scope Calibration | 4 | Hedging konsisten dan batas generalisasi dinyatakan; istilah "genre" masih longgar. |
| D4. Argument Coherence | 4 | Alur masalah, celah, kontribusi, metode, hasil, dan pembahasan konsisten; satu tautan genre lemah. |
| D5. Exploration Integrity | 4 | Keputusan data terdokumentasi (jendela API, filter, melewati gim kecil), tetapi tidak ada catatan kegagalan pemodelan. |
| D6. Methodological Rigor | 4 | Baseline luas, uji statistik, CI, dan bootstrap; seed tunggal dan label tanpa anotasi manusia masih kurang. |

**Rata-rata:** 4,17
**Grade:** Accept (ambang ≥ 3,8 dan tidak ada dimensi di bawah 2; Strong Accept membutuhkan ≥ 4,5).

## Temuan Berperingkat

| ID | Dimensi | Keparahan | Temuan | Saran |
|---|---|---|---|---|
| F01 | D6 | Mayor | Setiap model dilatih dan diuji satu kali (seed tunggal), sehingga variasi inisialisasi tidak terukur. | Ulangi minimal tiga seed untuk model utama dan laporkan simpangan baku. |
| F02 | D1, D6 | Mayor | Label uji berasal dari rekomendasi Steam dan skor PlayStation Store, bukan anotasi ahli; tidak ada uji kesepakatan antar-anotator. | Anotasi manusia pada subset 200 sampai 300 ulasan dan laporkan Cohen's kappa. |
| F03 | D3 | Mayor | Klaim bahwa perbedaan genre lebih menentukan daripada platform belum ditopang pengodean genre. | Tambahkan genre per gim atau hapus klaim kausalitasnya, cukup laporkan variasi antarjudul. |
| F04 | D5 | Minor | Proses eksplorasi yang gagal tidak terdokumentasi, termasuk upaya memuat checkpoint LaYA sebagai model HF standar yang gagal. | Tambahkan satu paragraf catatan implementasi yang menyebut kegagalan dan solusinya. |
| F05 | D6 | Minor | Tidak ada ablasi panjang maksimum, kalibrasi LaYA, atau skema pembatasan kelas; tidak ada analisis daya. | Jalankan ablasi kecil atau nyatakan sebagai agenda lanjutan. |
| F06 | D1 | Minor | Keunggulan struktural decision head LaYA dinyatakan, tetapi tidak diuji dengan ablasi head. | Hindari klaim tentang mekanisme; cukup laporkan performa empirisnya. |

## Pertanyaan untuk Penulis

1. Berapa kesepakatan antar-anotator pada subset berlabel manusia, dan bagaimana label yang tidak sepakat diselesaikan?
2. Apakah variasi seed mengubah urutan tiga model teratas, mengingat interval bootstrap mereka tumpang tindih?
3. Apakah checkpoint LaYA yang dievaluasi dapat direproduksi publik, atau hanya tersedia sebagai artefak internal?
4. Bagaimana gim dikelompokkan per genre, dan apakah peringkat model berubah di dalam kelompok genre?

## Kekuatan

1. Uji eksternal 13 judul dengan protokol identik untuk tujuh model dalam rentang ukuran lebar.
2. Pelaporan hasil nol dan negatif, bukan hanya pemenang.
3. Kriteria klaim, koreksi uji berganda, effect size, dan bootstrap dilaporkan bersama.
4. Batas generalisasi dan perancu presisi diakui eksplisit.

## Kesiapan

Naskah layak diterima untuk target SINTA 2 / Q4 Scopus dengan revisi. Temuan F01 sampai F03 sebaiknya diselesaikan atau dinyatakan tegas sebagai agenda lanjutan sebelum submisi.
