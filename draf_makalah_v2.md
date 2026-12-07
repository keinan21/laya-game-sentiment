# Evaluasi LaYA sebagai Model Keputusan System One untuk Analisis Sentimen Ulasan Gim Lintas Platform

## Abstrak

Model keputusan System One seperti LaYA dan Jev diklaim memberi keputusan bertipe dalam satu lintasan maju yang lebih murah daripada model generatif. Apakah efisiensi itu berarti akurasi lebih tinggi masih dipertanyakan. Penelitian ini menguji hipotesis bahwa LaYA (421 juta parameter, ModernBERT-large dengan decision head) unggul atas transformer encoder lama dan efisien pada klasifikasi sentimen ulasan gim. Data latih gabungan berupa ulasan Grand Theft Auto V dari Steam dan ulasan Steam 2025 berbahasa Inggris yang difilter dan diseimbangkan, sebanyak 68.314 baris (61.482 latih, 6.832 validasi). Data uji eksternal terdiri atas 265 ulasan Grand Theft Auto VI dari PlayStation Store dan 6.814 ulasan dari 12 gim Steam yang dirilis 2026, seluruhnya tidak dipakai saat pelatihan. Tujuh model dibandingkan, yaitu LaYA, DeBERTa-v3-base, RoBERTa-large, RoBERTa-base, DistilRoBERTa, DistilBERT, dan TF-IDF dengan regresi logistik, dengan Macro-F1 sebagai metrik utama. Rata-rata Macro-F1 tertinggi dicapai RoBERTa-large (0,938) dan DeBERTa-v3 (0,937), dengan selisih 0,001 yang tidak signifikan (p = 0,774). LaYA berada di peringkat ketiga (0,928), menang pada 2 dari 13 gim, dengan rasio efisiensi per parameter terendah di antara transformer. DistilRoBERTa (82 juta parameter) mencapai 0,913, sedangkan TF-IDF mencapai 0,862. Tidak ditemukan penurunan sistematis dari Steam ke PlayStation Store (0,914 berbanding 0,919). Hipotesis keunggulan akurasi System One tidak didukung; imbal hasil menurun di atas sekitar 180 juta parameter, dan DeBERTa-v3 serta DistilRoBERTa menjadi titik optimal efisiensi.

**Kata kunci:** analisis sentimen; generalisasi lintas gim; model keputusan; transformer efisien; Macro-F1

## 1. Pendahuluan

Ulasan gim adalah salah satu bentuk teks pengguna yang paling padat informasi sekaligus paling sulit diproses. Panjangnya pendek, kosakatanya bercampur antara bahasa resmi, slang, meme, dan istilah teknis, dan maknanya sering bergantung pada konteks budaya komunitas tertentu. Steam mewajibkan pengguna memilih rekomendasi atau tidak merekomendasikan sebuah produk, sedangkan PlayStation Store memakai skor bintang satu sampai lima. Perbedaan mekanisme ini menghasilkan distribusi label dan gaya penulisan yang berbeda antarplatform, sehingga model yang dilatih pada satu platform belum tentu bekerja pada platform lain.

Model bahasa terus bertambah besar dengan harapan bahwa kapasitas parameter menaikkan mutu prediksi. Harapan itu berakar pada hukum skala yang menunjukkan penurunan galat sebagai fungsi pangkat dari jumlah parameter, data, dan komputasi (Kaplan dkk., 2020; Hoffmann dkk., 2022). Pada tugas hilir yang sempit, seperti klasifikasi sentimen biner, hubungan tersebut belum tentu berlanjut karena sinyal yang tersedia terbatas oleh label, panjang teks, dan ambiguitas anotasi. LaYA adalah contoh model keputusan terbesar dalam kajian ini: arsitekturnya memakai ModernBERT-large dengan decision head dan total 421 juta parameter (Warner dkk., 2024; Convai Innovations, tanpa tahun). Pertanyaannya, apakah ukuran itu benar-benar memberi keunggulan dibandingkan model 66 sampai 355 juta parameter?

Hipotesis awal penelitian ini adalah bahwa model keputusan System One seperti LaYA dan Jev unggul pada analisis sentimen dibandingkan model encoder lama. System One di sini merujuk pada model non-autoregresif yang mengembalikan keputusan bertipe dan probabilitas dalam satu lintasan maju, bukan teks (Nazir, 2026). LaYA mewakili kategori itu karena bobot dan arsitekturnya terbuka, sedangkan Jev tidak diuji karena bobotnya tertutup. Pengujian dipusatkan pada Macro-F1 lintas 13 gim, bukan pada latensi atau biaya.

Penelitian sebelumnya di bidang sentimen gim umumnya mengevaluasi satu model pada satu dataset atau satu platform. Studi tentang CRM ekosistem gim digital mengolah umpan balik konsumen tanpa menguji generalisasi ke judul lain (Poddar dkk., 2026). Studi peramalan persepsi pengguna Steam memakai BERT dan pemodelan topik pada korpus multi-genre, tetapi tidak membandingkan rentang ukuran model (Priambodo dkk., 2026). Hybrid RoBERTa-BiLSTM diuji untuk sentimen umum, bukan lintas judul gim (Rahman dkk., 2025). Akibatnya, bukti tentang kapan model besar layak dipakai pada domain ini masih terbatas, terutama karena perbandingan yang ada tidak memakai protokol uji eksternal yang identik.

Penelitian ini mengisi celah tersebut dengan empat kontribusi. Pertama, tersedia perbandingan tujuh model dalam rentang 66 juta sampai 421 juta parameter, termasuk dua model hasil distilasi dan satu baseline leksikal, pada 13 judul gim uji yang sama sekali tidak dipakai saat pelatihan. Kedua, hasil dianalisis dengan uji Friedman, uji pasangan berbasis permutasi dengan koreksi Holm, peringkat rata-rata, dan rasio efisiensi, sehingga klaim keunggulan tidak bergantung pada satu angka rata-rata. Ketiga, penelitian ini memisahkan efek ukuran model, efek judul gim, dan efek platform dengan membandingkan ulasan PlayStation Store dengan ulasan Steam. Keempat, hipotesis kategori System One diuji langsung pada LaYA, dengan memisahkan klaim akurasi dari klaim efisiensi inferensi.

Rumusan masalah penelitian ini ada empat. Apakah LaYA mengungguli transformer encoder lama dan efisien pada Macro-F1 lintas judul gim? Seberapa besar perbedaan Macro-F1 antar model pada uji eksternal? Apakah model di atas 180 juta parameter memberi peningkatan yang konsisten? Seberapa jauh performa berubah ketika domain uji berpindah dari Steam ke PlayStation Store? Jawabannya diharapkan menjadi dasar pemilihan model untuk sistem analisis sentimen gim yang terbatas sumber daya.

## 2. Tinjauan Pustaka

### 2.1 Model keputusan System One

Model keputusan System One adalah kelas model non-autoregresif yang menerima state dan pertanyaan bertipe, lalu mengembalikan pilihan, skor, atau probabilitas dalam satu lintasan maju (Nazir, 2026). LaYA adalah implementasi terbuka berbasis ModernBERT-large dengan decision head (Convai Innovations, tanpa tahun), sedangkan Jev adalah implementasi tertutup dari TypeSafe AI. Klaim kategori ini berpusat pada efisiensi inferensi: keluaran terstruktur, biaya per keputusan rendah, dan kalibrasi probabilitas. Tinjauan Nazir (2026) menyimpulkan bahwa bukti keunggulan kecepatan dan biaya cukup kuat, tetapi paritas akurasi dengan model frontier belum mapan secara umum dan kalibrasi bergantung pada domain. Pengembang LaYA mengklaim latensi 33 sampai 38 ms pada GPU, lebih cepat dari 150 ms yang dilaporkan untuk Jev (Nandakishor, 2026). Penelitian ini tidak mengukur latensi, sehingga klaim tersebut tidak diuji di sini.

### 2.2 Analisis sentimen pada domain gim

Ulasan gim menjadi objek yang matang untuk analisis sentimen karena volumenya besar dan langsung memengaruhi keputusan pengguna. Poddar dkk. (2026) memetakan bagaimana umpan balik konsumen di forum dan platform ulasan dapat diproses menjadi wawasan CRM, termasuk tantangan menghadapi teks emosional yang granular. Priambodo dkk. (2026) mengombinasikan sentimen BERT dengan BERTopic dan peramalan jangka pendek untuk memantau persepsi pengguna Steam lintas genre. Pada tingkat metode, Rahman dkk. (2025) menunjukkan bahwa representasi kontekstual RoBERTa yang digabung dengan lapisan berurutan mengungguli beberapa baseline pada teks ulasan yang panjang dan heterogen. Syifa dkk. (2026) melengkapi gambaran dengan studi sentimen eSport di media sosial memakai AdaBoost. Empat studi itu memperlihatkan bahwa domain gim sudah diteliti dari sisi aplikasi dan metode, tetapi belum ada yang membandingkan model keputusan besar dengan transformer efisien pada satu set judul uji yang sama.

### 2.3 Hukum skala dan imbal hasil menurun

Kaplan dkk. (2020) merumuskan bahwa galat model bahasa turun mengikuti hukum pangkat terhadap jumlah parameter, data, dan komputasi. Hoffmann dkk. (2022) mengoreksi alokasi optimal dengan menunjukkan bahwa model dan token pelatihan perlu dinaikkan secara seimbang, bukan hanya model. Kedua temuan itu berlaku pada galat pra-pelatihan. Pada fine-tuning untuk tugas tertentu, kurva dapat mendatar lebih cepat karena kapasitas tambahan tidak lagi menambah informasi yang relevan dengan label. Penelitian ini tidak menguji hukum skala secara langsung, tetapi memakai kerangka tersebut untuk menafsirkan pola peringkat di atas rentang 66 sampai 421 juta parameter.

### 2.4 Analisis sentimen lintas domain

Adaptasi lintas domain sudah menjadi persoalan klasik. Blitzer dkk. (2007) menunjukkan bahwa fitur yang bertahan lintas domain dapat dipakai untuk mentransfer pengetahuan sentimen dari sumber berlabel ke target tanpa label. Pada bahasa Indonesia, Angdresey dkk. (2025) memakai pelabelan BERT, oversampling acak, dan Naïve Bayes Multinomial untuk sentimen komentar debat politik di YouTube, sedangkan Murfi dkk. (2024) menggabungkan representasi BERT dengan jaringan konvolusi dan rekuren untuk sentimen e-commerce. Anoop dkk. (2024) mendekati masalah yang sama dengan graph embedding dan menambahkan penjelasan model, sedangkan Alnasrawi dkk. (2024) memakai fitur jaringan teks bersama beberapa algoritma klasik. Pola yang muncul dari kelompok ini adalah pentingnya menguji pada teks target yang benar-benar berbeda, bukan hanya membagi data secara acak. Pergeseran dari Steam ke PlayStation Store dan dari satu judul ke judul lain dalam penelitian ini adalah varian pragmatis dari perhatian tersebut.

### 2.5 Model efisien dan fine-tuning hemat parameter

DistilBERT menunjukkan bahwa model yang lebih kecil dapat mempertahankan sebagian besar kemampuan pemahaman bahasa dengan biaya komputasi jauh lebih rendah (Sanh dkk., 2019). DistilRoBERTa mengikuti resep yang sama pada RoBERTa-base dan memangkas ukuran menjadi 82 juta parameter dengan kecepatan sekitar dua kali lipat (DistilRoBERTa-base model card, tanpa tahun). Hussain dkk. (2025) menguji MobileBERT dan DistilBERT untuk pengenalan emosi serta sentimen multitugas pada perangkat tepi, dan menemukan bahwa penghematan sumber daya dapat diterima untuk skenario terbatas. Ghatora dkk. (2024) membandingkan machine learning klasik dengan LLM terpratlatih pada analisis sentimen ulasan produk. Di sisi lain, spektrum metode penyesuaian mencakup LoRA yang membekukan bobot dasar dan melatih matriks berperingkat rendah (Hu dkk., 2021). Penelitian ini tidak memakai LoRA, melainkan fine-tuning penuh atas model terpratlatih atau hasil distilasi, sehingga hasilnya mencerminkan biaya penyesuaian penuh.

### 2.6 Posisi penelitian

Model yang dibandingkan berasal dari tiga keluarga representasi. DeBERTa-v3 memakai pre-training bergaya ELECTRA dengan embedding yang dipisahkan gradiennya (He dkk., 2021). RoBERTa dan varian distilasinya memakai BPE 50 ribu kosakata (Liu dkk., 2019). LaYA dibangun di atas ModernBERT-large yang mengombinasikan attention lokal dan global, RoPE, serta konteks panjang (Warner dkk., 2024), lalu menambahkan decision head. Baseline TF-IDF dengan regresi logistik mewakili sinyal leksikal murni (Salton & Buckley, 1988; Pedregosa dkk., 2011). Dengan menyatukan ketiga keluarga pada satu protokol uji, penelitian ini dapat memisahkan keunggulan arsitektur dari keunggulan jumlah parameter.

## 3. Metodologi

### 3.1 Data latih

Data latih berupa gabungan ulasan Grand Theft Auto V dari Steam dan dataset ulasan Steam 2025 berbahasa Inggris (Fountain, 2025). Keduanya difilter dan diseimbangkan antarkelas, lalu dibersihkan dari teks kosong dan duplikat. Hasil pengolahan adalah 68.314 baris, terdiri atas 61.482 baris latih dan 6.832 baris validasi. Untuk LaYA, 400 baris dipisahkan sebagai kalibrasi sehingga pelatihan memakai 61.082 baris dan kalibrasi 400 baris. Pemisahan ini mengikuti alur pelatihan LaYA dan tidak diterapkan pada model lain. Validasi gabungan dipakai untuk memilih checkpoint dan melaporkan performa internal.

### 3.2 Data uji eksternal

Data uji eksternal tidak dipakai pada tahap pelatihan maupun pemilihan model. GTA VI diambil dari ulasan PlayStation Store sebanyak 265 baris bersih (166 positif, 99 negatif) setelah 271 baris mentah dibersihkan. Dua belas gim Steam dirilis pada 2026 dan diambil melalui endpoint `IUserReviewsService/GetAppReviews` Steam Web API. Permintaan memakai `day_range=365` hari agar tidak terbatas pada jendela default 30 hari, `purchase_type` seluruh pembelian, dan filter bahasa Inggris. Setiap gim difilter ke teks lebih dari 20 karakter, tanpa duplikat, lalu dibatasi maksimal 500 ulasan per kelas. Gim dengan salah satu kelas di bawah 100 ulasan dilewati. Batas per kelas diterapkan secara independen agar rasio alami tidak dipaksa seimbang; beberapa gim hanya menyediakan satu kelas di bawah 500 sehingga jumlah akhirnya lebih kecil. Total data uji adalah 7.079 baris dari 13 gim, dengan median 547 baris per gim dan rentang 126 sampai 1.000 baris (Tabel 1).

**Tabel 1.** Komposisi data uji eksternal per gim.

| Gim | Platform | n | Positif | Negatif |
|---|---|---:|---:|---:|
| Resident Evil Requiem | Steam | 126 | 63 | 63 |
| The Blood of Dawnwalker | Steam | 220 | 110 | 110 |
| GTA VI | PlayStation Store | 265 | 166 | 99 |
| Star Wars: Galactic Racer | Steam | 308 | 154 | 154 |
| Subnautica 2 | Steam | 418 | 209 | 209 |
| 007 First Light | Steam | 542 | 271 | 271 |
| AetherCycle | Steam | 547 | 303 | 244 |
| Zenless Zone Zero | Steam | 626 | 500 | 126 |
| Casualties: Unknown | Steam | 627 | 500 | 127 |
| MECCHA CHAMELEON | Steam | 658 | 500 | 158 |
| Crimson Desert | Steam | 770 | 385 | 385 |
| Forza Horizon 6 | Steam | 972 | 486 | 486 |
| Dawn of War IV | Steam | 1.000 | 500 | 500 |
| **Total** | | **7.079** | **4.147** | **2.932** |

### 3.3 Model

Tujuh model dibandingkan. LaYA memakai ModernBERT-large 395 juta parameter ditambah decision head dua lapis, dengan total 421 juta parameter. DeBERTa-v3-base memiliki 184 juta parameter, RoBERTa-large 355 juta, RoBERTa-base 125 juta, DistilRoBERTa 82 juta, dan DistilBERT 66 juta. Baseline leksikal memakai TF-IDF kata dan karakter dengan regresi logistik, C = 1,0, tanpa penyetelan pada data validasi. Semua model transformer atau turunannya memakai kepala klasifikasi dua kelas (positif dan negatif).

### 3.4 Pengaturan pelatihan

Pelatihan baseline transformer dilakukan pada dua GPU Tesla T4 dengan effective batch size 64, dua epoch, panjang maksimum 256 token, dan seed 42. DeBERTa-v3 dilatih dengan presisi FP32 karena ketidakstabilan FP16 pada T4, sedangkan transformer baseline lain memakai FP16. LaYA dilatih pada satu GPU dengan micro-batch 4 dan akumulasi gradien 16 (effective batch 64), presisi bf16, learning rate encoder 2,5 × 10⁻⁵ dan head 1 × 10⁻⁴, panjang maksimum 512 token untuk encoder dan 256 untuk head. Perbedaan presisi dan jumlah GPU ini dicatat sebagai keterbatasan. Setiap pelatihan memakai seed 42; prediksi mentah, metrik per model, dan skrip evaluasi disimpan bersama artefak eksperimen sehingga hasil dapat direproduksi. Tabel 2 merangkum konfigurasi pelatihan yang terverifikasi dari metadata eksperimen.

**Tabel 2.** Konfigurasi pelatihan per model.

| Model | Parameter (juta) | Panjang maksimum | Presisi | Learning rate | Batch efektif | Epoch | GPU |
|---|---:|---:|---|---:|---:|---:|---|
| DeBERTa-v3 | 184 | 256 | FP32 | 2 × 10⁻⁵ | 64 | 2 | 2 × T4 |
| RoBERTa-large | 355 | 256 | FP16 | 1 × 10⁻⁵ | 64 | 2 | 2 × T4 |
| RoBERTa-base | 125 | 256 | FP16 | 2 × 10⁻⁵ | 64 | 2 | 2 × T4 |
| DistilRoBERTa | 82 | 256 | FP16 | 2 × 10⁻⁵ | 64 | 2 | 2 × T4 |
| DistilBERT | 66 | 256 | FP16 | 2 × 10⁻⁵ | 64 | 2 | 2 × T4 |
| LaYA | 421 | 512 (head 256) | bf16 | 2,5 × 10⁻⁵ (encoder); 1 × 10⁻⁴ (head) | 64 | 2 | 1 × T4 |
| TF-IDF + LogReg | tanpa parameter | tidak berlaku | CPU | tidak berlaku | tidak berlaku | tidak berlaku | CPU |

### 3.5 Metrik dan analisis

Macro-F1 menjadi metrik utama karena kelas pada beberapa gim tidak seimbang, misalnya Zenless Zone Zero (500 positif berbanding 126 negatif) dan GTA VI (166 berbanding 99). Accuracy, precision makro, dan recall makro dilaporkan sebagai pelengkap. Perbandingan model dilakukan dengan uji Friedman pada 13 gim sebagai blok, dilanjutkan uji pasangan berbasis permutasi tanda (10.000 iterasi) terhadap model dengan rata-rata tertinggi dan koreksi Holm. Peringkat rata-rata per gim dan jumlah kemenangan atau seri juga dilaporkan. Ketidakpastian rata-rata lintas gim diestimasi dengan bootstrap resampling 10.000 kali atas 13 gim, termasuk distribusi selisih berpasangan antar model dan probabilitas menjadi model terbaik. Besaran efek uji Friedman dilaporkan sebagai Kendall's W. Rasio efisiensi dihitung sebagai rata-rata Macro-F1 per 100 juta parameter.

Asumsi statistik perlu dinyatakan. Uji Friedman mengasumsikan blok gim saling independen dan peringkat model dapat dibandingkan dalam setiap blok; asumsi ini hanya sebagian terpenuhi karena judul gim berbagi genre, platform, dan komunitas. Uji permutasi tanda mengasumsikan selisih antar model dapat dipertukarkan di bawah hipotesis nol, sedangkan bootstrap memperlakukan gim sebagai unit resampling yang representatif. Dengan 13 blok, asumsi tersebut tidak dapat diuji sepenuhnya. Karena itu, hasil uji dipakai sebagai bukti pendukung, bukan konfirmasi final.

Kriteria penilaian klaim ditetapkan eksplisit. Keunggulan sebuah model dianggap didukung hanya bila selisih rata-rata bertanda sama pada uji pasangan terkoreksi Holm (α = 0,05) dan interval bootstrap 95% tidak memuat nol. Klaim yang memenuhi satu syarat saja dilaporkan sebagai indikasi, dan klaim yang tidak memenuhi keduanya dilaporkan sebagai tidak terbedakan.

## 4. Hasil

### 4.1 Peringkat keseluruhan

Tabel 3 merangkum performa ketujuh model pada 13 gim. RoBERTa-large memperoleh rata-rata Macro-F1 tertinggi (0,9376), diikuti DeBERTa-v3 (0,9369). Selisih keduanya hanya 0,0007 dan tidak signifikan (p = 0,774). LaYA berada di posisi ketiga dengan 0,9282, disusul RoBERTa-base (0,9246), DistilRoBERTa (0,9134), DistilBERT (0,8986), dan TF-IDF dengan regresi logistik (0,8621).

**Tabel 3.** Rata-rata Macro-F1 pada 13 gim, simpangan baku, peringkat rata-rata, jumlah kemenangan atau seri, dan efisiensi.

| Model | Parameter (juta) | Rata-rata Macro-F1 | Simpangan baku | Peringkat rata-rata | Menang atau seri | F1 per 100 juta parameter |
|---|---:|---:|---:|---:|---:|---:|
| RoBERTa-large | 355 | 0,9376 | 0,0305 | 2,000 | 5 | 0,264 |
| DeBERTa-v3 | 184 | 0,9369 | 0,0274 | 2,038 | 5 | 0,509 |
| LaYA | 421 | 0,9282 | 0,0294 | 3,115 | 2 | 0,220 |
| RoBERTa-base | 125 | 0,9246 | 0,0312 | 3,538 | 2 | 0,740 |
| DistilRoBERTa | 82 | 0,9134 | 0,0407 | 4,615 | 1 | 1,114 |
| DistilBERT | 66 | 0,8986 | 0,0403 | 5,846 | 0 | 1,362 |
| TF-IDF + LogReg | tanpa parameter | 0,8621 | 0,0461 | 6,846 | 0 | tidak berlaku |

### 4.2 Variasi antar gim

Rentang rata-rata antar gim jauh lebih besar daripada selisih antar model. Gim tersulit adalah Zenless Zone Zero (0,860 rata-rata seluruh model), Casualties: Unknown (0,867), dan Forza Horizon 6 (0,887). Gim termudah adalah The Blood of Dawnwalker (0,966), Star Wars: Galactic Racer (0,950), dan 007 First Light (0,946). Selisih antara gim tersulit dan termudah mencapai 0,106, sedangkan selisih antara model terbaik dan terburuk 0,075. Dengan kata lain, judul gim menjelaskan variasi yang hampir sebesar perbedaan model.

Kemenangan tersebar. RoBERTa-large dan DeBERTa-v3 masing-masing menempati nilai tertinggi pada 5 gim (termasuk seri), LaYA pada 2 gim, RoBERTa-base pada 2 gim, dan DistilRoBERTa pada 1 gim. LaYA menang pada Casualties: Unknown (0,9100) dan Dawn of War IV (0,9610). DistilRoBERTa mencatat nilai tertinggi pada The Blood of Dawnwalker (0,9909), sedangkan DeBERTa-v3 menang pada GTA VI, Forza Horizon 6, Subnautica 2, Star Wars: Galactic Racer, dan Zenless Zone Zero.

### 4.3 Uji statistik

Uji Friedman atas 13 blok gim menghasilkan χ² = 58,07 dengan p < 0,001, sehingga minimal satu model berbeda secara sistematis. Besaran efeknya, Kendall's W = 0,744, menunjukkan kesepakatan peringkat yang kuat antar gim. Uji permutasi pasangan terhadap RoBERTa-large dengan koreksi Holm memberi hasil sebagai berikut. DeBERTa-v3 tidak berbeda (selisih −0,0007; p = 0,774). LaYA berbeda pada uji mentah (selisih −0,0094; p = 0,037) tetapi tidak bertahan setelah koreksi Holm (p = 0,074). RoBERTa-base (p = 0,006), DistilBERT (p = 0,003), DistilRoBERTa (p = 0,001), dan TF-IDF (p = 0,002) berbeda secara signifikan setelah koreksi. Peringkat rata-rata menempatkan RoBERTa-large dan DeBERTa-v3 hampir identik (2,000 dan 2,038), sedangkan LaYA di 3,115.

### 4.4 Lintas platform

Rata-rata seluruh model pada GTA VI dari PlayStation Store adalah 0,9189, sedangkan rata-rata pada 12 gim Steam adalah 0,9141. Tidak ada penurunan sistematis ketika domain berpindah platform. Per model, selisih GTA VI terhadap rata-rata Steam berkisar dari −0,013 (RoBERTa-large) sampai +0,043 (TF-IDF). DeBERTa-v3 turun 0,004, LaYA turun 0,003, DistilRoBERTa naik 0,009, dan DistilBERT naik 0,009. TF-IDF justru paling tinggi di GTA VI (0,9016) dibanding rata-rata Steam-nya (0,8588).

### 4.5 Efisiensi

Rasio Macro-F1 per 100 juta parameter menempatkan DistilBERT di puncak (1,362), diikuti DistilRoBERTa (1,114), RoBERTa-base (0,740), DeBERTa-v3 (0,509), RoBERTa-large (0,264), dan LaYA (0,220). Rasio ini tidak menentukan pilihan akhir karena model terkecil punya nilai absolut paling rendah. DistilRoBERTa memberi kompromi terkuat antara ukuran dan akurasi: 0,9134 dengan 82 juta parameter, hanya 0,024 di bawah model terbaik. Sebaliknya, LaYA memerlukan 421 juta parameter untuk mencapai 0,928, atau 237 juta parameter lebih banyak daripada DeBERTa-v3 dengan selisih rata-rata negatif 0,009.

### 4.6 Ketidakpastian dan ketahanan peringkat

Bootstrap atas 13 gim (10.000 resampel) memberi interval kepercayaan 95% rata-rata Macro-F1 pada Tabel 4. Interval model teratas saling tumpang tindih lebar, konsisten dengan uji Holm yang tidak memisahkan RoBERTa-large dan DeBERTa-v3.

**Tabel 4.** Interval kepercayaan bootstrap 95% rata-rata Macro-F1 dan probabilitas menjadi model terbaik.

| Model | Rata-rata | CI 95% | P(model terbaik) |
|---|---:|---|---:|
| RoBERTa-large | 0,9376 | [0,9221; 0,9538] | 0,623 |
| DeBERTa-v3 | 0,9369 | [0,9225; 0,9513] | 0,375 |
| LaYA | 0,9282 | [0,9127; 0,9434] | 0,002 |
| RoBERTa-base | 0,9246 | [0,9078; 0,9403] | 0,000 |
| DistilRoBERTa | 0,9134 | [0,8921; 0,9346] | 0,000 |
| DistilBERT | 0,8986 | [0,8775; 0,9193] | 0,000 |
| TF-IDF + LogReg | 0,8621 | [0,8367; 0,8849] | 0,000 |

Selisih berpasangan DeBERTa-v3 terhadap LaYA adalah +0,009 dengan interval [+0,002; +0,016] dan P(DeBERTa > LaYA) = 0,992. Selisih RoBERTa-large terhadap DeBERTa-v3 adalah +0,001 [−0,004; +0,005], sedangkan selisih DistilRoBERTa terhadap DeBERTa-v3 adalah −0,024 [−0,034; −0,013]. Bukti bootstrap mengarah pada keunggulan DeBERTa-v3 atas LaYA yang cukup konsisten, tetapi koreksi Holm dalam keluarga tujuh model belum mencapai ambang 0,05 (p = 0,074). Klaim yang jujur adalah adanya indikasi keunggulan, bukan kepastian.

![Heatmap Macro-F1 semua model pada 13 gim](fig_heatmap.png)

**Gambar 1.** Macro-F1 setiap model pada 13 gim. Baris menunjukkan model, kolom menunjukkan gim, dan warna yang lebih terang menunjukkan nilai yang lebih tinggi.

![Grouped bar Macro-F1 per model dan gim](fig_grouped_bar.png)

**Gambar 2.** Perbandingan Macro-F1 per model dan per gim.

![Efisiensi model: Macro-F1 terhadap jumlah parameter](fig_efficiency.png)

**Gambar 3.** Rata-rata Macro-F1 terhadap jumlah parameter, dengan simpangan baku antar gim sebagai error bar. Garis putus-putus adalah baseline TF-IDF yang tidak memakai parameter transformer.

## 5. Diskusi

### 5.1 Imbal hasil menurun di atas 180 juta parameter

Hasil paling konsisten adalah tidak adanya keunggulan yang berarti bagi model di atas sekitar 180 juta parameter. LaYA (421 juta) tidak mengungguli DeBERTa-v3 (184 juta) pada rata-rata 13 gim, bahkan sedikit di bawahnya. RoBERTa-large (355 juta) hanya unggul 0,0007 dan tidak signifikan. Sebaliknya DistilRoBERTa (82 juta) hanya tertinggal 0,024 dari puncak. Pola ini sejalan dengan gagasan bahwa kurva hukum skala pada pra-pelatihan tidak otomatis berlanjut pada tugas hilir yang sempit (Kaplan dkk., 2020; Hoffmann dkk., 2022). Kapasitas tambahan tidak menambah informasi yang relevan dengan label biner, sementara ambiguitas label dan panjang teks membatasi plafon yang bisa dicapai.

Temuan ini bukan pembuktian bahwa hukum skala salah. Dataset uji dibatasi 500 ulasan per kelas, label berasal dari rekomendasi pengguna, dan hanya satu seed dipakai. Yang bisa dikatakan adalah dalam kondisi tugas dan data ini, penambahan parameter dari 184 juta ke 421 juta tidak memberi manfaat terukur.

### 5.2 Hipotesis System One dan posisi LaYA

Hipotesis awal penelitian ini adalah bahwa model keputusan System One seperti LaYA dan Jev unggul pada analisis sentimen dibandingkan model encoder lama. Hasil 13 gim tidak mendukung hipotesis itu pada akurasi. LaYA berada di peringkat ketiga (rata-rata 0,9282), 0,009 di bawah DeBERTa-v3 dan 0,001 di bawah RoBERTa-large. Uji Holm dalam keluarga tujuh model belum memisahkan LaYA dari RoBERTa-large (p = 0,074), tetapi bootstrap pasangan menunjukkan indikasi yang konsisten: P(DeBERTa > LaYA) = 0,992 dengan interval selisih [+0,002; +0,016]. LaYA menang pada 2 dari 13 gim dan mencatat rasio efisiensi terendah di antara model transformer (0,220 per 100 juta parameter).

Verdikt yang jujur adalah tidak ada bukti keunggulan akurasi, dan ada indikasi LaYA lebih rendah dari model 184 juta parameter. Ini tidak membuktikan kategori System One gagal, karena hanya satu model dari kategori itu yang diuji, tugasnya klasifikasi biner sederhana, dan latensi maupun biaya tidak diukur. Tinjauan Nazir (2026) juga mencatat bahwa keunggulan kecepatan dan biaya lebih kuat daripada paritas akurasi; temuan penelitian ini sejalan dengan kesimpulan tersebut.

Beberapa penjelasan mungkin, dan semuanya bersifat dugaan yang perlu diuji. Pertama, decision head dilatih untuk menilai opsi, bukan untuk menghasilkan representasi kalimat yang dioptimalkan bagi klasifikasi biner sederhana. Kedua, pelatihan LaYA memakai kalibrasi 400 baris dan presisi bf16 pada satu GPU, berbeda dari baseline. Ketiga, domain ulasan gim yang sangat informal bisa lebih cocok dengan kosakata BPE RoBERTa yang terlatih pada korpus web besar daripada tokenizer ModernBERT. Keempat, variasi antar gim lebih besar daripada selisih antar model, sehingga kemenangan pada dua gim bisa mencerminkan kecocokan kebetulan. Tanpa variasi seed dan analisis kesalahan per jenis teks, penjelasan ini belum bisa dipilih satu di atas yang lain.

### 5.3 Stabilitas lintas platform dan lintas gim

Tidak ada penurunan drastis ketika domain uji berpindah dari Steam ke PlayStation Store. Rata-rata GTA VI sedikit lebih tinggi daripada rata-rata Steam. Hasil ini masuk akal karena kedua platform memuat bahasa Inggris informal dengan topik yang sama, dan perbedaan mekanisme penilaian tidak mengubah kosakata sentimen secara mendasar. Efek platform jauh lebih kecil daripada efek gim: rentang antar gim 0,106, sedangkan selisih platform 0,005.

Temuan tersebut memperluas bukti adaptasi domain klasik (Blitzer dkk., 2007) ke konteks ulasan gim: perpindahan platform tidak selalu menjadi sumber pergeseran domain yang besar. Sebaliknya, perbedaan judul, genre, dan ukuran komunitas tampak lebih menentukan. Studi sentimen lintas genre pada Steam juga menunjukkan pentingnya memisahkan komponen topik dari komponen sentimen (Priambodo dkk., 2026), yang konsisten dengan pengamatan bahwa gim tersulit bukan platform yang berbeda, melainkan gim dengan komunitas dan gaya ulasan yang khas, seperti Zenless Zone Zero dan Casualties: Unknown.

### 5.4 Baseline leksikal dan implikasi praktis

TF-IDF dengan regresi logistik memperoleh rata-rata terendah (0,8621) dan tidak menang pada satu gim pun. Namun, baseline ini paling murah, tidak memerlukan GPU, dan pada GTA VI mencapai 0,9016, hanya 0,005 di bawah DistilBERT. Artinya, sinyal leksikal eksplisit memang kuat pada ulasan PlayStation Store, sementara pada gim Steam yang penuh jargon dan gaya penulisan tidak baku, representasi kontekstual memberi keunggulan sekitar 4 sampai 8 poin. Klaim ini bersifat indikatif, bukan kausal: penelitian ini tidak melakukan ablasi fitur atau analisis kata per kelas.

Untuk praktik, pilihan model bergantung pada tujuan. DeBERTa-v3 memberi akurasi terbaik secara statistik setara dengan RoBERTa-large pada 184 juta parameter. DistilRoBERTa memberi alternatif 82 juta parameter yang hanya tertinggal 0,024. LaYA masuk akal bila yang dibutuhkan adalah antarmuka keputusan seragam dalam satu lintasan, bukan bila yang dioptimalkan adalah Macro-F1 per parameter. Baseline TF-IDF tetap layak sebagai penyaring awal atau pembanding murah, terutama pada platform dengan ulasan yang lebih eksplisit.

## 6. Keterbatasan

Pertama, ukuran data uji tidak seragam, dari 126 sampai 1.000 baris per gim. Interval kepercayaan 95% perkiraan untuk Macro-F1 sekitar ±5 poin persentase pada n = 126, ±3 poin pada n = 265, dan ±2 poin pada n = 1.000. Perbedaan antar model yang kecil, termasuk LaYA dan RoBERTa-large, tidak dapat dipastikan hanya dari nilai rata-rata.

Kedua, setiap model dilatih dan diuji satu kali dengan seed tunggal. Variasi akibat inisialisasi dan urutan data tidak diukur, sehingga uji statistik di tingkat gim hanya menguji konsistensi lintas gim, bukan variabilitas pelatihan.

Ketiga, presisi pelatihan tidak seragam: DeBERTa-v3 memakai FP32, baseline lain FP16, dan LaYA bf16 pada satu GPU. Perbedaan ini dapat memengaruhi stabilitas angka dan menjadi variabel perancu kecil.

Keempat, label uji berasal dari rekomendasi pengguna Steam dan skor PlayStation Store, bukan anotasi ahli. Sarkasme, ulasan campuran, dan review bombing tidak disaring. Pada GTA VI, 15 ulasan dengan rating 3 diberi label positif; pada subset rating ekstrem (n = 250), F1 LaYA mencapai 0,9833 berbanding 0,9257 pada seluruh set, yang menunjukkan batas label yang ambigu.

Kelima, 13 gim tidak independen secara statistik. Genre, popularitas, dan budaya komunitas saling tumpang tindih, sehingga peringkat rata-rata dapat dipengaruhi komposisi judul. Tidak ada stratifikasi genre atau analisis peringkat berbobot.

Keenam, penelitian ini hanya memakai teks berbahasa Inggris dan tidak mengevaluasi ulasan berbahasa Indonesia atau campuran.

Ketujuh, klaim lintas platform hanya didukung GTA VI dari PlayStation Store. Platform lain, seperti Xbox atau Epic Games Store, tidak diuji.

Kedelapan, LaYA adalah checkpoint hasil pelatihan sendiri dengan runtime kustom. Detail arsitektur head dan kalibrasinya tidak divariasikan, sehingga penelitian ini mengevaluasi satu konfigurasi, bukan keluarga konfigurasi LaYA.

Kesembilan, hanya LaYA yang mewakili kategori System One; Jev dan model keputusan lain tidak diuji karena bobotnya tertutup. Latensi, biaya per keputusan, dan kalibrasi probabilitas LaYA juga tidak diukur, sehingga klaim efisiensi kategori tersebut tidak dapat dinilai dari penelitian ini.

## 7. Kesimpulan

Penelitian ini menguji hipotesis bahwa LaYA, sebagai model keputusan System One, unggul pada analisis sentimen ulasan gim. Pada 13 judul gim dan 7.079 ulasan uji, hipotesis itu tidak didukung pada Macro-F1: LaYA mencapai 0,928 dan peringkat ketiga, sementara DeBERTa-v3 (0,937) dan RoBERTa-large (0,938) berada di atasnya dengan selisih antar keduanya tidak signifikan. DistilRoBERTa (82 juta) menawarkan kompromi terbaik antara akurasi dan ukuran (0,913). Perpindahan dari Steam ke PlayStation Store tidak menurunkan performa secara sistematis, dan perbedaan antar judul gim jauh lebih besar daripada perbedaan antarplatform.

Implikasi praktisnya, pemilihan model sebaiknya didasarkan pada Macro-F1 per parameter dan kebutuhan antarmuka keputusan, bukan pada asumsi bahwa model System One atau model terbesar otomatis paling akurat. Keunggulan struktural LaYA, yaitu keputusan dalam satu lintasan, belum diukur dalam penelitian ini. Penelitian lanjutan perlu mengukur latensi dan biaya, mengulang pelatihan dengan beberapa seed, menambah anotasi manusia, dan menstratifikasi genre sebelum keunggulan kategori System One dapat disimpulkan.

## Daftar Pustaka

Alnasrawi, A. M., Alzubaidi, A. M. N., & Al-Moadhen, A. A. (2024). Improving sentiment analysis using text network features within different machine learning algorithms. *Bulletin of Electrical Engineering and Informatics, 13*(1), 405-412. https://doi.org/10.11591/eei.v13i1.5576

Angdresey, A., Sitanayah, L., & Tangka, I. L. H. (2025). Sentiment analysis for political debates on YouTube comments using BERT labeling, random oversampling, and multinomial naïve Bayes. *Journal of Computing Theories and Applications.*

Anoop, V. S., Krishna, C. S., & Govindarajan, U. H. (2024). Graph embedding approaches for social media sentiment analysis with model explanation. *International Journal of Information Management Data Insights, 4*, 100221.

Blitzer, J., McDonald, R., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. *Proceedings of the 45th Annual Meeting of the Association for Computational Linguistics*.

Convai Innovations. (tanpa tahun). *LaYA: Decision model 421M berbasis ModernBERT-large* [Model card]. Hugging Face. Diambil 7 Desember 2026, dari https://huggingface.co/convaiinnovations/laya

DistilRoBERTa-base model card. (tanpa tahun). *Model card for DistilRoBERTa base* [Model card]. Hugging Face. Diambil 7 Desember 2026, dari https://huggingface.co/distilbert/distilroberta-base

Fountain, D. (2025). *The Steam Dataset 2025: A large-scale, multi-modal dataset of the Steam gaming platform*. Zenodo. https://doi.org/10.5281/zenodo.17286923

Ghatora, P. S., Hosseini, S. E., Pervez, S., Iqbal, M. J., & Shaukat, N. (2024). Sentiment analysis of product reviews using machine learning and pre-trained LLM. *Big Data and Cognitive Computing, 8*, 199.

He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. *arXiv:2111.09543.*

Hoffmann, J., Borgeaud, S., Mensch, A., dkk. (2022). Training compute-optimal large language models. *arXiv:2203.15556.*

Hu, E. J., Shen, Y., Wallis, P., dkk. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685.*

Hussain, M., Chen, C., Anwar, M., Ghorashi, S. A., Ahmed, A., Malik, M. S. A., & Yamin, I. (2025). Adaptive multitask emotion recognition and sentiment analysis using resource-constrained MobileBERT and DistilBERT: An efficient approach for edge devices. *PeerJ Computer Science, 11*, e3287. https://doi.org/10.7717/peerj-cs.3287

Kaplan, J., McCandlish, S., Henighan, T., dkk. (2020). Scaling laws for neural language models. *arXiv:2001.08361.*

Liu, Y., Ott, M., Goyal, N., dkk. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692.*

Murfi, H., Syamsyuriani, Gowandi, T., Ardaneswari, G., & Nurrohmah, S. (2024). BERT-based combination of convolutional and recurrent neural network for Indonesian sentiment analysis. *Applied Soft Computing, 151*, 111112.

Nandakishor, M. (2026, 18 September). *I built non-autoregressive decision models a year ago. Then a frontier lab called it a "breakthrough"*. DEV Community. https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me

Nazir, T. (2026). *Jev and the emergence of System One decision models: A structured review*. SSRN.

Pedregosa, F., Varoquaux, G., Gramfort, A., dkk. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Poddar, S., Deepansh, A., & Poornalatha, G. (2026). Leveraging sentiment analysis of consumer feedback for data-driven CRM in digital game ecosystems. *IEEE Access*. https://doi.org/10.1109/ACCESS.2026.3668801

Priambodo, M. P., Doewes, A., & Rohmadi, A. (2026). Forecasting user perception of Steam game reviews across multiple genres: A BERT sentiment-topic framework with topic attribution. *Journal of Embedded System Security and Intelligent Systems, 7*(3), 275-291. https://doi.org/10.59562/jessi.v7i3.13290

Rahman, M. M., Shiplu, A. I., Watanobe, Y., & Alam, M. (2025). RoBERTa-BiLSTM: A context-aware hybrid model for sentiment analysis. *IEEE Transactions on Emerging Topics in Computational Intelligence, 9*(6).

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513-523. https://doi.org/10.1016/0306-4573(88)90021-0

Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. *arXiv:1910.01108.*

Syifa, M., Khairina, N., Noviandri, D., Anisa, Y., & Novita, N. (2026). Analysis of public sentiment about Sea Games eSport on Twitter using the Adaboost algorithm. *Jurnal Teknoinfo, 20*(2), 198-208. https://doi.org/10.33365/teknoinfo.v20i2.1706

Warner, B., Chaffin, A., Clavié, B., dkk. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference. *arXiv:2412.13663.*
