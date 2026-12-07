# Evaluasi Model Keputusan LaYA vs Transformer Efisien untuk Analisis Sentimen Review Gim Lintas Platform

## 1. Abstrak

Kajian ini mengevaluasi model keputusan LaYA terhadap transformer efisien untuk analisis sentimen review gim lintas platform. Model keputusan LaYA merupakan arsitektur berbasis ModernBERT-large dengan decision head yang dikembangkan Convai Innovations, serta memiliki total parameter sekitar 421 juta. Pada kajian ini, LaYA dibandingkan dengan DeBERTa-v3-base, RoBERTa-large, DistilRoBERTa, RoBERTa-base, DistilBERT, dan model baseline TF-IDF serta regresi logistik.

Data latih gabungan berupa ulasan Grand Theft Auto V dari Steam dan ulasan Steam tahun 2025 dalam Bahasa Inggris, yang melalui proses pemfilteran dan penyimbangan, menghasilkan 68.314 baris data olahan, terdiri atas 61.482 baris latih dan 6.832 baris validasi. Untuk LaYA, pembagian data menggunakan 61.082 baris latih dan 400 baris kalibrasi. Data uji eksternal berupa ulasan Grand Theft Auto VI dari PlayStation Store, yang melalui tahap pembersihan, diperoleh 265 ulasan bersih, terdiri atas 166 ulasan positif dan 99 ulasan negatif, serta tidak digunakan pada tahap pelatihan.

Hasil pengukuran menunjukkan DeBERTa-v3-base mencapai Macro-F1 0,931 pada validasi dan 0,933 pada uji eksternal, sedangkan LaYA mencapai 0,930 dan 0,926 serta RoBERTa-large mencapai 0,931 dan 0,925. DistilRoBERTa mencapai 0,912 dan 0,922, sementara model baseline TF-IDF dengan regresi logistik mencapai 0,881 dan 0,902. Temuan ini menyatakan bahwa peningkatan jumlah parameter di atas sekitar 180 juta belum tentu meningkatkan performa pada konteks analisis sentimen review gim, dan bahwa model efisien dapat memberikan performa mendekati model yang lebih besar.

### Kata Kunci

Analisis Sentimen; Transformer Efisien; Fine-Tuning; Domain Adaptation; Macro-F1

## 2. Pendahuluan

Analisis sentimen merupakan cabang pemrosesan bahasa alami yang berfokus pada identifikasi dan pengukuran opini pengguna terhadap suatu produk, layanan, atau konten. Dalam industri gim, analisis sentimen review menjadi salah satu bentuk aplikasi yang semakin relevan, karena ulasan pengguna menjadi dasar pengambilan keputusan pembelian, strategi pengembangan produk, serta kebijakan pemasaran. Platform digital seperti Steam dan PlayStation Store menyediakan koleksi ulasan pengguna yang dapat dianalisis untuk memetakan kepuasan, kebutuhan, dan preferensi pemain.

Penelitian ini mengevaluasi model keputusan LaYA dalam sistem analisis sentimen review gim lintas platform. Model keputusan LaYA dibangun berbasis ModernBERT-large dengan decision head serta memiliki total parameter sekitar 421 juta, sehingga termasuk model keputusan berukuran besar. Ekspektasi penelitian awal menyatakan bahwa model keputusan berkapasitas besar akan cenderung memberikan performa analisis sentimen yang lebih unggul. Namun, perlu diuji kepraktisannya melalui pengukuran pada data uji eksternal.

Rumusan tujuan penelitian ini adalah untuk mengevaluasi performa model keputusan LaYA dibandingkan transformer efisien pada analisis sentimen review gim lintas platform. Tujuan utama penelitian adalah membandingkan performa antar model, mengevaluasi efisiensi pelatihan model, serta menganalisis ketahanan model terhadap perubahan platform.

Pembeda ekosistem antara Steam dan PlayStation Store mencerminkan variasi preferensi pengguna, pola perilaku pengulas, dan saluran distribusi yang berbeda pada domain gim. Perbedaan tersebut penting karena model yang dilatih pada satu platform perlu diuji pada platform lain untuk menilai daya tahan lintas platform. Ekspektasi utama penelitian ini adalah bahwa decision head pada model keputusan LaYA dapat menghasilkan keputusan dalam satu forward pass, sehingga proses keputusan dapat dilaksanakan secara efisien pada jumlah sampel uji eksternal yang relatif besar.

Celah kajian yang ingin diisi penelitian ini adalah minimnya studi yang menyediakan satu protokol uji eksternal yang identik untuk kelompok model dengan ukuran yang berbeda dalam satu pengukuran. Dengan demikian, penelitian ini membandingkan LaYA, DeBERTa-v3-base, RoBERTa-large, DistilRoBERTa, RoBERTa-base, DistilBERT, dan baseline TF-IDF pada protokol yang sama. Tujuan penelitian dan kontribusi utama adalah menyediakan estimasi performa lintas ukuran model, menegaskan posisi model keputusan besar dalam spektrum efisiensi, serta menambah bukti keterbatasan pelatihan model besar pada tugas analisis sentimen gim.

Perbedaan signifikan antara kelompok model besar dan model kecil pada tugas ini menjadi catatan penting. LaYA dengan 421 juta parameter memiliki performa yang lebih rendah dari DeBERTa-v3-base dengan 184 juta parameter pada uji eksternal, sehingga ekspektasi bahwa model besar akan secara otomatis unggul pada konteks ini tidak dapat dipenuhi pada tugas ini. Penelitian ini menegaskan perlunya evaluasi langsung pada data eksternal yang sama.

## 3. Tinjauan Pustaka

### 3.1 Scaling Laws

Kajian ini merujuk pada kerangka pembelajaran berbasis scaling laws yang meninjau hubungan antara jumlah data, komputasi, dan parameter dengan performa model. Kaplan dkk. (2020) menyatakan bahwa performa model bahasa semakin meningkat seiring dengan peningkatan data, komputasi, dan parameter, dengan pola yang merupakan power law, di mana imbal hasil marginal menurun seiring bertambahnya data, komputasi, dan parameter. Hoffmann dkk. (2022) melalui studi Chinchilla menekankan perlunya keseimbangan antara jumlah data dan komputasi untuk mencapai efisiensi pelatihan yang optimal. Hasil penelitian ini dibandingkan dengan kerangka tersebut untuk menafsirkan pola performa model yang berada di atas 180 juta parameter.

### 3.2 Analisis Sentimen Lintas Domain

Dalam konteks analisis sentimen review gim lintas platform, adaptasi lintas domain menjadi pertimbangan penting. Blitzer dkk. (2007) menunjukkan bahwa adaptasi domain dapat meningkatkan performa klasifikasi sentimen ketika data latih dan data pengujian berasal dari domain yang berbeda. Penelitian ini menguji ketahanan model terhadap perubahan platform Steam ke PlayStation Store. Dengan demikian, adaptasi lintas domain menjadi relevan bagi penelitian ini.

### 3.3 Parameter-Efficient Fine-Tuning

Hu dkk. (2021) memperkenalkan LoRA untuk penyesuaian model besar secara efisien. Konsep ini relevan dengan evaluasi model keputusan LaYA yang memakai decision head, serta menopang pemilihan pengaturan pelatihan dan efisiensi komputasi. Dalam spektrum metode penyesuaian parameter, LoRA merupakan salah satu contoh efisiensi yang populer. Studi ini tidak menggunakan LoRA, melainkan fine-tuning model terpretrainasi dan model hasil distilasi pada data tugas sentimen. Perbedaan ini penting untuk memahami bahwa penilaian dalam studi ini mencakup spektrum penuh, mulai dari model kecil hingga model keputusan besar.

### 3.4 Posisi Model yang Dievaluasi

Antar model yang diteliti pada kajian ini adalah DeBERTa-v3-base (He dkk., 2021), ModernBERT melalui model LaYA (Warner dkk., 2024; Convai Innovations, tanpa tahun), RoBERTa (Liu dkk., 2019), DistilBERT (Sanh dkk., 2019), DistilRoBERTa (DistilRoBERTa-base model card, tanpa tahun), serta baseline TF-IDF dan regresi logistik (Pedregosa dkk., 2011; Salton & Buckley, 1988).

DeBERTa-v3-base dengan 184 juta parameter merupakan baseline utama pada tahap awal penelitian. Model ini mencatatkan performa tinggi pada validasi dan uji eksternal. LaYA dengan 421 juta parameter merupakan model keputusan berbasis ModernBERT-large serta decision head, sehingga menjadi model terbesar dalam kajian ini. RoBERTa-large dengan 355 juta parameter merupakan varian model besar yang juga ditelusuri pada tugas serupa. DistilRoBERTa dengan 82 juta parameter merupakan model yang lebih kecil, namun mencatatkan performa yang tidak jauh di bawah DeBERTa-v3-base. Baseline TF-IDF dan regresi logistik menjadi acuan untuk menilai efektivitas representasi berbasis vektor kata. RoBERTa-base dengan 125 juta parameter merupakan model yang lebih kecil dari DeBERTa-v3-base namun mencatatkan performa yang lebih rendah pada uji eksternal. DistilBERT dengan 66 juta parameter merupakan model hasil distilasi yang mencatatkan performa lebih rendah pada validasi dan uji eksternal. Seluruh posisi model dalam kajian ini menjadi dasar untuk menilai efektivitas model pada tugas analisis sentimen.

## 4. Metodologi

### 4.1 Pengumpulan dan Pembersihan Data

Metodologi penelitian ini menggunakan dua kelompok data utama. Kelompok pertama adalah data latih gabungan yang terdiri atas ulasan Grand Theft Auto V dari Steam dan ulasan Steam tahun 2025, dalam Bahasa Inggris, yang melalui proses pemfilteran dan penyimbangan. Hasil pengolahan menghasilkan 68.314 baris data gabungan, terdiri atas 61.482 baris latih dan 6.832 baris validasi. Untuk model LaYA, pembagian data menggunakan 61.082 baris latih dan 400 baris kalibrasi sehingga total 61.482 baris yang digunakan untuk pelatihan dan kalibrasi.

Kelompok kedua adalah data uji eksternal yang terdiri atas ulasan Grand Theft Auto VI dari PlayStation Store, yang melalui proses pembersihan sehingga diperoleh 265 ulasan bersih, dengan 166 ulasan bersifat positif dan 99 ulasan bersifat negatif. Data uji eksternal ini tidak digunakan pada tahap pelatihan.

Pipeline pada data uji eksternal dimulai dari jumlah 271 ulasan mentah yang kemudian melalui proses pembersihan sehingga diperoleh 265 ulasan bersih. Hasil pembersihan tersebut menghasilkan jumlah kelas positif dan negatif masing-masing sebesar 166 dan 99. Karena proporsi kelas tidak seimbang, perhitungan evaluasi menggunakan Macro-F1 untuk menangkap performa model tanpa bias terhadap kelas mayoritas.

Tahap pelatihan dan evaluasi pada penelitian ini menggunakan protokol yang telah ditetapkan sebelumnya, sehingga hasil pengukuran dapat dikonsistenkan. Penggunaan data internal untuk validasi dan data eksternal untuk pengujian menjadi bagian penting dari desain penelitian.

Koherensi antara tahap pelatihan, validasi, dan pengujian menjadi kunci dalam menafsirkan hasil perbandingan antar model. Data internal digunakan untuk menyesuaikan model, sedangkan data eksternal digunakan untuk mengukur performa pada kondisi yang berbeda.

### 4.2 Pembagian Data

Data penelitian dibagi menjadi data latih, data validasi, dan data uji eksternal. Data latih dan validasi digunakan pada tahap pelatihan dan evaluasi internal, sedangkan data uji eksternal digunakan untuk pengujian performa model. Jumlah data latih gabungan dan validasi pada penelitian ini masing-masing sebesar 61.482 dan 6.832 baris.

### 4.3 Model yang Dievaluasi

Antara model yang dibandingkan pada penelitian ini adalah DeBERTa-v3-base dengan 184 juta parameter, LaYA dengan 421 juta parameter (ModernBERT-large 395 juta serta decision head dengan 2 layer transformer), RoBERTa-large dengan 355 juta parameter, DistilRoBERTa dengan 82 juta parameter, RoBERTa-base dengan 125 juta parameter, DistilBERT dengan 66 juta parameter, serta model baseline TF-IDF dan regresi logistik.

### 4.4 Pengaturan Pelatihan

Pelatihan baseline transformer dilakukan pada 2 GPU Tesla T4 dengan effective batch size 64, 2 epoch, max_len 256, dan seed 42. DeBERTa-v3-base menggunakan presisi FP32 karena ketidakstabilan FP16 pada GPU T4, sedangkan transformer baseline lainnya menggunakan presisi FP16. LaYA dilatih dengan world_size 1 GPU, micro-batch 4 × grad accum 16 (effective batch size 64), presisi bf16, encoder LR 2,5e-5, head LR 1e-4, max_len 512 (head 256), serta tercapai 421.293.830 parameter terverifikasi.

Ukuran memori model yang relevan pada evaluasi ini adalah LaYA sebesar 808,0 MiB, RoBERTa-large sebesar 1.359,0 MiB, DeBERTa-v3 sebesar 711,5 MiB, DistilRoBERTa sebesar 316,7 MiB, serta TF-IDF sebesar 8,8 MiB.

## 5. Hasil

### 5.1 Tabel Hasil

Tabel 1 menyajikan hasil pengukuran utama dalam penelitian ini.

| Model | Parameter (juta) | Macro-F1 Validasi | Macro-F1 Uji Eksternal (GTA VI) | Selisih (eksternal - validasi) |
|---|---|---|---|---|
| DeBERTa-v3-base | 184 | 0,931 | 0,933 | +0,002 |
| LaYA | 421 | 0,930 | 0,926 | -0,004 |
| RoBERTa-large | 355 | 0,931 | 0,925 | -0,006 |
| DistilRoBERTa | 82 | 0,912 | 0,922 | +0,010 |
| RoBERTa-base | 125 | 0,921 | 0,918 | -0,003 |
| DistilBERT | 66 | 0,904 | 0,907 | +0,003 |
| TF-IDF + Logistic Regression | - | 0,881 | 0,902 | +0,021 |

[^1]: Artefak lokal LaYA melaporkan Macro-F1 validasi gabungan 0,9332 (n=6.832), sedangkan 0,930 adalah nilai tabel perbandingan baseline; perbedaan 0,3 poin persentase tidak mengubah kesimpulan karena uji eksternal identik (0,926). Selain itu, validasi khusus pada data GTA V untuk LaYA mencatat 0,9592 (n=1.663).

### 5.2 Narasi Hasil

Hasil pada Tabel 1 menunjukkan bahwa DeBERTa-v3-base mencapai performa tertinggi pada uji eksternal, yaitu Macro-F1 0,933, sedangkan LaYA mencapai 0,926 dan RoBERTa-large mencapai 0,925. Pada validasi internal, DeBERTa-v3-base dan RoBERTa-large masing-masing mencapai 0,931, sementara LaYA hanya mencapai 0,930. DistilRoBERTa mencapai 0,922 pada uji eksternal dan 0,912 pada validasi.

Model baseline TF-IDF dengan regresi logistik mencapai Macro-F1 0,902 pada uji eksternal dan 0,881 pada validasi, sehingga termasuk model dengan performa kompetitif terhadap transformer. Ketiga model teratas pada uji eksternal, yaitu DeBERTa-v3-base (0,933), LaYA (0,926), dan RoBERTa-large (0,925), menunjukkan selisih yang kecil.

Peringkat performa pada validasi internal dan uji eksternal dapat dibandingkan langsung karena menggunakan data dan protokol yang sama. Kolom selisih (eksternal - validasi) menunjukkan perbedaan performa masing-masing model, mulai dari DeBERTa-v3-base sebesar +0,002, LaYA sebesar -0,004, RoBERTa-large sebesar -0,006, DistilRoBERTa sebesar +0,010, RoBERTa-base sebesar -0,003, DistilBERT sebesar +0,003, hingga TF-IDF sebesar +0,021. Nilai perbedaan ini menjadi dasar untuk menilai efisiensi dan konsistensi internal.

Perbandingan ukuran memori dan parameter menunjukkan bahwa kinerja model tidak selalu sejalan dengan jumlah parameter. LaYA dengan 421 juta parameter dan 808,0 MiB memiliki performa lebih rendah dari DeBERTa-v3-base dengan 184 juta parameter dan 711,5 MiB pada uji eksternal.

Peringkat performa pada validasi internal dan uji eksternal dapat dibandingkan langsung karena menggunakan data dan protokol yang sama. Berdasarkan nilai Macro-F1, DeBERTa-v3-base mencatatkan performa tertinggi pada uji eksternal, yaitu 0,933, diikuti LaYA dengan 0,926 dan RoBERTa-large dengan 0,925. DistilRoBERTa mencatatkan 0,922 pada uji eksternal dan 0,912 pada validasi, sementara TF-IDF mencatatkan 0,902 pada uji eksternal dan 0,881 pada validasi. Ketiga model teratas pada uji eksternal, yaitu DeBERTa-v3-base (0,933), LaYA (0,926), dan RoBERTa-large (0,925), menunjukkan selisih yang kecil.

Implikasi penelitian ini terhadap perancangan sistem analisis sentimen pada platform gim perlu dipertimbangkan. Sistem yang menggantikan atau menambahkan model keputusan besar harus menyeimbangkan performa, biaya komputasi, dan waktu respons. Hasil penelitian ini menjadi dasar untuk membuat keputusan teknis pada tahap pengembangan sistem. Selain itu, penelitian ini menegaskan perlunya evaluasi model secara langsung pada data eksternal, karena ekspektasi bahwa model besar akan lebih unggul tidak selalu berlaku pada setiap tugas. Dengan demikian, evaluasi model pada tugas ini menjadi penting sebelum pengembangan sistem diimplementasikan.

## 6. Diskusi

### 6.1 Diminishing Returns

Hasil penelitian ini menunjukkan adanya pola diminishing returns pada model dengan jumlah parameter di atas sekitar 180 juta. LaYA dengan 421 juta parameter serta RoBERTa-large dengan 355 juta parameter tidak mengungguli DeBERTa-v3-base dengan 184 juta parameter pada uji eksternal, dan hanya sedikit di atas DistilRoBERTa dengan 82 juta parameter. Temuan ini sejalan dengan kerangka scaling laws yang menyatakan bahwa peningkatan komputasi tidak selalu beriringan dengan peningkatan performa yang signifikan.

### 6.2 Ketahanan Lintas Platform

Ketahanan lintas platform pada penelitian ini juga menunjukkan hampir tanpa penurunan performa ketika model ditelusuri dari data Steam ke PlayStation Store. Selisih performa terbesar terjadi pada TF-IDF, yaitu sebesar +0,021, bukan terkecil. Seluruh model berubah dalam rentang −0,006 s.d. +0,021, sehingga tidak ada penurunan drastis pada lintas platform.

### 6.3 Sinyal Leksikal TF-IDF

Kekuatan baseline TF-IDF juga menjadi catatan penting. Meskipun TF-IDF hanya mencapai 0,902 pada uji eksternal, hasil ini menunjukkan bahwa sinyal leksikal eksplisit pada review gim, seperti frasa "bug", "boring", dan "masterpiece", dapat menjadi indikasi awal yang kuat. Temuan ini hanya merupakan indikasi, bukan bukti kausal, bahwa isyarat leksikal eksplisit memuat banyak sinyal sentimen pada domain ini.

### 6.4 Implikasi Efisiensi Praktis

Implikasi efisiensi praktis dari hasil ini adalah bahwa penggunaan model besar tidak otomatis memberikan peningkatan performa pada tugas ini. Model dengan ukuran lebih besar, seperti LaYA, cenderung memiliki performa yang hampir setara dengan model yang lebih kecil. Oleh karena itu, pemilihan model perlu didasarkan pada efisiensi komputasi, waktu inferensi, dan jumlah data yang tersedia.

Ruang lingkup penelitian ini mencakup dua platform digital gim, yaitu Steam dan PlayStation Store, serta dua tahap pengukuran, yaitu validasi internal dan uji eksternal. Kombinasi tersebut menjadi dasar pengembangan model pada tugas analisis sentimen gim.

## 7. Keterbatasan

Penelitian ini memiliki beberapa keterbatasan yang perlu dicatat. Uji eksternal hanya menggunakan 265 sampel sehingga estimasi interval kepercayaan 95% memiliki lebar sekitar ±3,2 poin persentase. Selisih 3 model teratas pada uji eksternal, yaitu 0,933, 0,926, dan 0,925, tidak signifikan secara statistik. Penelitian belum melakukan uji signifikansi berpasangan seperti McNemar atau bootstrap, serta belum melakukan variasi seed.

Selain itu, presisi training tidak seragam antar model, yaitu FP32 untuk DeBERTa-v3-base dan FP16 atau bf16 untuk model lainnya, sehingga presisi tersebut menjadi variabel perancu kecil dalam pengaturan pelatihan. Temuan juga menunjukkan bahwa 15 ulasan rating-3 pada uji GTA VI berlabel positif, dan pada subset rating ekstrem dengan n=250 nilai F1 LaYA mencatat 0,9833, menunjukkan adanya batas label yang ambigu.

Generalisasi penelitian ini hanya pada konteks analisis sentimen review gim dan generasi platform tertentu. Ruang lingkup generalisasi ini membatasi interpretasi hasil pada domain dan platform lain.

Simpulkanannya, penelitian ini memberikan kontribusi pada pengembangan sistem analisis sentimen gim lintas platform dengan mengevaluasi model keputusan besar dan transformer efisien pada satu protokol uji eksternal yang sama.

Hasil penelitian ini dapat menjadi dasar bagi pengembangan sistem analisis sentimen pada platform gim. Sistem tersebut dapat mempertimbangkan pemilihan model berdasarkan performa, efisiensi, dan adaptasi lintas platform. Temuan ini menjadi pertimbangan utama dalam perancangan sistem berbasis model pada tugas serupa.

## 8. Kesimpulan

DeBERTa-v3 dan DistilRoBERTa merupakan sweet spot pada efisiensi dan kinerja untuk tugas ini. LaYA bukan pilihan paling efisien untuk tugas analisis sentimen gim meskipun arsitektur keputusan yang digunakan merupakan yang terbesar.

## 9. Daftar Pustaka

- Blitzer, J., McDonald, R., & Pereira, F. (2007). Biographies, Bollywood, Boom-boxes and Blenders: Domain Adaptation for Sentiment Classification. Proceedings of the 45th Annual Meeting of the Association for Computational Linguistics, 2007.

- Convai Innovations. (Tanpa tahun). LaYA: decision model 421M berbasis ModernBERT-large. Model card Hugging Face. ModernBERT-large 395M plus decision head, total 421M. Diakses 6 Desember 2026. https://huggingface.co/convaiinnovations/laya

- DistilRoBERTa-base model card. Hugging Face. Model distilled RoBERTa-base, 6 layer, 82M parameter. Diakses 6 Desember 2026. https://huggingface.co/distilbert/distilroberta-base

- He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543.

- Hoffmann, J., dkk. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556. (Chinchilla).

- Hu, E. J., dkk. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.

- Kaplan, J., dkk. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361.

- Liu, Y., dkk. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.

- Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

- Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management, 24(5), 513–523. DOI: 10.1016/0306-4573(88)90021-0.

- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.

- Warner, B., dkk. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference. arXiv:2412.13663. (ModernBERT).
