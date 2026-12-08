# LaYA untuk Analisis Sentimen Ulasan Gim Lintas Platform

Implementasi **LaYA** — model keputusan non-autoregresif yang dibangun di atas encoder **ModernBERT-large** (394,8 jt parameter) dan sebuah *decision head* 2 lapis (26,5 jt parameter) — untuk klasifikasi sentimen ulasan gim. LaYA menerima teks ulasan dan pertanyaan bertipe, lalu mengembalikan label beserta probabilitas dalam **satu lintasan maju**, tanpa decoder dan tanpa generasi token.

LaYA diuji terhadap enam pembanding pada protokol uji eksternal yang sama: DeBERTa-v3, RoBERTa-large, RoBERTa-base, DistilRoBERTa, DistilBERT, dan TF-IDF + regresi logistik. Data uji berisi 7.079 ulasan dari 13 judul gim yang tidak dipakai saat pelatihan.

## Hasil utama

Rata-rata 13 gim (Macro-F1), waktu prediksi per ulasan (7.097 teks, 2×GPU T4), dan ukuran model:

| Model | Macro-F1 | Waktu (ms/ulasan) | Param (jt) | Ukuran (MB) |
|---|---|---|---|---|
| RoBERTa-large | 0,9376 | 24,55 | 355,4 | 1.359,0 |
| DeBERTa-v3 | 0,9369 | 11,96 | 184,4 | 711,5 |
| LaYA | 0,9282 | 32,80 † | 421,3 | 842,6 |
| RoBERTa-base | 0,9246 | 8,31 | 124,6 | 478,9 |
| DistilRoBERTa | 0,9134 | 4,44 | 82,1 | 316,7 |
| DistilBERT | 0,8986 | 4,73 | 67,0 | 256,1 |
| TF-IDF + LR | 0,8621 | 1,08 | — | 8,8 |

† Angka p50 yang dilaporkan pengembang LaYA pada satu T4, bukan hasil pengukuran pipeline ini, sehingga tidak sebanding langsung dengan baris lain.

Uji Friedman: χ² = 58,07; p < 0,001; Kendall's W = 0,744. LaYA vs RoBERTa-large setelah koreksi Holm: p = 0,074. *Bootstrap* DeBERTa-v3 − LaYA: +0,009 [+0,002; +0,016], P = 0,992.

Kesimpulan: hipotesis bahwa model keputusan *System One* unggul pada akurasi **tidak didukung**; LaYA berada di peringkat ketiga dan mencatat rasio Macro-F1 per 100 juta parameter terendah (0,220).

## Struktur repositori

```
.
├── IEEE_Conference_Template/          # laporan akhir (LaTeX + PDF, 11 hlm) + figur
├── Sakarya_..._Template/              # versi makalah jurnal (LaTeX)
├── baseline/                          # skrip, metrik, prediksi, plot 5 model baseline
│   ├── metrics/                       # metrics_*.json (macro_f1, waktu, ukuran)
│   ├── predictions/                   # CSV prediksi per model
│   └── plots/
├── laya/                              # keluaran LaYA: metrik, prediksi, split data
├── multi_game_evaluation_ketiga/      # evaluasi 7 model × 13 gim (sumber Tabel VIII)
│   └── multi_game_evaluation/
│       ├── metrics/macro_f1_pivot.csv
│       └── predictions/*.csv          # 112 berkas: {model}_{gim}.csv
├── multi_game_evaluation_pertama/     # iterasi evaluasi sebelumnya
├── multi_game_evaluation_kedua/
├── *.ipynb                            # notebook EDA, baseline, LaYA, evaluasi
└── draf_makalah_v2.md                 # draf naskah
```

## Cara menjalankan

```bash
pip install transformers torch scikit-learn joblib tqdm
```

1. Unduh ulasan Steam lewat Steam API (`language=english`, `purchase_type=all`, `day_range=365`) dan PlayStation Store lewat `UserReviewsService/GetAppReviews`.
2. Jalankan notebook `baseline_sentiment_models.ipynb` untuk melatih lima baseline, lalu `gta_laya_cross_game_sentiment.ipynb` untuk LaYA.
3. Jalankan `multi_game_evaluation_colab.ipynb` untuk inferensi 7 model × 13 gim, metrik, pivot, dan visualisasi.

Pada Colab pilih runtime T4 dan aktifkan internet; pada Kaggle unggah data sebagai input.

## Bobot model

Bobot tidak disimpan di Git karena satu berkas `model.safetensors` mencapai 1,4 GB (batas GitHub 100 MB/berkas). Semua bobot tersedia di Hugging Face Hub:

**https://huggingface.co/keinan21/laya-game-sentiment-weights** — 30 berkas, 4,13 GB: `deberta_v3`, `roberta_large`, `roberta_base`, `distilroberta`, `distilbert`, `tfidf`, dan `laya_combined_v1`.

```bash
# satu model saja
hf download keinan21/laya-game-sentiment-weights --include "deberta_v3/*" --local-dir baseline/models
# semuanya (~4,1 GB)
hf download keinan21/laya-game-sentiment-weights --local-dir hf_weights
```

Letakkan hasil unduhan di `baseline/models/<nama>/` (dan `laya/sentiment_laya_outputs/model/laya_combined_v1/`) agar notebook dan skrip evaluasi bisa langsung dijalankan. `checkpoint_latest/` tidak diunggah karena duplikat dari `model.safetensors`. Kartu model lengkap ada di [`docs/hf_model_card.md`](docs/hf_model_card.md).

## Penyimpangan yang dicatat

- Pembagian data efektif 81,5 / 9,1 / 9,4 (bukan tepat 80/10/10) karena memakai uji eksternal 13 gim.
- Pelatihan dua epoch, bukan 50–100 epoch; riwayat *loss* per epoch tidak tersimpan sehingga kurva loss tidak dapat digambar.
- Waktu latih LaYA tidak tercatat; waktu prediksi LaYA diambil dari laporan pengembang.

## Sitasi

```bibtex
@misc{sintara2026laya,
  title  = {LaYA untuk Analisis Sentimen Ulasan Gim Lintas Platform},
  author = {Sintara, Muhammad Yusuf and Nagari, Rakyan Bhumi and Asmara, Radhitya Kurnia and Ramdhani, Ravly Bonus and Prasya, Hesya Albi},
  year   = {2026},
  note   = {Departemen Teknik Komputer, Universitas Diponegoro}
}
```

Arsitektur LaYA mengacu pada: M. Nandakishor and M. Anjali, "From Laya to Vega: Open non-autoregressive decision models with calibrated probabilities," Preprints, 2026, doi: 10.20944/preprints202611.0781.v1.
