---
language:
  - en
tags:
  - sentiment-analysis
  - game-reviews
  - laya
  - modernbert
  - deberta
  - roberta
  - distilbert
  - tf-idf
---

# Bobot model — LaYA untuk analisis sentimen ulasan gim

Repositori bobot pendamping untuk kode, laporan, dan artefak evaluasi di
**https://github.com/keinan21/laya-game-sentiment**.

Berisi tujuh model yang dilatih untuk klasifikasi sentimen biner (positif/negatif)
pada ulasan gim berbahasa Inggris, lalu diuji pada 13 judul gim yang tidak dipakai
saat pelatihan (7.079 ulasan).

## Isi repositori

| Folder | Model | Param (jt) | Ukuran | Macro-F1 rata-rata 13 gim |
|---|---|---|---|---|
| `laya_combined_v1/` | LaYA (ModernBERT-large + decision head) | 421,3 | 842 MB | 0,9282 |
| `deberta_v3/` | DeBERTa-v3-base | 184,4 | 712 MB | 0,9369 |
| `roberta_large/` | RoBERTa-large | 355,4 | 1,36 GB | 0,9376 |
| `roberta_base/` | RoBERTa-base | 124,6 | 479 MB | 0,9246 |
| `distilroberta/` | DistilRoBERTa-base | 82,1 | 317 MB | 0,9134 |
| `distilbert/` | DistilBERT-base | 67,0 | 257 MB | 0,8986 |
| `tfidf/tfidf_logreg.joblib` | TF-IDF + regresi logistik | — | 8,8 MB | 0,8621 |

Waktu prediksi terukur (7.097 teks, 2×T4): TF-IDF 1,08 ms/ulasan, DistilRoBERTa 4,44,
DistilBERT 4,73, RoBERTa-base 8,31, DeBERTa-v3 11,96, RoBERTa-large 24,55.
LaYA 32,80 ms/pertanyaan adalah angka p50 yang dilaporkan pengembang pada satu T4,
bukan hasil pengukuran pipeline ini.

## Pemakaian — model Hugging Face

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

path = "keinan21/laya-game-sentiment-weights"
tok = AutoTokenizer.from_pretrained(f"{path}/deberta_v3")
model = AutoModelForSequenceClassification.from_pretrained(f"{path}/deberta_v3")
model.eval()

batch = ["Best gameplay with the absolute worst storyline."]
enc = tok(batch, truncation=True, max_length=256, padding=True, return_tensors="pt")
with torch.no_grad():
    prob = torch.softmax(model(**enc).logits.float(), -1)
print(prob.argmax(-1), prob.max(-1).values)
```

Label mengikuti `config.json` tiap model (`id2label`): 0 = negatif, 1 = positif.

Untuk mengunduh satu folder saja:

```bash
hf download keinan21/laya-game-sentiment-weights --include "deberta_v3/*" --local-dir models
```

## Pemakaian — LaYA

Folder `laya_combined_v1/` adalah artefak runtime LaYA (encoder, `questions.json`,
`rl_agent_config.json`, tokenizer, `train_report.json`), bukan checkpoint
`transformers` biasa. Muat dengan paket `laya`:

```python
import laya
agent = laya.Agent("laya_combined_v1", vegaml=False)
q = {"sentiment": {"type": "choice",
      "instructions": "Classify the sentiment of this review.",
      "criteria": ["positive", "negative"]}}
print(agent.predict("Garbage. It crashes every ten minutes.", q)["answers"]["sentiment"])
```

`checkpoint_latest/` sengaja tidak diunggah karena duplikat dari `model.safetensors`.

## Pelatihan

- Data latih: 61.482 ulasan Steam 2025 + validasi 6.832; uji eksternal 7.079 ulasan
  dari 13 gim (Steam API dan PlayStation Store).
- Transformer: 2 epoch, `learning_rate` 2×10⁻⁵ (encoder LaYA 2,5×10⁻⁵), `batch_size` 64,
  panjang maksimum 256 token untuk baseline dan 512 untuk LaYA.
- DeBERTa-v3 memakai FP32; model lain FP16 dengan `micro-batch` 4 dan akumulasi gradien 16.
- TF-IDF: `TfidfVectorizer` + `LogisticRegression` (scikit-learn).
- Riwayat loss per epoch tidak tersimpan, sehingga kurva loss tidak tersedia.

## Catatan

Bobot dilatih untuk penelitian tugas kuliah, bukan untuk produksi. Label berasal dari
rekomendasi platform (Steam/PS Store), bukan anotasi ahli, sehingga terdapat derau label
positif. Lihat laporan di repositori GitHub untuk analisis lengkap, uji Friedman,
koreksi Holm, dan *bootstrap*.
