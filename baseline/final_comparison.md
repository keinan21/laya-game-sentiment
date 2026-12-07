| Model | Params (M) | Val Macro-F1 | GTA6 Macro-F1 | GTA6 Acc | Δ GTA6 vs LaYA (pp) | Train (min) | Size (MiB) | Eff. Batch | Notes |
|---|---|---|---|---|---|---|---|---|---|
| LaYA (ModernBERT-large + head) | 421 | 0.9300 | 0.9257 | 0.9283 | +0.00 | 204.00 | 808.0 | 64 | Referensi LaYA; max_len=512; 400 baris kalibrasi dipisah dari train |
| RoBERTa-large | 355 | 0.9310 | 0.9254 | 0.9283 | -0.03 | 83.89 | 1359.0 | 64 | max_len=256; 2 epoch; fp16; size-matched comparator (355M vs 421M) |
| RoBERTa-base | 125 | 0.9211 | 0.9181 | 0.9208 | -0.76 | 21.33 | 478.9 | 64 | max_len=256; 2 epoch; fp16 |
| DeBERTa-v3-base | 86 | 0.9315 | 0.9331 | 0.9358 | +0.74 | 81.06 | 711.5 | 64 | max_len=256; 2 epoch; fp16 |
| DistilRoBERTa | 82 | 0.9118 | 0.9216 | 0.9245 | -0.41 | 11.51 | 316.7 | 64 | max_len=256; 2 epoch; fp16 |
| DistilBERT | 66 | 0.9037 | 0.9067 | 0.9094 | -1.90 | 10.45 | 256.1 | 64 | max_len=256; 2 epoch; fp16 |
| TF-IDF + LogReg | — | 0.8811 | 0.9016 | 0.9057 | -2.41 | 1.08 | 8.8 | — | Word+char TF-IDF; C=1.0; tanpa tuning validation |
