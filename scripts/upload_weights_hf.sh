#!/usr/bin/env bash
# Unggah bobot model ke Hugging Face Hub.
# Prasyarat: sudah `hf auth login` dengan token ber-scope write.
set -euo pipefail
# Pakai: bash scripts/upload_weights_hf.sh  (butuh `hf auth login` ber-scope write)

HF_BIN="${HF_BIN:-$(command -v hf || echo /tmp/opencode/hfenv/bin/hf)}"
ROOT="/home/yusuf/kuliah/semester 3/ai/nlp"
REPO_NAME="laya-game-sentiment-weights"

USER_NAME=$("$HF_BIN" auth whoami 2>/dev/null | sed -n 's/^user=//p' | head -1)
if [ -z "${USER_NAME:-}" ]; then
  USER_NAME=$("$HF_BIN" auth whoami 2>/dev/null | head -1 | sed 's/.*[=:] *//')
fi
if [ -z "${USER_NAME:-}" ]; then
  echo "Gagal membaca username HF. Jalankan: hf auth login" >&2
  exit 1
fi
REPO="$USER_NAME/$REPO_NAME"
echo "== target: $REPO"

# kartu model
CARD="$ROOT/docs/hf_model_card.md"
if [ -f "$CARD" ]; then
  "$HF_BIN" upload "$REPO" "$CARD" README.md --repo-type model \
    --commit-message "docs: kartu model"
fi

# baseline transformers
for d in deberta_v3 roberta_large roberta_base distilroberta distilbert tfidf; do
  echo "== upload $d"
  "$HF_BIN" upload "$REPO" "$ROOT/baseline/models/$d" "$d" --repo-type model \
    --commit-message "feat: bobot $d"
done

# LaYA (lewati checkpoint_latest yang duplikat)
echo "== upload laya_combined_v1"
"$HF_BIN" upload "$REPO" "$ROOT/laya/sentiment_laya_outputs/model/laya_combined_v1" "laya_combined_v1" \
  --repo-type model --exclude "checkpoint_latest/**" \
  --commit-message "feat: bobot LaYA"

echo "== selesai: https://huggingface.co/$REPO"
