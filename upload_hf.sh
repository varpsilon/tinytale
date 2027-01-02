#!/usr/bin/env bash
# Publish tinytale v1 to the Hugging Face Hub.
# Prerequisites (one time, interactive):
#   hf auth login          # paste a token from https://huggingface.co/settings/tokens
# Then simply:
#   ./upload_hf.sh                 # public repo varpsilon/tinytale
#   ./upload_hf.sh myname/mymodel  # somewhere else (namespaces you own)
set -euo pipefail
cd "$(dirname "$0")"

REPO_ID="${1:-varepsilon/tinytale}"

echo "· repo: $REPO_ID (model, public unless it exists)"
hf repos create "$REPO_ID" --type model --public --exist-ok

# stage the exact payload; MODEL_CARD.md becomes the Hub README
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/tokenizer"
cp best.pt best.meta.json "$STAGE/"
cp tokenizer/vocab_bpe.json tokenizer/tokenizer.json "$STAGE/tokenizer/"
cp MODEL_CARD.md "$STAGE/README.md"

echo "· uploading $(du -h "$STAGE" | cut -f1) …"
hf upload "$REPO_ID" "$STAGE" . --commit-message "tinytale v1: step 49750, val 3.3106"

echo "· done — https://huggingface.co/$REPO_ID"
echo "  remember: no v1.0.0 tag was created; tag when you are ready"
