# Vendored tokenizer for archived TinyTale checkpoints

This directory is intentionally kept only for the old archived run:

- `kaggle_snapshot/tinytale/checkpoints_bpe/best.pt` (step 8500, val_loss 3.602)
- `kaggle_snapshot/tinytale/checkpoints_bpe/model.pt` (step 40000, val_loss 3.602)

Source of truth for the training-time tokenizer matching those archived checkpoints:

- `kaggle_snapshot/tinytale/tokenizer/tokenizer.json`  (copied 2027-01-01)
- `kaggle_snapshot/tinytale/tokenizer/vocab_bpe.json`

Signature (sha256 of vocab_bpe.json || tokenizer.json, as computed by
`generate.tokenizer_signature`):

    db4ddb3bb644bb69f8b7eb7d318b46b7eaae247cf179c636a0de3adb31ac52fe

The current repo-root `best.pt` (50k-step run, best validation 3.3106) instead
records:

    390837abe08859a678a22ed5bd8974bc8f5d955843919d13858b8703b650f53d

which matches the repo-root `tokenizer/vocab_bpe.json` + `tokenizer/tokenizer.json`.
`iniesta` candidate order is: `$INIESTA_TOKENIZER_DIR`, vendored dir, repo-root
tokenizer/. The vendored copy will not match the current checkpoint; the repo-root
copy will. To serve the archived checkpoints, set:

    INIESTA_TOKENIZER_DIR=/path/to/iniesta/vendor/tokenizer
