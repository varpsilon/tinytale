# inkwell — the little engine of tales

A local, fully-offline writing room for the TinyTale checkpoints in this
repository. Type a spark, tune the dials, and inkwell weaves a story with
**your own** ~129M-parameter BPE GPT — token by token, straight into the page.

No network, no API keys, no cloud. The model never leaves this machine.

## Run it

```bash
./run.sh            # creates .venv on first run, serves http://127.0.0.1:8020/
```

`OPEN=0 ./run.sh` to skip auto-opening the browser. `PORT=9000 ./run.sh` to change port.

Requires: `python3` with `venv`, and the repo's torch/tokenizers (already on this
machine). First boot preloads `best.pt` from `INKWELL_CHECKPOINT_DIR` if set,
otherwise the repo root. The status pill in the ribbon shows when the ink is awake.

## inkwell, briefly

- **The Spark** — your prompt. Three of fourteen built-in spark chips sit in the
  empty page; the die button rolls a fresh one. `⌘/Ctrl + Enter` weaves.
- **The Mood** — one-tap decoding presets: Focused / Balanced / Dreamy / Chaotic / Greedy.
- **Choose the Ink** — `best.pt` (validation-selected current checkpoint). `model.pt` is an
  optional resume state and is currently absent; when present it carries optimizer baggage
  and wakes slower. Only one model is kept resident at a time; switching evicts the other. To force a
  checkpoint directory, set `INKWELL_CHECKPOINT_DIR=/path/to/dir`.
- **The Dials** — temperature, top-K, top-P, repetition guard, tale length, seed
  (+ shuffle), a *Tidy ending* vow (never stop mid-word/mid-sentence), and an
  optional *halt phrase* that makes the quill stop before the phrase appears.
- **Streaming** — tokens stream over SSE as they are sampled; throughput and
  elapsed time are measured live, never invented.
- **Continue the tale** — dips the quill back into the current draft and keeps
  weaving from where it ends. **Another take** re-weaves the same spark with a
  fresh seed.

## How it works

`server/engine.py` wraps the exact model code the trainer used
(`model/transformer.py`, KV-cached, block-512 re-anchoring), the same tokenizer
(`tokenizer/vocab_bpe.json`), the same blocked-token list and clean-ending trim
(`generate.py`). Generation runs in one thread under one lock — a second
concurrent request gets a polite 409 instead of a frozen machine.

API: `GET /api/status` · `POST /api/generate` (SSE) · `POST /api/cancel` · `POST /api/wake`

## Going to the internet

By default inkwell binds `127.0.0.1`. To serve it publicly put it behind a
TLS proxy (Caddy/nginx+basic auth) or run the Docker image and set
`INKWELL_API_TOKEN` / `INKWELL_ALLOWED_HOSTS` — headers, per-IP rate limits,
`/healthz`, and an optional bearer gate ship in `server/main.py`. The UI
accepts the token once as `?token=…`. Full playbook: `../docs/DEPLOY.md`.

## House rules

- One tale at a time. CPU inference has exactly one quill.
- Deterministic: same spark + same dials + same seed ⇒ the same tale.
- Everything you see is real: the loss, the step, the speed. No fabricated chrome.

## Legacy (archived 40k-step Kaggle) checkpoints

Those checkpoints do not match the repo-root tokenizer — they need the
archived one (sha256 `db4ddb…ac52fe`, the pair copied from the Kaggle session
2027-01-01; preserved in git history under `inkwell/vendor/tokenizer/`).
Point the engine at it and they load as before:

    INKWELL_TOKENIZER_DIR=/path/to/archived/tokenizer ../inkwell/run.sh
