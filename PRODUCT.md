# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

No-build static HTML/CSS/JS frontend served by a small FastAPI backend; new Python virtualenv (`--system-site-packages` to reuse the system torch). Localhost-only. Confirmed with the user 2027-01-01; not delegated.

## Users

One primary user: the author of the TinyTale project (this machine), drafting and refining fiction with their own fine-tuned language model. Not a multi-tenant SaaS; not for general audiences yet.

## Product Purpose

**iniesta** is a local story-writing studio for the TinyTale checkpoints in this repository. The same engine is also exposed as an interactive terminal app (`iniesta/cli.py`). It loads `best.pt` once, keeps the model warm in memory, and lets the author weave stories through a streaming web interface — or directly through the CLI — with direct control over decoding. Success = opening the page (or terminal), typing a spark of a prompt, and watching a story stream in, then reshaping it with one tap (continue, or re-roll with different dials) without leaving the keyboard much.

## Positioning

Not an API wrapper around a hosted LLM. iniesta runs the author's own ~129M-parameter BPE GPT (24 layers, 640 embd, vocab 8192, block 512) fully offline on this machine's CPU, with the exact checkpoint, tokenizer, and sampling code from this repository. No network, no keys, no tokens leaving the machine.

## Operating Context

- Runs on the author's Linux box (8 CPU cores, ~6 GB RAM, no GPU visible to torch; `torch 2.15.0+cpu`).
- CPU inference only; generation is the bottleneck, so the studio is built around one warm model instance and KV-cached decoding.
- Checkpoints: repo-root `best.pt` (~516 MB, current 50k-step run, best validation 3.3106) preferred; `model.pt` is an optional resume-state alternative and currently absent.
- The training-side environment (Kaggle) is separate; this web environment must not disturb it.
- Invocation:
  - web: `iniesta/run.sh`, then a browser tab on a localhost port.
  - CLI: `./cli.py` (or `python3 cli.py`) from `iniesta/`.

## Capabilities and Constraints

- Capabilities (confirmed): streaming token-by-token output over SSE; decoding dials (temperature, top_k, top_p, repetition penalty, seed); one-tap presets (Focused / Balanced / Dreamy / Chaotic / Greedy); continue-the-tale (append a continuation to the current draft); checkpoint switcher (best.pt / model.pt); model stays resident between generations.
- Capabilities (deliberately excluded, user unchecked): history list, export/download, copy-to-clipboard button.
- Technical constraints: single generation at a time (queue rejects concurrent requests); CPU-only speed (~a few to a couple dozen tokens/sec depending on machine load); RAM budget ~3 GB available, so at most one 500+ MB model resident at a time; `model.pt` carries optimizer state and loads slower.
- Explicitly undecided: none material. Fonts/illustrations/assets to be authored in-repo.

## Brand Commitments

- Name: **iniesta** (user's choice; lowercase wordmark).
- Visual direction is user-pinned: **storybook whimsy** — playful illustrated children's-book style: brighter colors, rounded shapes, hand-drawn ornaments. The user pinned this explicitly; it outranks any roll or default.
- Personality: warm, playful, a little magical, but the *controls* stay precise and legible — it is a writing tool first, a storybook second.

## Evidence on Hand

- Real: the two checkpoints, `tokenizer/vocab_bpe.json` + `tokenizer/tokenizer.json`, `config.py`, `generate.py` (blocked-token ids, clean-ending trim), `model/transformer.py` (TaleWizard/GPT with KV cache). All on this machine; the app must reuse them rather than re-implement.
- Absent: no logo, no illustrator assets, no sample-story corpus endorsed for the UI. Any in-UI sample text is authored synthetic content, labelled as such where a visitor could mistake it for real.
- No fabricated benchmarks or claims; tokens/sec shown live must be measured, not invented.

## Product Principles

1. The author's model, the author's rules — every decoding decision is visible and adjustable, never hidden behind "magic".
2. Local and honest — offline inference, real measured stats, no fake progress.
3. Delight is load-bearing — the whimsy is real, not a skin over a form; but whimsy never obscures the draft.
4. One warm engine, zero ceremony — open the page and write; the model is already awake.
5. The story is the artifact — the manuscript gets the space, the dials serve it.

## Accessibility & Inclusion

- Full keyboard operability for prompt, dials, presets, weave/stop/continue; visible focus states.
- `prefers-reduced-motion` respected for all animation.
- Text contrast targets WCAG AA for body text on its ground; ornamental SVG is decorative (`aria-hidden`).
- Live token streaming announced politely (`aria-live="polite"` on the manuscript region) without spamming every token.
