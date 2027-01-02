"""TinyTale eval harness (v1 baseline).

Runs a fixed prompt suite against a checkpoint and reports generation-side
quality metrics that a bare validation loss cannot see.

Design (deliberately tiny, CPU-friendly):
  - 24 fixed story sparks, varied in genre (animal, magic, adventure, school,
    friendship, courage).
  - Two decoding profiles:
      greedy  — argmax decoding, one run per prompt (seed-irrelevant)
      sampled — temperature 0.8 / top_k 40 / top_p 0.95 / rep-penalty 1.1,
                one run per seed (default 3 seeds)
  - Metrics per sample (measured on the *generated* continuation only):
      looped        any word-level 5-gram appears >= LOOP_NGRAM_MIN times
      distinct-n    len(set(n-grams)) / len(n-grams), n = 1, 2, 3
      tidy_end      raw decode ends with sentence-final punctuation
                    (. ! ?, optionally followed by closing quotes/brackets)
      finish_reason "eos" or "length" (no EOS within budget)
  - Aggregates (per profile and overall): loop_rate, distinct_1..3 (mean),
    tidy_end_rate, eos_finish_rate, mean_new_tokens, mean_words.

The JSON report embeds every sample (including raw + trimmed text) so the
baseline can be audited by hand. Freeze the result as eval/v1_baseline.json:

    python3 eval.py --checkpoint best.pt --out eval/v1_baseline.json

Re-running overwrites the given file; do not overwrite the frozen baseline
unless you intend to re-baseline.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch

import config
from generate import (
    blocked_generation_ids,
    find_checkpoint,
    load_matching_tokenizer,
    torch_load,
    trim_clean_end,
)
from model.transformer import GPT

LOOP_NGRAM_N = 5
LOOP_NGRAM_MIN = 3
TIDY_END_RE = re.compile(r'[.!?]["\'”’)\]]*\s*$')

PROMPTS = [
    "Once upon a time",
    "A little fox found a lost lamb",
    "The old lighthouse keeper found a strange key",
    "Mara opened the door to the attic and gasped",
    "A young knight set out to find the stolen crown",
    "The clock in the school tower stopped at midnight",
    "Grandmother's garden had a gate nobody ever opened",
    "Pip the penguin dreamed of the warm sea",
    "A tiny robot woke up in an abandoned house",
    "The baker's cat knew where the missing pies went",
    "Two friends built a raft to reach the island",
    "The dragon was not the monster the village expected",
    "A girl found a letter with her own name on it",
    "The librarian knew every secret in the oldest book",
    "Noah's uncle left him a map and a riddle",
    "The rain never stopped in the town of Greywater",
    "A princess ran away to join the circus",
    "The lighthouse blinked a message nobody could read",
    "Sam's shadow started moving on its own",
    "The last dragon egg hatched in a bakery",
    "A boy traded his kite for a mysterious marble",
    "The forest swallowed the path to the castle whole",
    "Aunt Violet told a bedtime story that came true",
    "The old treehouse appeared to be inhabited",
]

PROFILES = {
    "greedy": {
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "no_repeat_ngram_size": 0,
        "seeds": [None],
    },
    "sampled": {
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "repetition_penalty": 1.1,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "no_repeat_ngram_size": 0,
        "seeds": [42, 1337, 2024],
    },
}


def ngrams(words, n):
    return list(zip(*(words[i:] for i in range(n))))


def distinct_n(words, n):
    grams = ngrams(words, n)
    return len(set(grams)) / len(grams) if grams else 0.0


def is_looped(words, n=LOOP_NGRAM_N, threshold=LOOP_NGRAM_MIN):
    grams = ngrams(words, n)
    if not grams:
        return False
    return Counter(grams).most_common(1)[0][1] >= threshold


def tidy_end(text):
    return bool(TIDY_END_RE.search(text.rstrip()))


def load_model(checkpoint, device):
    state = torch_load(checkpoint, device)
    if isinstance(state, dict) and "model" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["state_dict"]
    else:
        cfg = {}
        tok_meta = None
        weights = state
    if not isinstance(weights, dict):
        raise ValueError(f"Unrecognized checkpoint weights in {checkpoint}")
    for prefix in ("module.", "_orig_mod."):
        if weights and all(k.startswith(prefix) for k in weights):
            weights = {k[len(prefix):]: v for k, v in weights.items()}
            break

    if cfg:
        embedding_dim = cfg.get("n_embd", config.N_EMBD)
        n_layer = cfg.get("n_layer", config.N_LAYER)
        vocab_size = cfg.get("vocab_size", int(weights["word_pot.weight"].shape[0]))
        block_size = cfg.get("block_size", config.BLOCK_SIZE)
        n_head = cfg.get("n_head", config.N_HEAD)
        dropout = cfg.get("dropout", config.DROPOUT)
    else:
        embedding_dim = int(weights["word_pot.weight"].shape[1])
        vocab_size = int(weights["word_pot.weight"].shape[0])
        block_size = int(weights["spot_pot.weight"].shape[0])
        layer_ids = {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
        n_layer = max(layer_ids) + 1 if layer_ids else config.N_LAYER
        n_head = embedding_dim // 64 if embedding_dim % 64 == 0 else config.N_HEAD
        dropout = config.DROPOUT

    tok = load_matching_tokenizer(vocab_size, tok_meta)
    if len(tok) != vocab_size:
        raise ValueError(
            f"Tokenizer vocab size ({len(tok)}) does not match checkpoint ({vocab_size})."
        )
    model = GPT(vocab_size, block_size, embedding_dim, n_head, n_layer, dropout).to(device)
    model.load_state_dict(weights)
    model.eval()
    step = state.get("step") if isinstance(state, dict) else None
    val_loss = (
        state.get("val_loss") or state.get("best_val")
        if isinstance(state, dict)
        else None
    )
    return model, tok, step, val_loss


def generate_sample(model, tok, prompt, profile, seed, max_new_tokens, device):
    ids = tok.encode(prompt)
    if not ids:
        raise ValueError("Prompt encoded to zero tokens.")
    if seed is not None:
        torch.manual_seed(seed)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens,
            temperature=profile["temperature"],
            top_k=profile["top_k"],
            top_p=profile["top_p"],
            repetition_penalty=profile["repetition_penalty"],
            eos_id=tok.eos_id,
            blocked_ids=blocked_generation_ids(tok),
            stream=None,
            frequency_penalty=profile["frequency_penalty"],
            presence_penalty=profile["presence_penalty"],
            no_repeat_ngram_size=profile["no_repeat_ngram_size"],
        )
    elapsed = time.perf_counter() - t0
    all_ids = out[0].tolist()
    finish = "eos" if all_ids and all_ids[-1] == tok.eos_id else "length"
    body_ids = [i for i in all_ids if i != tok.eos_id]
    new_tokens = len(body_ids) - len(ids)
    full_text = tok.decode(body_ids)
    prompt_text = tok.decode(ids)
    trimmed = trim_clean_end(prompt_text, full_text, eos_token=tok.eos_token)
    gen_text = full_text[len(prompt_text):] if full_text.startswith(prompt_text) else full_text
    words = gen_text.split()
    return {
        "finish_reason": finish,
        "new_tokens": new_tokens,
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": round(new_tokens / elapsed, 1) if elapsed > 0 else 0.0,
        "word_count": len(words),
        "distinct_1": round(distinct_n(words, 1), 4),
        "distinct_2": round(distinct_n(words, 2), 4),
        "distinct_3": round(distinct_n(words, 3), 4),
        "looped": is_looped(words),
        "tidy_end": tidy_end(gen_text),
        "text": trimmed,
    }


def aggregate(samples):
    def rate(key):
        return sum(1 for s in samples if s[key]) / len(samples) if samples else 0.0

    def mean(key):
        return sum(s[key] for s in samples) / len(samples) if samples else 0.0

    return {
        "n": len(samples),
        "eos_finish_rate": (
            round(
                sum(1 for s in samples if s["finish_reason"] == "eos") / len(samples),
                4,
            )
            if samples
            else 0.0
        ),
        "loop_rate": round(rate("looped"), 4),
        "tidy_end_rate": round(rate("tidy_end"), 4),
        "distinct_1": round(mean("distinct_1"), 4),
        "distinct_2": round(mean("distinct_2"), 4),
        "distinct_3": round(mean("distinct_3"), 4),
        "mean_new_tokens": round(mean("new_tokens"), 1),
        "mean_words": round(mean("word_count"), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", metavar="PATH",
                        help="checkpoint to evaluate (default: auto-discovery like generate.py)")
    parser.add_argument("--out", metavar="PATH", required=True,
                        help="write the JSON report here")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N prompts (smoke test)")
    parser.add_argument("--profiles", default=",".join(PROFILES),
                        help="comma-separated subset of: greedy, sampled")
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        if not checkpoint.exists():
            parser.error(f"No checkpoint at {checkpoint}")
    else:
        checkpoint = find_checkpoint()

    wanted = [p.strip() for p in args.profiles.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in PROFILES]
    if unknown:
        parser.error(f"unknown profiles: {unknown} (choose from {list(PROFILES)})")

    print(f"[eval] loading {checkpoint} on {device} ...", file=sys.stderr)
    model, tok, step, val_loss = load_model(checkpoint, device)

    prompts = PROMPTS if args.limit is None else PROMPTS[: args.limit]
    samples = []
    for prompt in prompts:
        for profile_name in wanted:
            profile = PROFILES[profile_name]
            for seed in profile["seeds"]:
                tag = f"{profile_name} seed={seed}" if seed is not None else profile_name
                print(f"[eval] {tag} :: {prompt[:48]!r} ...", file=sys.stderr, flush=True)
                t0 = time.perf_counter()
                sample = generate_sample(
                    model, tok, prompt, profile, seed, args.max_new_tokens, device
                )
                sample.update(
                    {
                        "prompt": prompt,
                        "profile": profile_name,
                        "seed": seed,
                    }
                )
                samples.append(sample)
                print(
                    f"[eval]   -> finish={sample['finish_reason']} "
                    f"new_tokens={sample['new_tokens']} "
                    f"looped={sample['looped']} tidy_end={sample['tidy_end']} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    file=sys.stderr,
                )

    by_profile = {}
    for name in wanted:
        by_profile[name] = aggregate([s for s in samples if s["profile"] == name])
    report = {
        "schema": "tinytale-eval/1",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint),
        "step": step,
        "val_loss": val_loss,
        "device": device,
        "torch": torch.__version__,
        "config": {
            "max_new_tokens": args.max_new_tokens,
            "loop_ngram": LOOP_NGRAM_N,
            "loop_ngram_min": LOOP_NGRAM_MIN,
            "profiles": {
                name: {k: v for k, v in PROFILES[name].items() if k != "seeds"}
                | {"seeds": [s if s is not None else 0 for s in PROFILES[name]["seeds"]]}
                for name in wanted
            },
        },
        "prompts": prompts,
        "samples": samples,
        "summary": {"profiles": by_profile, "overall": aggregate(samples)},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out_path}", file=sys.stderr)
    for name, agg in report["summary"]["profiles"].items():
        print(f"[eval] {name}: {agg}", file=sys.stderr)
    print(f"[eval] overall: {report['summary']['overall']}", file=sys.stderr)


if __name__ == "__main__":
    main()
