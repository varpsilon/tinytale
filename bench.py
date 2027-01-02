"""tinytale benchmark harness — performance, not quality.

Measures what matters for serving the checkpoint on this machine:
cold-load time, generation throughput (greedy + sampled) with the stock
decoding defaults, and peak resident memory. Quality metrics live in
eval.py; this script exists so the README can quote honest numbers.

    python3 bench.py --checkpoint best.pt --out eval/v1_bench.json

The JSON report embeds every measurement; nothing is invented.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import config
from eval import generate_sample, load_model


def peak_rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", metavar="PATH",
                        help="checkpoint to benchmark (default: auto-discovery like generate.py)")
    parser.add_argument("--out", metavar="PATH", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    from generate import find_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        if not checkpoint.exists():
            parser.error(f"No checkpoint at {checkpoint}")
    else:
        checkpoint = find_checkpoint()

    t_load = time.perf_counter()
    model, tok, step, val_loss = load_model(checkpoint, device)
    load_s = time.perf_counter() - t_load
    params = sum(p.numel() for p in model.parameters())

    prompt = "Once upon a time"
    profile = {
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "no_repeat_ngram_size": 0,
    }
    sampled = dict(profile)
    sampled.update(
        {
            "temperature": config.TEMPERATURE,
            "top_k": config.TOP_K,
            "top_p": config.TOP_P,
            "repetition_penalty": config.REPETITION_PENALTY,
        }
    )

    runs = {}
    for name, prof, seed in (("greedy", profile, None), ("sampled", sampled, 42)):
        print(f"[bench] {name} ...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        sample = generate_sample(
            model, tok, prompt, prof, seed, args.max_new_tokens, device
        )
        elapsed = time.perf_counter() - t0
        runs[name] = {
            "elapsed_s": round(elapsed, 2),
            "tok_per_s": round(sample["new_tokens"] / elapsed, 1) if elapsed > 0 else 0.0,
            "new_tokens": sample["new_tokens"],
            "finish_reason": sample["finish_reason"],
        }

    report = {
        "schema": "tinytale-bench/1",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint),
        "step": step,
        "val_loss": val_loss,
        "device": device,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "model": {
            "params": params,
            "params_millions": round(params / 1e6, 1),
            "block_size": config.BLOCK_SIZE,
            "n_layer": config.N_LAYER,
            "n_embd": config.N_EMBD,
            "vocab_size": int(len(tok)),
        },
        "load_seconds": round(load_s, 2),
        "peak_rss_mb": peak_rss_mb(),
        "benchmark": {
            "prompt": prompt,
            "max_new_tokens": args.max_new_tokens,
            "runs": runs,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[bench] wrote {out_path}", file=sys.stderr)
    print(f"[bench] load {report['load_seconds']}s · peak RSS {report['peak_rss_mb']} MB · "
          f"params {report['model']['params_millions']}M", file=sys.stderr)
    for name, run in runs.items():
        print(f"[bench] {name}: {run['tok_per_s']} tok/s "
              f"({run['new_tokens']} tokens in {run['elapsed_s']}s, finish={run['finish_reason']})",
              file=sys.stderr)


if __name__ == "__main__":
    main()
