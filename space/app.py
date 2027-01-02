"""tinytale — weave a story on the web.

Public demo Space for the tinytale model.
Weights: huggingface.co/varepsilon/tinytale (CC0) · Code: github.com/varpsilon/tinytale

Honest notes this machine cannot hide from you:
  - greedy decoding loops, every time — keep temperature at 0.6 or above
  - the model rarely emits EOS; stories are cut at the length cap and the
    ending is trimmed to the last full sentence
  - the voice is public-domain fairy tale: charming, repetitive, occasionally nonsense
  - it is an experiment, not an assistant
"""

import random

import torch
import gradio as gr

import config
from generate import (
    blocked_generation_ids,
    load_matching_tokenizer,
    torch_load,
    trim_clean_end,
)
from model.transformer import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"

state = torch_load("best.pt", map_location=device)
cfg = state.get("config") or {}
vocab_size = cfg.get("vocab_size", config.VOCAB_SIZE)
n_embd = cfg.get("n_embd", config.N_EMBD)
n_layer = cfg.get("n_layer", config.N_LAYER)
n_head = cfg.get("n_head", config.N_HEAD)
block_size = cfg.get("block_size", config.BLOCK_SIZE)

tok = load_matching_tokenizer(vocab_size, state.get("tokenizer"))
if len(tok) != vocab_size:
    raise ValueError(
        f"tokenizer ({len(tok)}) does not match checkpoint vocab ({vocab_size})"
    )
model = GPT(vocab_size, block_size, n_embd, n_head, n_layer, 0.0).to(device)
model.load_state_dict(state["model"])
model.eval()
step = state.get("step") or "?"
val_loss = state.get("val_loss") or state.get("best_val")

BLOCKED_IDS = blocked_generation_ids(tok)
MAX_NEW_TOKENS = 300  # free-CPU budget; the slider caps at the same value


def weave(spark, tokens, temperature, seed):
    prompt = (spark or "").strip() or "Once upon a time"
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = -1
    if seed < 0:
        seed = random.randint(0, 2**32 - 1)
    torch.manual_seed(seed)

    ids = tok.encode(prompt)
    limit = max(16, min(int(tokens), MAX_NEW_TOKENS))
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            x,
            limit,
            temperature=float(temperature),
            top_k=40,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_id=tok.eos_id,
            blocked_ids=BLOCKED_IDS,
            stream=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            no_repeat_ngram_size=8,
        )
    all_ids = out[0].tolist()
    hit_eos = bool(all_ids) and all_ids[-1] == tok.eos_id
    body_ids = [i for i in all_ids if i != tok.eos_id]
    full_text = tok.decode(body_ids)
    prompt_text = tok.decode(ids)
    tidy = trim_clean_end(prompt_text, full_text, eos_token=tok.eos_token)
    words = max(0, len(tidy.split()) - len(prompt_text.split()))
    finish = "found its own ending" if hit_eos else f"stopped at the {limit}-token cap"
    return tidy, f"seed {seed} · ~{words} words · {finish} · temperature {float(temperature):.2f}"


with gr.Blocks(title="tinytale") as demo:
    gr.Markdown(
        "# tinytale\n"
        "*the little engine of tales* — a 129M-parameter English story model trained "
        "from scratch on public-domain fairy tales and folklore. It does not follow "
        "instructions; it continues stories.\n\n"
        f"weights: [varepsilon/tinytale](https://huggingface.co/varepsilon/tinytale) "
        f"(CC0) · code: [github.com/varpsilon/tinytale](https://github.com/varpsilon/tinytale) "
        f"· step {step} · val loss {val_loss:.4f}"
    )
    spark = gr.Textbox(
        label="the spark",
        placeholder="A fox who stole the moon's shadow",
        lines=2,
    )
    with gr.Row():
        tokens = gr.Slider(
            60, MAX_NEW_TOKENS, value=180, step=20,
            label="length (tokens)",
            info="CPU generation — longer takes longer.",
        )
        temperature = gr.Slider(
            0.6, 1.2, value=0.8, step=0.05,
            label="temperature",
            info="0.6 steady · 0.8 balanced · 1.0 dreamy. Below 0.6 it loops.",
        )
        seed = gr.Number(
            value=-1, precision=0,
            label="seed",
            info="-1 = surprise me. same seed + same dials ⇒ same tale.",
        )
    weave_btn = gr.Button("weave", variant="primary")
    story = gr.Textbox(label="the tale", lines=18, interactive=False)
    meta = gr.Textbox(label="", lines=1, interactive=False, show_label=False)
    gr.Markdown(
        "keep your expectations honest: the model repeats itself, drifts off-plot, "
        "and never once sounded modern. it is an experiment, not an assistant."
    )

    weave_btn.click(
        weave,
        inputs=[spark, tokens, temperature, seed],
        outputs=[story, meta],
    )

demo = demo.queue(default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch()
