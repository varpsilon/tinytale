import math

import torch
import torch.nn.functional as F
from torch import nn


class MagicBlock(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(n_embd)
        # Kept as nn.MultiheadAttention so parameter names/checkpoints stay
        # compatible; forward() uses its projection weights with causal SDPA
        # directly for the fused FlashAttention / memory-efficient path.
        self.attn = nn.MultiheadAttention(
            n_embd, n_head, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x, kv_cache=None, use_cache=False):
        h = self.ln1(x)
        b, t, c = h.shape
        head_dim = c // self.n_head
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.n_head, head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, head_dim).transpose(1, 2)

        prev_len = 0
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            prev_len = prev_k.shape[2]
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        # Training/prefill uses a causal mask. A single cached token attends to
        # the full cached prefix, so no causal mask is applied for decode steps.
        is_causal = t > 1 and prev_len == 0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, t, c)
        attn_out = self.attn.out_proj(attn_out)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        if use_cache:
            return x, (k, v)
        return x


class TaleWizard(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.word_pot = nn.Embedding(vocab_size, n_embd)
        self.spot_pot = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[MagicBlock(n_embd, n_head, dropout) for _ in range(n_layer)]
        )
        self.final_soup = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)
        # GPT-2-style residual scaling keeps a deep stack stable.
        residual_std = 0.02 / math.sqrt(2 * n_layer)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

    def forward(self, idx, kv_cache=None, use_cache=False):
        b, t = idx.shape
        if kv_cache is not None and len(kv_cache) > 0 and kv_cache[0] is not None:
            past_len = kv_cache[0][0].shape[2]
        else:
            past_len = 0
        spots = torch.arange(past_len, past_len + t, device=idx.device)
        x = self.word_pot(idx) + self.spot_pot(spots)
        x = self.drop(x)
        present = []
        for layer_idx, block in enumerate(self.blocks):
            past = None
            if kv_cache is not None:
                past = kv_cache[layer_idx]
            if use_cache:
                x, layer_cache = block(x, past, use_cache=True)
                present.append(layer_cache)
            else:
                x = block(x, None, use_cache=False)
        x = self.final_soup(x)
        logits = self.head(x)
        if use_cache:
            return logits, present
        return logits

    @staticmethod
    def _sample_next(
        logits,
        generated,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        blocked_ids=None,
    ):
        logits = logits.float()
        if blocked_ids is not None and blocked_ids.numel() > 0:
            logits.index_fill_(-1, blocked_ids, -float("inf"))
        if temperature <= 0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        if repetition_penalty and repetition_penalty > 1.0:
            logits = logits.clone()
            for b in range(generated.size(0)):
                ids = torch.unique(generated[b])
                vals = logits[b, ids]
                logits[b, ids] = torch.where(
                    vals > 0, vals / repetition_penalty, vals * repetition_penalty
                )
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, -float("inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            remove = cum > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
            logits = logits.scatter(-1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.8,
        top_k=40,
        top_p=0.95,
        repetition_penalty=1.1,
        eos_id=None,
        blocked_ids=None,
        stream=None,
    ):
        if max_new_tokens <= 0:
            return idx

        blocked_index = None
        if blocked_ids is not None:
            if isinstance(blocked_ids, torch.Tensor):
                blocked_index = blocked_ids.to(device=idx.device, dtype=torch.long)
            else:
                blocked_index = torch.tensor(
                    list(blocked_ids), dtype=torch.long, device=idx.device
                )

        use_autocast = (
            bool(idx.is_cuda) and next(self.parameters()).dtype == torch.float32
        )
        if use_autocast:
            try:
                native_bf16 = (
                    torch.cuda.is_bf16_supported()
                    and torch.cuda.get_device_capability()[0] >= 8
                )
            except Exception:
                native_bf16 = False
            autocast_dtype = torch.bfloat16 if native_bf16 else torch.float16
        else:
            autocast_dtype = torch.float16

        def run_forward(input_ids, cache=None):
            with torch.autocast(
                device_type="cuda" if input_ids.is_cuda else "cpu",
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                out = self(input_ids, kv_cache=cache, use_cache=True)
            logits_out, cache_out = out
            return logits_out.float(), cache_out

        generated = idx
        prompt_len = idx.shape[1]
        new_tokens = 0
        context = idx[:, -self.block_size :]
        logits, cache = run_forward(context)
        half = max(1, self.block_size // 2)
        for _ in range(max_new_tokens):
            next_id = self._sample_next(
                logits[:, -1, :],
                generated,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                blocked_index,
            )
            if eos_id is not None and bool((next_id == eos_id).all()):
                break
            generated = torch.cat([generated, next_id], dim=1)
            new_tokens += 1
            if stream is not None:
                stream(next_id, generated, new_tokens)
            cache_len = cache[0][0].shape[2]
            if cache_len + 1 > self.block_size:
                # Re-anchor the KV cache on the recent tail of the story.
                context = generated[:, -half:]
                logits, cache = run_forward(context)
            else:
                logits, cache = run_forward(next_id, cache)
        return generated


GPT = TaleWizard
