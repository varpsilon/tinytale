import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, x):
        h = self.ln1(x)
        b, t, c = h.shape
        head_dim = c // self.n_head
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.n_head, head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, t, c)
        attn_out = self.attn.out_proj(attn_out)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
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
        # GPT-2-style residual scaling keeps a 32-layer stack stable.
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

    def forward(self, idx):
        b, t = idx.shape
        spots = torch.arange(t, device=idx.device)
        x = self.word_pot(idx) + self.spot_pot(spots)
        x = self.drop(x)
        x = self.blocks(x)
        x = self.final_soup(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            short = idx[:, -self.block_size:]
            logits = self(short)[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                cut = torch.topk(logits, k).values[:, -1:]
                logits = logits.masked_fill(logits < cut, -float("inf"))
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


GPT = TaleWizard
