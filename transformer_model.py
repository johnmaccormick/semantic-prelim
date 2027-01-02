# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Implementation of a Transformer model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TransformerBlock(nn.Module):
    """Implementation of a Transformer block, which consists of a multi-head
    self-attention layer and a feed-forward network, each preceded by layer
    normalization and followed by a residual connection. A Transformer block is
    also known as an attention layer."""

    # A buffer that stores the causal mask for attention, preventing tokens from attending to future tokens. We declare it here to help the type checker. It will be initialized in the constructor via register_buffer, which is the correct way to handle non-parameter tensors in PyTorch modules.
    causal_mask: torch.Tensor   

    def __init__(
        self,
        n_embd: int,
        n_heads: int,
        block_size: int,
        mlp_multiplier: int,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, mlp_multiplier * n_embd),
            nn.ReLU(),
            nn.Linear(mlp_multiplier * n_embd, n_embd),
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(block_size, block_size,
                       dtype=torch.bool), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Transformer block."""
        seq_len = x.size(1)
        mask = self.causal_mask[:seq_len, :seq_len]

        attn_input = self.ln1(x)
        attn_out, _ = self.attn(attn_input, attn_input,
                                attn_input, attn_mask=mask)
        x = x + attn_out

        ff_input = self.ln2(x)
        x = x + self.ff(ff_input)
        return x


class TinyTransformerLM(nn.Module):
    """Implementation of a Tiny Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layers: int,
        n_heads: int,
        n_embd: int,
        mlp_multiplier: int,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd=n_embd,
                    n_heads=n_heads,
                    block_size=block_size,
                    mlp_multiplier=mlp_multiplier,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_unembedding = nn.Linear(n_embd, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass of the Tiny Transformer Language Model."""
        batch_size, seq_len = idx.shape
        positions = torch.arange(seq_len, device=idx.device)

        x = self.token_emb(idx) + self.pos_emb(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)

        logits = self.lm_unembedding(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(batch_size * seq_len, -1),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Generates new tokens autoregressively given a starting sequence of token IDs.
        Args:
            idx: Tensor of shape (batch_size, current_seq_len) containing the starting token IDs.
            max_new_tokens: The maximum number of new tokens to generate.
        Returns:
            Tensor of shape (batch_size, current_seq_len + max_new_tokens) containing the 
            generated token IDs.
        """
        for _ in range(max_new_tokens):
            # shape (batch_size, block_size),
            #    or (batch_size, current_seq_len) if current_seq_len < block_size
            ctx_tokens = idx[:, -self.block_size:]
            # shape (batch_size, seq_len, vocab_size)
            logits, _ = self(ctx_tokens)
            # shape (batch_size, vocab_size)
            next_token_logits = logits[:, -1, :]
            # shape (batch_size, 1)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            # shape (batch_size, current_seq_len + 1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
