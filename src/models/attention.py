"""
Attention Mechanisms Module

Multi-head attention for feature aggregation and pooling.
"""

from typing import Optional, Tuple, cast

import torch
from torch import nn


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-head attention mechanism for feature aggregation.

    Uses learnable query vectors to aggregate sequential features into
    a single representation via attention weighting.
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply multi-head attention pooling.

        Args:
            x: Input features [batch_size, seq_len, embed_dim]
            mask: Optional attention mask [batch_size, seq_len]

        Returns:
            Pooled features [batch_size, embed_dim]
        """
        batch_size = x.size(0)
        query = self.query.expand(batch_size, -1, -1)
        attn_output, _ = self.attention(query=query, key=x, value=x, key_padding_mask=mask)
        output: torch.Tensor = self.layer_norm(attn_output.squeeze(1))
        return output

    def get_attention_weights(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get attention weights for visualization.

        Returns:
            Attention weights [batch_size, num_heads, 1, seq_len]
        """
        batch_size = x.size(0)
        query = self.query.expand(batch_size, -1, -1)
        _, attn_weights = self.attention(
            query=query,
            key=x,
            value=x,
            key_padding_mask=mask,
            need_weights=True,
            average_attn_weights=False,
        )
        attn_weights = cast(torch.Tensor, attn_weights)
        return attn_weights


class SelfAttention(nn.Module):
    """Self-attention mechanism for feature refinement."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through attention mechanism"""
        attn_output, _ = self.attention(query=x, key=x, value=x, key_padding_mask=mask)
        output: torch.Tensor = x + self.dropout(attn_output)
        output = self.layer_norm(output)
        return output


class CrossAttention(nn.Module):
    """Cross-attention mechanism for multi-modal feature fusion."""

    def __init__(
        self,
        attention_dims: Tuple[int, int, int],
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        query_dim, key_value_dim, embed_dim = attention_dims
        self.query_proj = nn.Linear(query_dim, embed_dim)
        self.key_proj = nn.Linear(key_value_dim, embed_dim)
        self.value_proj = nn.Linear(key_value_dim, embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.output_proj = nn.Linear(embed_dim, query_dim)
        self.layer_norm = nn.LayerNorm(query_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, query: torch.Tensor, key_value: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass through attention mechanism"""
        q = self.query_proj(query)
        k = self.key_proj(key_value)
        v = self.value_proj(key_value)
        attn_output, _ = self.attention(query=q, key=k, value=v, key_padding_mask=mask)
        output: torch.Tensor = query + self.dropout(self.output_proj(attn_output))
        output = self.layer_norm(output)
        return output
