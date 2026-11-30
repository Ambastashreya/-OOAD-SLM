import torch
import torch.nn as nn


# =========================================================
# 1. SINGLE MASKED SELF-ATTENTION HEAD
# =========================================================

class AttentionHead(nn.Module):

    def __init__(self, embedding_dim=128, head_dim=32):
        super().__init__()

        # Learnable Wq, Wk, Wv
        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)

    def forward(self, x):

        # Q = XWq, K = XWk, V = XWv
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Attention scores = QK^T / sqrt(dk)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / (K.shape[-1] ** 0.5)

        # Causal mask: block future tokens
        seq_len = x.shape[1]

        mask = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device)
        )

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        # Convert scores into attention weights
        attention = torch.softmax(scores, dim=-1)

        # Weighted values
        output = attention @ V

        return output


# =========================================================
# 2. MULTI-HEAD ATTENTION
# =========================================================

class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim=128, num_heads=4):
        super().__init__()

        head_dim = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(embedding_dim, head_dim)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # Run all attention heads
        head_outputs = [
            head(x)
            for head in self.heads
        ]

        # Join all heads
        x = torch.cat(head_outputs, dim=-1)

        # Final projection
        x = self.projection(x)

        return x


# =========================================================
# 3. TRANSFORMER DECODER BLOCK
# =========================================================

class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim=128, num_heads=4):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        # Feed Forward Network
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        # Attention + Residual Connection + LayerNorm
        x = self.norm1(
            x + self.attention(x)
        )

        # Feed Forward + Residual Connection + LayerNorm
        x = self.norm2(
            x + self.feed_forward(x)
        )

        return x


# =========================================================
# 4. OOAD SMALL LANGUAGE MODEL
# =========================================================

class OOADGPT(nn.Module):

    def __init__(
        self,
        vocab_size=8000,
        embedding_dim=128,
        max_seq_len=128,
        num_heads=4,
        num_layers=4
    ):
        super().__init__()

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

        # Stack multiple Transformer blocks
        self.transformer_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim,
                    num_heads
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.final_norm = nn.LayerNorm(
            embedding_dim
        )

        # Convert hidden representation
        # into scores for all 8000 tokens
        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, token_ids):

        batch_size, seq_len = token_ids.shape

        # Token embeddings
        token_emb = self.token_embedding(
            token_ids
        )

        # Position numbers: 0, 1, 2, 3...
        positions = torch.arange(
            seq_len,
            device=token_ids.device
        )

        # Positional embeddings
        position_emb = self.position_embedding(
            positions
        )

        # Initial Transformer input X
        x = token_emb + position_emb

        # 4 Transformer decoder blocks
        x = self.transformer_blocks(x)

        # Final normalization
        x = self.final_norm(x)

        # Predict score for every vocabulary token
        logits = self.output_layer(x)

        return logits