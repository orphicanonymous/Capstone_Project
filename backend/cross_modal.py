import torch
import torch.nn as nn
import math


class CrossModalTransformer(nn.Module):
    """
    Fuses video and audio embeddings using a transformer.
    Detects inconsistencies between audio and video streams.

    Architecture:
        [CLS] + [VIDEO] + [AUDIO]  →  TransformerEncoder  →  CLS output
    """

    def __init__(self, dim: int = 512, heads: int = 8, layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()

        self.dim       = dim
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Learned positional embeddings for 3 tokens: CLS, VIDEO, AUDIO
        self.pos_embed = nn.Embedding(3, dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model        = dim,
            nhead          = heads,
            dim_feedforward= dim * 4,
            dropout        = dropout,
            activation     = "gelu",
            batch_first    = True,
            norm_first     = True,   # Pre-norm (more stable training)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm        = nn.LayerNorm(dim)

        # Cross-attention scores for explainability
        self._attn_weights = None

    def forward(self, video_feat: torch.Tensor,
                audio_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video_feat: (B, 512)
            audio_feat: (B, 512)
        Returns:
            (B, 512) fused embedding
        """
        B = video_feat.shape[0]

        # Add sequence dimension
        v   = video_feat.unsqueeze(1)          # (B, 1, 512)
        a   = audio_feat.unsqueeze(1)          # (B, 1, 512)
        cls = self.cls_token.expand(B, -1, -1) # (B, 1, 512)

        # Concatenate: [CLS, VIDEO, AUDIO]
        x   = torch.cat([cls, v, a], dim=1)   # (B, 3, 512)

        # Add positional info
        pos = torch.arange(3, device=x.device)
        x   = x + self.pos_embed(pos).unsqueeze(0)  # (B, 3, 512)

        # Transformer
        out = self.transformer(x)   # (B, 3, 512)
        out = self.norm(out)

        # Return CLS token — encodes cross-modal consistency
        return out[:, 0, :]         # (B, 512)


class CrossModalConsistencyLoss(nn.Module):
    """
    Auxiliary loss to encourage consistent representations.
    Used during training to improve cross-modal alignment.
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, video_feat: torch.Tensor,
                audio_feat: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        Real pairs (label=0) should have high similarity.
        Fake pairs (label=1) should have low similarity.
        """
        v_norm = nn.functional.normalize(video_feat, dim=-1)
        a_norm = nn.functional.normalize(audio_feat, dim=-1)
        sim    = (v_norm * a_norm).sum(dim=-1)  # (B,)

        # Real: high similarity expected, Fake: low similarity expected
        target_sim = 1.0 - labels.float()
        loss       = nn.functional.mse_loss(sim, target_sim)
        return loss
