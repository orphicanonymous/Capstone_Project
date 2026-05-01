import torch
import torch.nn as nn


class ForensicEngine(nn.Module):
    """
    Final classification head that combines:
    - Fused cross-modal embedding (512-d)
    - rPPG biological score (1-d → projected to 64-d)

    Output: probability 0.0–1.0 (1 = FAKE, 0 = REAL)
    """

    def __init__(self, embedding_dim: int = 512, rppg_dim: int = 64):
        super().__init__()

        self.rppg_proj = nn.Sequential(
            nn.Linear(1, rppg_dim),
            nn.LayerNorm(rppg_dim),
            nn.ReLU(),
        )

        in_dim = embedding_dim + rppg_dim  # 576

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, fused_embedding: torch.Tensor,
                rppg_score: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fused_embedding: (B, 512) from CrossModalTransformer
            rppg_score:      (B, 1)  biological score
        Returns:
            (B,) probability — 1 = FAKE, 0 = REAL
        """
        rppg_feat = self.rppg_proj(rppg_score)              # (B, 64)
        x         = torch.cat([fused_embedding, rppg_feat], dim=-1)  # (B, 576)
        return self.classifier(x).squeeze(-1)               # (B,)


class DeepTraceModel(nn.Module):
    """
    Complete end-to-end model for training in Colab.
    Wraps all components into a single trainable module.
    """

    def __init__(self):
        super().__init__()
        from video_encoder import VideoEncoder
        from audio_encoder import AudioEncoder
        from cross_modal   import CrossModalTransformer

        self.video_enc   = VideoEncoder()
        self.audio_enc   = AudioEncoder()
        self.cross_modal = CrossModalTransformer()
        self.engine      = ForensicEngine()

    def forward(self, frames: torch.Tensor,
                audio: torch.Tensor,
                rppg: torch.Tensor) -> torch.Tensor:
        v_feat = self.video_enc(frames)
        a_feat = self.audio_enc(audio)
        fused  = self.cross_modal(v_feat, a_feat)
        return self.engine(fused, rppg)

    def get_state_dicts(self) -> dict:
        return {
            "video_enc"  : self.video_enc.state_dict(),
            "audio_enc"  : self.audio_enc.state_dict(),
            "cross_modal": self.cross_modal.state_dict(),
            "engine"     : self.engine.state_dict(),
        }
