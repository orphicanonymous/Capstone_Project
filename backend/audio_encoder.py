import torch
import torch.nn as nn

try:
    from transformers import Wav2Vec2Model
    WAV2VEC_AVAILABLE = True
except ImportError:
    WAV2VEC_AVAILABLE = False


class AudioEncoder(nn.Module):
    """
    wav2vec 2.0 audio encoder.
    Pretrained backbone is frozen. Only projection head is trained.
    """

    def __init__(self, out_dim: int = 512):
        super().__init__()

        if WAV2VEC_AVAILABLE:
            self.wav2vec  = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
            wav2vec_dim   = 768
            # Freeze backbone
            for p in self.wav2vec.parameters():
                p.requires_grad = False
        else:
            self.wav2vec  = None
            wav2vec_dim   = 128

        self.proj = nn.Sequential(
            nn.Linear(wav2vec_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Fallback: simple 1D CNN for audio
        if not WAV2VEC_AVAILABLE:
            self.fallback_cnn = nn.Sequential(
                nn.Conv1d(1, 64, 400, stride=160), nn.ReLU(),
                nn.Conv1d(64, 128, 3, padding=1),  nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (B, samples) — raw waveform at 16kHz
        Returns:
            (B, 512) audio embedding
        """
        if self.wav2vec is not None:
            out  = self.wav2vec(audio).last_hidden_state  # (B, T, 768)
            out  = self.proj(out)                          # (B, T, 512)
            out  = self.pool(out.permute(0, 2, 1))        # (B, 512, 1)
            return out.squeeze(-1)                         # (B, 512)
        else:
            out = self.fallback_cnn(audio.unsqueeze(1))    # (B, 128, 1)
            out = out.squeeze(-1)                           # (B, 128)
            return self.proj(out)                           # (B, 512)
