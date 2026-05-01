import torch
import torch.nn as nn

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

try:
    from transformers import ViTModel
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False


class VideoEncoder(nn.Module):
    """
    Two-stage video encoder:
    1. XceptionNet  — per-frame spatial artifact detection
    2. ViT          — global face feature extraction
    Both pretrained. Only projection heads are trained.
    """

    def __init__(self, out_dim: int = 512):
        super().__init__()

        # --- XceptionNet (pretrained, frozen backbone) ---
        if TIMM_AVAILABLE:
            self.xception = timm.create_model("xception", pretrained=True, num_classes=0)
            xception_dim  = 2048
        else:
            # Fallback: simple CNN if timm not installed
            self.xception = _SimpleCNN()
            xception_dim  = 512

        # Freeze XceptionNet backbone
        for p in self.xception.parameters():
            p.requires_grad = False

        self.xception_proj = nn.Sequential(
            nn.Linear(xception_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

        # --- Vision Transformer (pretrained, frozen backbone) ---
        if VIT_AVAILABLE:
            self.vit     = ViTModel.from_pretrained("google/vit-base-patch16-224")
            vit_dim      = 768
            for p in self.vit.parameters():
                p.requires_grad = False
        else:
            self.vit = None
            vit_dim  = 0

        vit_proj_dim = out_dim if vit_dim > 0 else 0
        if vit_dim > 0:
            self.vit_proj = nn.Sequential(
                nn.Linear(vit_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
            )

        # --- Fusion: combine XceptionNet + ViT features ---
        fusion_in = out_dim + (out_dim if vit_dim > 0 else 0)
        self.fusion = nn.Linear(fusion_in, out_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: (B, T, C, H, W)
        Returns:
            (B, 512) video embedding
        """
        B, T, C, H, W = frames.shape

        # XceptionNet: process all frames, average over time
        flat    = frames.view(B * T, C, H, W)
        xc_feat = self.xception(flat)               # (B*T, 2048)
        xc_feat = self.xception_proj(xc_feat)       # (B*T, 512)
        xc_feat = xc_feat.view(B, T, -1).mean(1)   # (B, 512)

        if self.vit is not None:
            # ViT: use middle frame for global representation
            mid       = frames[:, T // 2]                           # (B, C, H, W)
            vit_out   = self.vit(pixel_values=mid).last_hidden_state[:, 0]  # (B, 768)
            vit_feat  = self.vit_proj(vit_out)                      # (B, 512)
            combined  = torch.cat([xc_feat, vit_feat], dim=-1)      # (B, 1024)
        else:
            combined  = xc_feat

        return self.fusion(combined)  # (B, 512)


class _SimpleCNN(nn.Module):
    """Fallback CNN when timm is not available."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)
