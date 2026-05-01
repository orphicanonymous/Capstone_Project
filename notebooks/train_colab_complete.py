# =============================================================================
# DEEP TRACE — COMPLETE COLAB TRAINING GUIDE
# Copy each CELL block into a separate Colab cell and run top to bottom.
# Runtime → Change runtime type → T4 GPU (free tier is enough)
# =============================================================================

# ===========================================================================
# CELL 1 — Check GPU + Mount Drive
# ===========================================================================
import torch
print("GPU:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")

from google.colab import drive
drive.mount("/content/drive")

# All weights + plots saved here
import os
SAVE_DIR = "/content/drive/MyDrive/DeepTrace"
os.makedirs(SAVE_DIR, exist_ok=True)
WEIGHTS_PATH = f"{SAVE_DIR}/deeptrace_weights.pth"
print("Save dir:", SAVE_DIR)


# ===========================================================================
# CELL 2 — Install all dependencies
# ===========================================================================
# Run this cell first, then restart runtime if asked

# !pip install timm transformers torch torchvision torchaudio \
#              librosa opencv-python-headless scipy kaggle \
#              matplotlib scikit-learn --quiet

# After install, verify:
import timm
import transformers
import librosa
print("timm:", timm.__version__)
print("transformers:", transformers.__version__)
print("librosa:", librosa.__version__)


# ===========================================================================
# CELL 3 — Download Dataset from Kaggle (EASIEST - no approval needed)
# ===========================================================================
# OPTION A: Small dataset — perfect for testing pipeline first
# Steps:
#   1. Go to https://www.kaggle.com/account
#   2. Scroll to "API" section → click "Create New Token"
#   3. kaggle.json downloads automatically
#   4. Upload it in the cell below

from google.colab import files
print("Upload your kaggle.json file now...")
# uploaded = files.upload()   # ← uncomment this line and run

import os, json

# Place kaggle.json in correct location
os.makedirs("/root/.kaggle", exist_ok=True)
# os.rename("kaggle.json", "/root/.kaggle/kaggle.json")   # ← uncomment
# os.chmod("/root/.kaggle/kaggle.json", 600)               # ← uncomment

# Download the small deepfake dataset (~500 videos, pre-split real/fake)
# !kaggle datasets download -d sanikatiwarekar/deep-fake-and-real-videos -p /content/datasets --unzip

# Verify structure
# !find /content/datasets -type d | head -20

# ===========================================================================
# CELL 3B — ALTERNATIVE: Download Celeb-DF v2 (better quality, larger)
# ===========================================================================
# Fill Google Form at: https://github.com/yuezunli/celeb-deepfakeforensics
# They email you a download link instantly
# Then:
# !gdown "YOUR_DRIVE_LINK_HERE" -O /content/datasets/celebdf.zip
# !unzip /content/datasets/celebdf.zip -d /content/datasets/

# ===========================================================================
# CELL 4 — Organize Dataset into real/ and fake/ folders
# ===========================================================================
import os, shutil, glob
from pathlib import Path

# ── CHANGE THESE PATHS based on what Kaggle downloaded ──────────────────────
RAW_DATASET = "/content/datasets"        # where files were unzipped
ORGANIZED   = "/content/data"            # clean organized output
REAL_DIR    = f"{ORGANIZED}/real"
FAKE_DIR    = f"{ORGANIZED}/fake"

os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(FAKE_DIR, exist_ok=True)

def organize_dataset(raw_root):
    """
    Looks for common folder naming patterns and sorts them into real/fake.
    Works with most Kaggle deepfake datasets.
    """
    moved_real = moved_fake = 0

    # Pattern 1: folders named 'real', 'fake', 'original', 'manipulated'
    real_keywords = ["real", "original", "genuine", "authentic"]
    fake_keywords = ["fake", "deepfake", "manipulated", "forged", "synthetic"]

    for root, dirs, files in os.walk(raw_root):
        folder_name = os.path.basename(root).lower()

        for keyword in real_keywords:
            if keyword in folder_name:
                for f in files:
                    if f.endswith((".mp4", ".avi", ".mov")):
                        shutil.copy2(os.path.join(root, f),
                                     os.path.join(REAL_DIR, f))
                        moved_real += 1

        for keyword in fake_keywords:
            if keyword in folder_name:
                for f in files:
                    if f.endswith((".mp4", ".avi", ".mov")):
                        shutil.copy2(os.path.join(root, f),
                                     os.path.join(FAKE_DIR, f))
                        moved_fake += 1

    return moved_real, moved_fake

r, f = organize_dataset(RAW_DATASET)
print(f"Organized: {r} real videos, {f} fake videos")
print(f"Real dir:  {len(os.listdir(REAL_DIR))} files")
print(f"Fake dir:  {len(os.listdir(FAKE_DIR))} files")

# If it couldn't auto-detect, manually move files:
# import shutil
# shutil.copy("path/to/real_video.mp4", REAL_DIR)
# shutil.copy("path/to/fake_video.mp4", FAKE_DIR)


# ===========================================================================
# CELL 5 — rPPG Utility (no training needed — pure math)
# ===========================================================================
import numpy as np
from scipy.signal import butter, filtfilt

def compute_rppg_score(frames, fps=30):
    """
    Extracts heartbeat signal from forehead color oscillations.
    Real faces → detectable pulse. Deepfakes → no pulse.
    Returns float 0.0–1.0  (higher = more biological = more likely REAL)
    """
    greens = []
    for frame in frames:
        h, w = frame.shape[:2]
        # Forehead region of interest
        roi = frame[int(h*0.05):int(h*0.25), int(w*0.3):int(w*0.7)]
        if roi.size > 0:
            greens.append(float(roi[:, :, 1].mean()))  # green channel

    if len(greens) < 10:
        return 0.0

    signal  = np.array(greens, dtype=np.float64)
    signal -= signal.mean()  # detrend

    nyquist = fps / 2.0
    low     = 0.7  / nyquist   # 42 BPM minimum
    high    = min(3.5 / nyquist, 0.99)   # 210 BPM maximum

    try:
        b, a     = butter(3, [low, high], btype="band")
        filtered = filtfilt(b, a, signal)
        fft_vals = np.abs(np.fft.rfft(filtered))
        score    = min(float(np.max(fft_vals[1:])) / 50.0, 1.0)
    except Exception:
        score = 0.0

    return round(score, 4)

print("rPPG utility ready")


# ===========================================================================
# CELL 6 — Video + Audio Loader
# ===========================================================================
import cv2
import librosa
import subprocess, tempfile
import torch
import torchvision.transforms as T

TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

def load_video_frames(path, max_frames=16):
    """Extract evenly-spaced frames, crop to 224x224, return RGB numpy."""
    cap    = cv2.VideoCapture(path)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step   = max(1, total // max_frames)
    frames = []
    idx    = 0

    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype(np.uint8))
        idx += 1
    cap.release()

    # Pad short videos by repeating last frame
    while len(frames) < max_frames:
        frames.append(frames[-1] if frames else
                      np.zeros((224, 224, 3), dtype=np.uint8))
    return frames[:max_frames]   # list of (224,224,3) numpy arrays


def load_audio_waveform(video_path, sr=16000, duration_sec=5):
    """Extract audio from video file. Returns (80000,) tensor."""
    try:
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-ar", str(sr),
             "-ac", "1", "-vn", tmp, "-y"],
            capture_output=True, timeout=20
        )
        if os.path.exists(tmp):
            wav, _ = librosa.load(tmp, sr=sr, duration=float(duration_sec))
            os.remove(tmp)
        else:
            wav = np.zeros(sr * duration_sec, dtype=np.float32)
    except Exception as e:
        print(f"  Audio warning ({os.path.basename(video_path)}): {e}")
        wav = np.zeros(sr * duration_sec, dtype=np.float32)

    target = sr * duration_sec
    if len(wav) < target:
        wav = np.pad(wav, (0, target - len(wav)))
    return torch.tensor(wav[:target], dtype=torch.float32)


def load_sample(video_path, max_frames=16):
    """
    Full loader: returns frames tensor, audio tensor, rppg score.
    This is what the Dataset calls for each video file.
    """
    # Load raw data
    raw_frames = load_video_frames(video_path, max_frames)
    audio      = load_audio_waveform(video_path)     # (80000,)
    rppg       = compute_rppg_score(np.array(raw_frames))  # float

    # Convert frames to tensors
    frame_tensors = torch.stack([TRANSFORM(f) for f in raw_frames])
    # frame_tensors shape: (T, 3, 224, 224)

    return frame_tensors, audio, torch.tensor([rppg], dtype=torch.float32)


# Quick sanity check on a real video
test_files = list(Path(REAL_DIR).glob("*.mp4"))
if test_files:
    ft, at, rt = load_sample(str(test_files[0]))
    print("Frame tensor:", ft.shape)   # should be (16, 3, 224, 224)
    print("Audio tensor:", at.shape)   # should be (80000,)
    print("rPPG score:  ", rt.item())  # float between 0 and 1
else:
    print("No videos found — check your REAL_DIR path")


# ===========================================================================
# CELL 7 — PyTorch Dataset Class
# ===========================================================================
from torch.utils.data import Dataset, DataLoader
import random

class DeepFakeDataset(Dataset):
    """
    Loads real and fake videos from organized folders.
    Label: 0 = REAL,  1 = FAKE
    """

    def __init__(self, real_dir, fake_dir,
                 max_frames=16, max_per_class=300, split="train"):

        real_files = sorted(Path(real_dir).glob("*.mp4"))[:max_per_class]
        fake_files = sorted(Path(fake_dir).glob("*.mp4"))[:max_per_class]

        # Also pick up .avi and .mov
        for ext in ["*.avi", "*.mov"]:
            real_files += sorted(Path(real_dir).glob(ext))[:max_per_class]
            fake_files += sorted(Path(fake_dir).glob(ext))[:max_per_class]

        samples = [(str(f), 0) for f in real_files] + \
                  [(str(f), 1) for f in fake_files]

        random.seed(42)
        random.shuffle(samples)

        # 80% train / 20% val split
        split_idx = int(0.8 * len(samples))
        if split == "train":
            self.samples = samples[:split_idx]
        else:
            self.samples = samples[split_idx:]

        self.max_frames = max_frames
        print(f"[{split}] {len(self.samples)} samples "
              f"({sum(1 for _,l in self.samples if l==0)} real, "
              f"{sum(1 for _,l in self.samples if l==1)} fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            frames, audio, rppg = load_sample(path, self.max_frames)
        except Exception as e:
            print(f"  Skip {os.path.basename(path)}: {e}")
            frames = torch.zeros(self.max_frames, 3, 224, 224)
            audio  = torch.zeros(80000)
            rppg   = torch.zeros(1)

        return {
            "frames": frames,        # (T, 3, 224, 224)
            "audio" : audio,         # (80000,)
            "rppg"  : rppg,          # (1,)
            "label" : torch.tensor(label, dtype=torch.float32),
        }


# Build datasets
train_ds = DeepFakeDataset(REAL_DIR, FAKE_DIR, max_frames=16,
                            max_per_class=300, split="train")
val_ds   = DeepFakeDataset(REAL_DIR, FAKE_DIR, max_frames=16,
                            max_per_class=300, split="val")

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=4, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"\nTrain batches: {len(train_loader)}")
print(f"Val   batches: {len(val_loader)}")


# ===========================================================================
# CELL 8 — Model Definitions (all 4 components)
# ===========================================================================
import torch.nn as nn
import timm
from transformers import ViTModel, Wav2Vec2Model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 8A: Video Encoder ────────────────────────────────────────────────────────
class VideoEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()

        # XceptionNet — detects pixel-level forgery artifacts per frame
        self.xception = timm.create_model("xception", pretrained=True, num_classes=0)
        for p in self.xception.parameters():
            p.requires_grad = False                 # FROZEN — not trained
        self.xception_proj = nn.Sequential(
            nn.Linear(2048, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

        # Vision Transformer — captures global face spatial patterns
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")
        for p in self.vit.parameters():
            p.requires_grad = False                 # FROZEN — not trained
        self.vit_proj = nn.Sequential(
            nn.Linear(768, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

        # Fusion: combine XceptionNet + ViT → single 512-d embedding
        self.fusion = nn.Linear(out_dim * 2, out_dim)

    def forward(self, frames):
        # frames: (B, T, 3, 224, 224)
        B, T, C, H, W = frames.shape

        # XceptionNet on all frames, average over time
        flat     = frames.view(B * T, C, H, W)
        xc_feat  = self.xception(flat)                      # (B*T, 2048)
        xc_feat  = self.xception_proj(xc_feat)              # (B*T, 512)
        xc_feat  = xc_feat.view(B, T, -1).mean(dim=1)      # (B, 512)

        # ViT on the middle frame
        mid      = frames[:, T // 2]                        # (B, 3, 224, 224)
        vit_out  = self.vit(pixel_values=mid).last_hidden_state[:, 0]  # (B, 768)
        vit_feat = self.vit_proj(vit_out)                   # (B, 512)

        combined = torch.cat([xc_feat, vit_feat], dim=-1)   # (B, 1024)
        return self.fusion(combined)                         # (B, 512)


# ── 8B: Audio Encoder ────────────────────────────────────────────────────────
class AudioEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()

        # wav2vec 2.0 — detects synthetic speech patterns
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        for p in self.wav2vec.parameters():
            p.requires_grad = False                 # FROZEN — not trained
        self.proj = nn.Sequential(
            nn.Linear(768, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, audio):
        # audio: (B, 80000) raw waveform
        out = self.wav2vec(audio).last_hidden_state  # (B, T_audio, 768)
        out = self.proj(out)                          # (B, T_audio, 512)
        out = self.pool(out.permute(0, 2, 1))        # (B, 512, 1)
        return out.squeeze(-1)                        # (B, 512)


# ── 8C: Cross-Modal Transformer ──────────────────────────────────────────────
class CrossModalTransformer(nn.Module):
    def __init__(self, dim=512, heads=8, layers=4, dropout=0.1):
        super().__init__()
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed   = nn.Embedding(3, dim)   # 3 tokens: CLS, VIDEO, AUDIO
        enc_layer        = nn.TransformerEncoderLayer(
            d_model        = dim,
            nhead          = heads,
            dim_feedforward= dim * 4,
            dropout        = dropout,
            activation     = "gelu",
            batch_first    = True,
            norm_first     = True,     # Pre-LN: more stable training
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm        = nn.LayerNorm(dim)

    def forward(self, v_feat, a_feat):
        # v_feat, a_feat: both (B, 512)
        B   = v_feat.shape[0]
        cls = self.cls_token.expand(B, -1, -1)                        # (B,1,512)
        x   = torch.cat([cls, v_feat.unsqueeze(1), a_feat.unsqueeze(1)], dim=1)  # (B,3,512)
        pos = torch.arange(3, device=x.device)
        x   = x + self.pos_embed(pos).unsqueeze(0)                    # add position info
        out = self.norm(self.transformer(x))                           # (B, 3, 512)
        return out[:, 0, :]    # CLS token = cross-modal consistency   # (B, 512)


# ── 8D: Forensic Engine (final classifier) ───────────────────────────────────
class ForensicEngine(nn.Module):
    def __init__(self, embed_dim=512, rppg_dim=64):
        super().__init__()
        self.rppg_proj = nn.Sequential(
            nn.Linear(1, rppg_dim),
            nn.LayerNorm(rppg_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + rppg_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, fused, rppg):
        # fused: (B, 512),  rppg: (B, 1)
        rppg_feat = self.rppg_proj(rppg)                       # (B, 64)
        x         = torch.cat([fused, rppg_feat], dim=-1)      # (B, 576)
        return self.classifier(x).squeeze(-1)                   # (B,)


# ── 8E: Complete Model ────────────────────────────────────────────────────────
class DeepTraceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_enc   = VideoEncoder()
        self.audio_enc   = AudioEncoder()
        self.cross_modal = CrossModalTransformer()
        self.engine      = ForensicEngine()

    def forward(self, frames, audio, rppg):
        v_feat = self.video_enc(frames)
        a_feat = self.audio_enc(audio)
        fused  = self.cross_modal(v_feat, a_feat)
        return self.engine(fused, rppg)

# Build model
model = DeepTraceModel().to(DEVICE)

# Count what's trainable vs frozen
total      = sum(p.numel() for p in model.parameters())
trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen     = total - trainable

print(f"Total params:     {total:,}")
print(f"Trainable params: {trainable:,}   ← these get updated in Colab")
print(f"Frozen params:    {frozen:,}   ← pretrained, not touched")


# ===========================================================================
# CELL 9 — Optimizer + Scheduler + Loss
# ===========================================================================
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Different learning rates:
# Trainable heads need lr=1e-4
# (frozen backbones have lr=0 effectively since requires_grad=False)
optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr           = 1e-4,
    weight_decay = 1e-2,
    betas        = (0.9, 0.999),
)

# CosineAnnealingLR: starts at lr=1e-4, smoothly decays to 0 over 20 epochs
scheduler  = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)

# BCELoss for binary classification (REAL=0, FAKE=1)
criterion  = nn.BCELoss()

# Class weights for imbalanced dataset (if more fakes than reals)
# If balanced, keep as above. If imbalanced, use BCEWithLogitsLoss + pos_weight

print("Optimizer ready. LR:", optimizer.param_groups[0]["lr"])


# ===========================================================================
# CELL 10 — Training + Validation Functions
# ===========================================================================
from sklearn.metrics import accuracy_score, roc_auc_score

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses, all_preds, all_labels = [], [], []

    for batch in loader:
        frames = batch["frames"].to(device)   # (B, T, 3, 224, 224)
        audio  = batch["audio"].to(device)    # (B, 80000)
        rppg   = batch["rppg"].to(device)     # (B, 1)
        labels = batch["label"].to(device)    # (B,)

        optimizer.zero_grad()

        preds  = model(frames, audio, rppg)   # (B,)
        loss   = criterion(preds, labels)

        loss.backward()

        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        losses.append(loss.item())
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = float(np.mean(losses))
    acc      = accuracy_score(all_labels, [p > 0.5 for p in all_preds])
    return avg_loss, acc


def validate(model, loader, criterion, device):
    model.eval()
    losses, all_preds, all_labels = [], [], []

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            audio  = batch["audio"].to(device)
            rppg   = batch["rppg"].to(device)
            labels = batch["label"].to(device)

            preds  = model(frames, audio, rppg)
            loss   = criterion(preds, labels)

            losses.append(loss.item())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = float(np.mean(losses))
    acc      = accuracy_score(all_labels, [p > 0.5 for p in all_preds])
    try:
        auc  = roc_auc_score(all_labels, all_preds)
    except Exception:
        auc  = 0.0

    return avg_loss, acc, auc


print("Train/val functions ready")


# ===========================================================================
# CELL 11 — MAIN TRAINING LOOP (run this and wait ~4-6 hours)
# ===========================================================================
EPOCHS   = 20
best_auc = 0.0
history  = {
    "train_loss": [], "train_acc": [],
    "val_loss"  : [], "val_acc"  : [], "val_auc": []
}

print("="*60)
print("Starting training...")
print(f"Epochs: {EPOCHS} | Device: {DEVICE}")
print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
print("="*60)

for epoch in range(1, EPOCHS + 1):

    # ── Train ────────────────────────────────────────────────────────────────
    train_loss, train_acc = train_one_epoch(
        model, train_loader, optimizer, criterion, DEVICE
    )

    # ── Validate ─────────────────────────────────────────────────────────────
    val_loss, val_acc, val_auc = validate(
        model, val_loader, criterion, DEVICE
    )

    scheduler.step()

    # ── Log ──────────────────────────────────────────────────────────────────
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_auc"].append(val_auc)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% AUC: {val_auc:.4f}")

    # ── Save best model ───────────────────────────────────────────────────────
    if val_auc > best_auc:
        best_auc = val_auc
        torch.save({
            "epoch"      : epoch,
            "val_auc"    : val_auc,
            "val_acc"    : val_acc,
            "video_enc"  : model.video_enc.state_dict(),
            "audio_enc"  : model.audio_enc.state_dict(),
            "cross_modal": model.cross_modal.state_dict(),
            "engine"     : model.engine.state_dict(),
        }, WEIGHTS_PATH)
        print(f"  ✓ Best model saved! AUC={val_auc:.4f}")

    # ── Save checkpoint every 5 epochs (safety backup) ───────────────────────
    if epoch % 5 == 0:
        ckpt = f"{SAVE_DIR}/checkpoint_epoch{epoch:02d}.pth"
        torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt)
        print(f"  ✓ Checkpoint saved: {ckpt}")

print("\n" + "="*60)
print(f"Training complete! Best Val AUC: {best_auc:.4f}")
print(f"Weights saved to: {WEIGHTS_PATH}")
print("="*60)


# ===========================================================================
# CELL 12 — Plot Training Curves
# ===========================================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Loss curve
axes[0].plot(history["train_loss"], label="Train Loss", color="#e74c3c")
axes[0].plot(history["val_loss"],   label="Val Loss",   color="#3498db")
axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")

# Accuracy curve
axes[1].plot([v*100 for v in history["train_acc"]], label="Train Acc", color="#e74c3c")
axes[1].plot([v*100 for v in history["val_acc"]],   label="Val Acc",   color="#3498db")
axes[1].set_title("Accuracy (%)"); axes[1].legend(); axes[1].set_xlabel("Epoch")

# AUC curve
axes[2].plot(history["val_auc"], label="Val AUC", color="#2ecc71")
axes[2].axhline(y=0.9, color="orange", linestyle="--", label="Target 0.9")
axes[2].set_title("AUC Score"); axes[2].legend(); axes[2].set_xlabel("Epoch")

plt.tight_layout()
plot_path = f"{SAVE_DIR}/training_curves.png"
plt.savefig(plot_path, dpi=120)
plt.show()
print("Plot saved to:", plot_path)


# ===========================================================================
# CELL 13 — Test on a Single Video (sanity check)
# ===========================================================================
import random

# Pick a random video from val set to test
sample = random.choice(val_ds.samples)
test_path, true_label = sample
print(f"Testing on: {os.path.basename(test_path)}")
print(f"True label: {'FAKE' if true_label == 1 else 'REAL'}")

model.eval()
frames, audio, rppg = load_sample(test_path)
frames = frames.unsqueeze(0).to(DEVICE)     # (1, T, 3, 224, 224)
audio  = audio.unsqueeze(0).to(DEVICE)      # (1, 80000)
rppg   = rppg.unsqueeze(0).to(DEVICE)       # (1, 1)

with torch.no_grad():
    prob = model(frames, audio, rppg).item()

predicted = "FAKE" if prob > 0.5 else "REAL"
correct   = "✓ CORRECT" if predicted == ("FAKE" if true_label==1 else "REAL") else "✗ WRONG"

print(f"Predicted:  {predicted} ({prob*100:.1f}% fake probability)")
print(f"Result:     {correct}")
print(f"rPPG score: {rppg.item():.4f}")


# ===========================================================================
# CELL 14 — Download Weights to Local Machine
# ===========================================================================
# Option A: Download directly to your laptop from Colab
from google.colab import files
files.download(WEIGHTS_PATH)
print("Download started — check your browser downloads folder")

# Option B: Weights are already in Google Drive at:
print(f"\nAlso available in Drive: {WEIGHTS_PATH}")
print("Put deeptrace_weights.pth in your project's models/ folder")
print("Then run: python backend/main.py")
