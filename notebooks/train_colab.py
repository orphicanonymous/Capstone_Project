# =============================================================================
# DEEP TRACE — Google Colab Training Notebook
# Run this in Google Colab (Runtime > Change runtime type > GPU T4)
# After training, weights are saved to Google Drive.
# =============================================================================

# ── CELL 1: Check GPU & Mount Drive ──────────────────────────────────────────
import torch
print("GPU available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

from google.colab import drive
drive.mount("/content/drive")
SAVE_PATH = "/content/drive/MyDrive/deeptrace_weights.pth"
print("Weights will be saved to:", SAVE_PATH)

# ── CELL 2: Install Dependencies ─────────────────────────────────────────────
# !pip install timm transformers torch torchvision torchaudio librosa opencv-python-headless scipy --quiet

# ── CELL 3: Imports ───────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms as T
import numpy as np
import cv2
import librosa
import os
import json
from pathlib import Path
from tqdm import tqdm

import timm
from transformers import ViTModel, Wav2Vec2Model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", DEVICE)

# ── CELL 4: Model Definitions ─────────────────────────────────────────────────

class VideoEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.xception = timm.create_model("xception", pretrained=True, num_classes=0)
        for p in self.xception.parameters():
            p.requires_grad = False          # freeze backbone
        self.xception_proj = nn.Sequential(
            nn.Linear(2048, out_dim), nn.LayerNorm(out_dim), nn.ReLU()
        )
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")
        for p in self.vit.parameters():
            p.requires_grad = False          # freeze backbone
        self.vit_proj = nn.Sequential(
            nn.Linear(768, out_dim), nn.LayerNorm(out_dim), nn.ReLU()
        )
        self.fusion = nn.Linear(out_dim * 2, out_dim)

    def forward(self, frames):
        B, T, C, H, W = frames.shape
        flat    = frames.view(B * T, C, H, W)
        xc_feat = self.xception(flat)
        xc_feat = self.xception_proj(xc_feat).view(B, T, -1).mean(1)
        mid     = frames[:, T // 2]
        vit_out = self.vit(pixel_values=mid).last_hidden_state[:, 0]
        vit_feat= self.vit_proj(vit_out)
        return self.fusion(torch.cat([xc_feat, vit_feat], dim=-1))


class AudioEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        for p in self.wav2vec.parameters():
            p.requires_grad = False          # freeze backbone
        self.proj = nn.Sequential(
            nn.Linear(768, out_dim), nn.LayerNorm(out_dim), nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, audio):
        out = self.wav2vec(audio).last_hidden_state
        out = self.proj(out)
        out = self.pool(out.permute(0, 2, 1)).squeeze(-1)
        return out


class CrossModalTransformer(nn.Module):
    def __init__(self, dim=512, heads=8, layers=4):
        super().__init__()
        self.cls_token   = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed   = nn.Embedding(3, dim)
        enc_layer        = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim*4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm        = nn.LayerNorm(dim)

    def forward(self, v_feat, a_feat):
        B   = v_feat.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, v_feat.unsqueeze(1), a_feat.unsqueeze(1)], dim=1)
        pos = torch.arange(3, device=x.device)
        x   = x + self.pos_embed(pos).unsqueeze(0)
        out = self.norm(self.transformer(x))
        return out[:, 0, :]


class ForensicEngine(nn.Module):
    def __init__(self, embedding_dim=512, rppg_dim=64):
        super().__init__()
        self.rppg_proj = nn.Sequential(
            nn.Linear(1, rppg_dim), nn.LayerNorm(rppg_dim), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim + rppg_dim, 256),
            nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, fused, rppg):
        rppg_feat = self.rppg_proj(rppg)
        x = torch.cat([fused, rppg_feat], dim=-1)
        return self.classifier(x).squeeze(-1)


class DeepTraceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_enc   = VideoEncoder()
        self.audio_enc   = AudioEncoder()
        self.cross_modal = CrossModalTransformer()
        self.engine      = ForensicEngine()

    def forward(self, frames, audio, rppg):
        v     = self.video_enc(frames)
        a     = self.audio_enc(audio)
        fused = self.cross_modal(v, a)
        return self.engine(fused, rppg)

print("Models defined OK")

# ── CELL 5: rPPG Utility ──────────────────────────────────────────────────────
from scipy.signal import butter, filtfilt

def compute_rppg_score(frames, fps=30):
    greens = []
    for frame in frames:
        h, w = frame.shape[:2]
        roi  = frame[int(h*0.05):int(h*0.25), int(w*0.3):int(w*0.7)]
        if roi.size > 0:
            greens.append(float(roi[:, :, 1].mean()))
    if len(greens) < 10:
        return 0.0
    signal  = np.array(greens) - np.mean(greens)
    nyquist = fps / 2.0
    low, high = 0.7/nyquist, min(3.5/nyquist, 0.99)
    try:
        b, a     = butter(3, [low, high], btype="band")
        filtered = filtfilt(b, a, signal)
        score    = min(float(np.max(np.abs(np.fft.rfft(filtered))[1:])) / 50.0, 1.0)
    except Exception:
        score = 0.0
    return score

# ── CELL 6: Dataset ───────────────────────────────────────────────────────────
# IMPORTANT: Set these paths to where your datasets are stored in Drive

DATASET_ROOT = "/content/drive/MyDrive/datasets"   # ← change this
# Expected structure:
#   datasets/real/   → real video files (.mp4)
#   datasets/fake/   → fake/deepfake video files (.mp4)

TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def load_video_audio(path, max_frames=16, sr=16000):
    """Load video frames and audio from a video file."""
    cap     = cv2.VideoCapture(path)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step    = max(1, total // max_frames)
    frames  = []
    idx     = 0
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret: break
        if idx % step == 0:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype(np.uint8))
        idx += 1
    cap.release()
    while len(frames) < max_frames:
        frames.append(frames[-1] if frames else np.zeros((224,224,3), dtype=np.uint8))
    frames = frames[:max_frames]

    # Audio: use librosa with audio-only decode
    try:
        import subprocess, tempfile
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg","-i",path,"-ar",str(sr),"-ac","1","-vn",tmp,"-y"],
                       capture_output=True, timeout=20)
        wav, _ = librosa.load(tmp, sr=sr, duration=5.0)
        os.remove(tmp)
    except Exception:
        wav = np.zeros(sr * 5, dtype=np.float32)

    target = sr * 5
    wav    = np.pad(wav, (0, max(0, target-len(wav))))[:target]

    rppg   = compute_rppg_score(np.array(frames))

    frame_tensors = torch.stack([TRANSFORM(f) for f in frames])  # (T, 3, 224, 224)
    audio_tensor  = torch.tensor(wav, dtype=torch.float32)        # (80000,)
    rppg_tensor   = torch.tensor([[rppg]], dtype=torch.float32)   # (1, 1)

    return frame_tensors, audio_tensor, rppg_tensor


class DeepFakeDataset(Dataset):
    def __init__(self, root, max_frames=16, max_per_class=500):
        self.samples = []
        real_dir = os.path.join(root, "real")
        fake_dir = os.path.join(root, "fake")

        for f in list(Path(real_dir).glob("*.mp4"))[:max_per_class]:
            self.samples.append((str(f), 0))  # 0 = REAL
        for f in list(Path(fake_dir).glob("*.mp4"))[:max_per_class]:
            self.samples.append((str(f), 1))  # 1 = FAKE

        import random
        random.shuffle(self.samples)
        print(f"Dataset: {len(self.samples)} samples total")
        self.max_frames = max_frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            frames, audio, rppg = load_video_audio(path, self.max_frames)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            frames = torch.zeros(self.max_frames, 3, 224, 224)
            audio  = torch.zeros(80000)
            rppg   = torch.zeros(1, 1)
        return frames, audio, rppg, torch.tensor(label, dtype=torch.float32)

# ── CELL 7: Training Setup ────────────────────────────────────────────────────
model = DeepTraceModel().to(DEVICE)

# Only train the trainable parts (backbones are frozen above)
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")

optimizer = AdamW(trainable, lr=1e-4, weight_decay=1e-2)
criterion = nn.BCELoss()

dataset   = DeepFakeDataset(DATASET_ROOT, max_frames=16)
train_size= int(0.8 * len(dataset))
val_size  = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

scheduler = CosineAnnealingLR(optimizer, T_max=20)

print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

# ── CELL 8: Training Loop ─────────────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    correct, total, losses = 0, 0, []
    with torch.no_grad():
        for frames, audio, rppg, labels in loader:
            frames = frames.to(DEVICE)
            audio  = audio.to(DEVICE)
            rppg   = rppg.squeeze(1).to(DEVICE)
            labels = labels.to(DEVICE)
            preds  = model(frames, audio, rppg)
            losses.append(criterion(preds, labels).item())
            correct += ((preds > 0.5).float() == labels).sum().item()
            total   += labels.size(0)
    return np.mean(losses), correct / total


EPOCHS    = 20
best_acc  = 0.0
history   = {"train_loss":[], "val_loss":[], "val_acc":[]}

for epoch in range(EPOCHS):
    model.train()
    train_losses = []

    for frames, audio, rppg, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        frames = frames.to(DEVICE)
        audio  = audio.to(DEVICE)
        rppg   = rppg.squeeze(1).to(DEVICE)   # (B, 1)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        preds = model(frames, audio, rppg)
        loss  = criterion(preds, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(loss.item())

    scheduler.step()
    val_loss, val_acc = evaluate(model, val_loader)

    history["train_loss"].append(np.mean(train_losses))
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(f"Epoch {epoch+1:02d} | Train Loss: {np.mean(train_losses):.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.1f}%")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            "video_enc"  : model.video_enc.state_dict(),
            "audio_enc"  : model.audio_enc.state_dict(),
            "cross_modal": model.cross_modal.state_dict(),
            "engine"     : model.engine.state_dict(),
            "epoch"      : epoch,
            "val_acc"    : val_acc,
        }, SAVE_PATH)
        print(f"  ✓ Best model saved! Val Acc: {val_acc*100:.1f}%")

print(f"\nTraining complete. Best val accuracy: {best_acc*100:.1f}%")
print(f"Weights saved to: {SAVE_PATH}")

# ── CELL 9: Plot Training Curves ──────────────────────────────────────────────
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["train_loss"], label="Train Loss")
ax1.plot(history["val_loss"],   label="Val Loss")
ax1.set_title("Loss Curves"); ax1.legend(); ax1.set_xlabel("Epoch")

ax2.plot([v*100 for v in history["val_acc"]], color="green", label="Val Accuracy")
ax2.set_title("Validation Accuracy"); ax2.legend()
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")

plt.tight_layout()
plt.savefig("/content/drive/MyDrive/deeptrace_training_curves.png")
plt.show()
print("Training curves saved.")

# ── CELL 10: Quick Inference Test ─────────────────────────────────────────────
# Test the trained model on a single video

TEST_VIDEO = "/content/drive/MyDrive/test_video.mp4"   # ← put any video here

if os.path.exists(TEST_VIDEO):
    model.eval()
    frames, audio, rppg = load_video_audio(TEST_VIDEO)
    frames = frames.unsqueeze(0).to(DEVICE)  # add batch dim
    audio  = audio.unsqueeze(0).to(DEVICE)
    rppg   = rppg.to(DEVICE)

    with torch.no_grad():
        prob = model(frames, audio, rppg).item()

    verdict = "FAKE" if prob > 0.5 else "REAL"
    print(f"\nTest result: {verdict} ({prob*100:.1f}% fake probability)")
else:
    print("Put a test video at:", TEST_VIDEO)
