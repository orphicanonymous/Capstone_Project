# Deep Trace — Setup & Run Guide

## Project Structure
```
deeptrace/
├── backend/          ← FastAPI Python server
├── frontend/         ← React web app
├── models/           ← Put trained weights here (deeptrace_weights.pth)
└── notebooks/        ← Google Colab training script
```

---

## STEP 1: Train on Google Colab (one-time, ~6 hours)

1. Go to https://colab.research.google.com
2. Runtime > Change runtime type > **T4 GPU**
3. Create a new notebook
4. Copy-paste the contents of `notebooks/train_colab.py` — each `# ── CELL N ──` block is one Colab cell
5. In Cell 6, set `DATASET_ROOT` to your dataset folder in Google Drive
6. Run all cells top to bottom
7. Weights auto-save to `/content/drive/MyDrive/deeptrace_weights.pth`
8. Download `deeptrace_weights.pth` and put it in the `models/` folder

### Dataset Setup in Google Drive
```
MyDrive/
└── datasets/
    ├── real/    ← put real video .mp4 files here
    └── fake/    ← put deepfake video .mp4 files here
```

**Where to get datasets:**
- FaceForensics++: https://github.com/ondyari/FaceForensics
- Celeb-DF:        https://github.com/yuezunli/celeb-deepfakeforensics
- ASVspoof:        https://www.asvspoof.org

---

## STEP 2: Run Backend (your laptop)

```bash
cd backend
pip install -r requirements.txt
python main.py
# Server starts at http://localhost:8000
```

Make sure `models/deeptrace_weights.pth` exists before starting.

---

## STEP 3: Run Frontend (your laptop)

```bash
cd frontend
npm install
npm run dev
# App opens at http://localhost:3000
```

---

## What Gets Trained vs What's Pretrained

| Component       | Status         | Notes                          |
|-----------------|----------------|--------------------------------|
| XceptionNet     | PRETRAINED     | Auto-downloads from timm       |
| ViT             | PRETRAINED     | Auto-downloads from HuggingFace|
| wav2vec 2.0     | PRETRAINED     | Auto-downloads from HuggingFace|
| Cross-Modal Transformer | TRAINED | Your custom layer — trains in Colab |
| Forensic Engine | TRAINED        | Small classifier — trains fast |
| rPPG module     | NO TRAINING    | Pure signal processing math    |

---

## Team Division of Work

| Member         | Task                                    |
|----------------|-----------------------------------------|
| Member 1       | Preprocessor + Dataset pipeline         |
| Member 2       | Video encoder + Colab training          |
| Member 3       | Audio encoder + Cross-Modal Transformer |
| Member 4       | rPPG module + Forensic engine           |
| Member 5       | React frontend + FastAPI integration    |

---

## Troubleshooting

**"No weights found" warning on startup:**
Run Colab training first, download weights, put in `models/` folder.

**Backend can't extract audio:**
Install ffmpeg: `sudo apt install ffmpeg` (Linux) or `brew install ffmpeg` (Mac)

**Slow inference:**
Normal on CPU — expect 20–40 seconds per video. GPU makes it ~3 seconds.
