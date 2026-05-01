# Deep Trace — Training Implementation Guide

## What happens in each Colab cell

| Cell | What it does | Time |
|------|-------------|------|
| 1 | Check GPU + mount Drive | 30 sec |
| 2 | Install packages | 3 min |
| 3 | Download dataset via Kaggle | 5-10 min |
| 4 | Organize real/ fake/ folders | 1 min |
| 5 | rPPG utility (no training) | instant |
| 6 | Video + audio loader | instant |
| 7 | Dataset class | instant |
| 8 | Model definitions | 3-4 min (downloads weights) |
| 9 | Optimizer setup | instant |
| 10 | Train/val functions | instant |
| **11** | **Main training loop** | **4-6 hours** |
| 12 | Plot curves | 1 min |
| 13 | Test single video | 1 min |
| 14 | Download weights | 1 min |

## After training

1. `deeptrace_weights.pth` downloads to your laptop
2. Put it in `deeptrace/models/` folder
3. Run `cd backend && python main.py`
4. Run `cd frontend && npm run dev`
5. Open http://localhost:3000 — done!
