import cv2
import numpy as np
import torch
import subprocess
import os
import librosa


def extract_frames(video_path: str, max_frames: int = 32) -> np.ndarray:
    """Extract evenly-spaced frames from video, resize to 224x224 RGB."""
    cap         = cv2.VideoCapture(video_path)
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step        = max(1, total // max_frames)
    frames      = []
    idx         = 0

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

    # Pad if video is very short
    while len(frames) < max_frames:
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))

    return np.array(frames[:max_frames])  # (T, 224, 224, 3)


def extract_audio(video_path: str, sr: int = 16000) -> torch.Tensor:
    """Extract audio track from video and return as waveform tensor."""
    audio_path = video_path.replace(os.path.splitext(video_path)[-1], "_audio.wav")

    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-ar", str(sr), "-ac", "1",
             "-vn", audio_path, "-y"],
            capture_output=True, timeout=30
        )
        if os.path.exists(audio_path):
            waveform, _ = librosa.load(audio_path, sr=sr, duration=10.0)
            os.remove(audio_path)
        else:
            waveform = np.zeros(sr * 5, dtype=np.float32)
    except Exception:
        waveform = np.zeros(sr * 5, dtype=np.float32)

    # Pad or trim to exactly 5 seconds
    target_len = sr * 5
    if len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)))
    else:
        waveform = waveform[:target_len]

    return torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)  # (1, 80000)
