import numpy as np
import cv2
import os


def generate_heatmap(frames: np.ndarray, file_id: str) -> str:
    """
    Generates a Grad-CAM style heatmap overlay on the middle frame.
    Saves to static/heatmaps/ and returns filename.

    In production: hook into ViT last layer gradients.
    Here: uses a simplified saliency approach for deployment.
    """
    os.makedirs("static/heatmaps", exist_ok=True)

    if frames is None or len(frames) == 0:
        return ""

    # Use middle frame as representative
    mid_frame = frames[len(frames) // 2].copy()  # (224, 224, 3) RGB

    # --- Simplified saliency: Laplacian edge + Gaussian blur heatmap ---
    gray      = cv2.cvtColor(mid_frame, cv2.COLOR_RGB2GRAY)
    lap       = cv2.Laplacian(gray, cv2.CV_64F)
    lap_abs   = np.abs(lap).astype(np.float32)

    # Focus on face center (where deepfakes typically fail)
    h, w      = lap_abs.shape
    mask      = _face_center_mask(h, w)
    heatmap   = lap_abs * mask

    # Normalize and blur
    heatmap   = cv2.GaussianBlur(heatmap, (21, 21), 0)
    heatmap   = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)
    heatmap   = (heatmap * 255).astype(np.uint8)

    # Apply colormap (JET: blue=low, red=high artifacts)
    colored   = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Overlay on original frame
    frame_bgr = cv2.cvtColor(mid_frame, cv2.COLOR_RGB2BGR)
    overlay   = cv2.addWeighted(frame_bgr, 0.55, colored, 0.45, 0)

    # Add label
    cv2.putText(overlay, "DEEP TRACE — Artifact Map",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)

    out_path  = f"static/heatmaps/{file_id}_heatmap.jpg"
    cv2.imwrite(out_path, overlay)
    return out_path


def _face_center_mask(h: int, w: int) -> np.ndarray:
    """Gaussian mask centered on face to weight artifacts in face region."""
    cy, cx     = h * 0.45, w * 0.50
    Y, X       = np.ogrid[:h, :w]
    dist       = np.sqrt(((Y - cy) / (h * 0.35))**2 + ((X - cx) / (w * 0.35))**2)
    mask       = np.exp(-dist**2 / 2.0).astype(np.float32)
    return mask
