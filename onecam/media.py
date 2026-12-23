"""Small ffmpeg and OpenCV helpers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def run(args: list[str]) -> None:
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed: {p.stderr.strip()[-600:]}")


def probe(path: str | Path) -> dict:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], capture_output=True, text=True
    )
    if p.returncode:
        raise RuntimeError(f"cannot read {path}: {p.stderr.strip()}")
    d = json.loads(p.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise RuntimeError(f"{path} has no video stream")
    n, m = (int(x) for x in v["avg_frame_rate"].split("/"))
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": n / m if m else 0.0,
        "duration": float(d["format"]["duration"]),
        "audio": any(s["codec_type"] == "audio" for s in d["streams"]),
    }


def cut(src: str | Path, start: float, length: float, out: str | Path, height: int | None = None) -> Path:
    """Frame-accurate cut without audio. `height` scales down, never up."""
    vf = [] if height is None else ["-vf", f"scale=-2:'min({height},ih)'"]
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(src),
            "-t",
            f"{length:.3f}",
            *vf,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    )
    return Path(out)


def frames(path: str | Path, fps: float, width: int = 640) -> np.ndarray:
    """Sample frames at a fixed rate by timestamp, so clips with different fps line up."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out, i, k = [], 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i / native + 1e-6 >= k / fps:
            h, w = f.shape[:2]
            out.append(cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA))
            k += 1
        i += 1
    cap.release()
    if not out:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(out)
