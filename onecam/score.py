"""Grade one generated take against the real footage it came from.

Four questions, each with its own number:
  identity   is this still the same person?          (YuNet + SFace, cosine)
  sync       does the body move at the same moment?  (motion-energy correlation and lag)
  angle      did the camera really move?             (planar match against the source)
  steady     is it one shot, without a jump or cut?  (largest frame-to-frame jump)
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .media import fetch, frames, probe

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "face_detection_yunet",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        "face_recognition_sface",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}

# SFace's published same-person threshold for cosine similarity.
SAME_PERSON = 0.363


@dataclass
class Limits:
    identity: float = SAME_PERSON
    lag: float = 0.20
    angle: float = 0.60
    jump: float = 9.0


@dataclass
class Score:
    take: str
    identity: float | None = None
    faces_source: int = 0
    faces_take: int = 0
    sync: float | None = None
    lag: float | None = None
    chance: float = 1.0
    angle: float = 0.0
    jump: float = 0.0
    duration_gap: float = 0.0
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """pass: every check that applies is fine. check: a person should look. reject: something is wrong."""
        return "reject" if self.problems else "check" if self.notes else "pass"

    def to_dict(self) -> dict:
        return {**asdict(self), "verdict": self.verdict}


def model_dir() -> Path:
    return Path(os.environ.get("ONECAM_MODELS", Path.home() / ".cache" / "onecam"))


def fetch_models() -> dict[str, Path]:
    out = {}
    for name, (folder, sha) in MODELS.items():
        p = model_dir() / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            data = fetch(f"{ZOO}/{folder}/{name}", limit_mb=60, timeout=60)
            if hashlib.sha256(data).hexdigest() != sha:
                raise RuntimeError(f"checksum mismatch for {name}, not saved")
            p.write_bytes(data)
        out[folder] = p
    return out


def embed_faces(clip: np.ndarray, min_score: float = 0.8) -> list[list[np.ndarray]]:
    """Face embeddings for each frame, largest face first."""
    m = fetch_models()
    h, w = clip.shape[1:3]
    det = cv2.FaceDetectorYN.create(str(m["face_detection_yunet"]), "", (w, h), min_score)
    rec = cv2.FaceRecognizerSF.create(str(m["face_recognition_sface"]), "")
    out = []
    for f in clip:
        _, found = det.detect(f)
        found = [] if found is None else sorted(found, key=lambda b: -b[2] * b[3])
        vecs = []
        for b in found:
            v = rec.feature(rec.alignCrop(f, b)).ravel()
            vecs.append(v / (np.linalg.norm(v) + 1e-9))
        out.append(vecs)
    return out


def identity(src: list[list[np.ndarray]], take: list[list[np.ndarray]]) -> float | None:
    """Median over take frames of the worst-matching visible face. None when either side has no face."""
    bank = [v for fr in src for v in fr]
    seen = [fr for fr in take if fr]
    if not bank or not seen:
        return None
    b = np.stack(bank)
    return float(np.median([min(float((b @ v).max()) for v in fr) for fr in seen]))


def motion_energy(clip: np.ndarray) -> np.ndarray:
    """How much the scene moves in each step, after removing the camera's own motion."""
    g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0) for f in clip]
    e = []
    for a, b in zip(g, g[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        fl = fl - np.median(fl, axis=(0, 1))
        mag = np.hypot(fl[..., 0], fl[..., 1])
        e.append(float(np.percentile(mag, 95)))
    return np.array(e)


def _curve(x: np.ndarray) -> np.ndarray:
    return np.log(np.convolve(np.pad(x, 1, "edge"), np.ones(3) / 3, "valid") + 0.1)


def _best(a: np.ndarray, b: np.ndarray, reach: int) -> tuple[float, int]:
    n, res = len(a), {}
    for lag in range(-reach, reach + 1):
        x, y = (a[: n - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: n + lag])
        if len(x) >= max(8, n // 2) and x.std() > 1e-6 and y.std() > 1e-6:
            res[lag] = float(np.corrcoef(x, y)[0, 1])
    if not res:
        return 0.0, 0
    top = max(res.values())
    lag = min((k for k, v in res.items() if v >= top - 0.03), key=abs)  # ties go to the smallest lag
    return res[lag], lag


@lru_cache(maxsize=64)
def chance(n: int, reach: int) -> float:
    """The correlation two unrelated movements reach 5% of the time in a shot this short."""
    rng = np.random.default_rng(0)
    return float(
        np.percentile(
            [
                _best(_curve(np.exp(rng.normal(0, 0.4, n))), _curve(np.exp(rng.normal(0, 0.4, n))), reach)[0]
                for _ in range(400)
            ],
            95,
        )
    )


def sync(src: np.ndarray, take: np.ndarray, fps: float, max_lag: float = 0.6) -> tuple[float, float, float]:
    """Correlation of the two motion curves, the lag in seconds, and the level that chance alone reaches."""
    n = min(len(src), len(take))
    reach = int(max_lag * fps)
    if n < 8:
        return 0.0, 0.0, 1.0
    c, lag = _best(_curve(src[:n]), _curve(take[:n]), reach)
    return c, lag / fps, chance(n, reach)


def angle_change(src: np.ndarray, take: np.ndarray) -> float:
    """0 means the take is only a crop or zoom of the source, 1 means nothing lines up on a flat warp."""
    sift = cv2.SIFT_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    vals = []
    for i in np.linspace(0, min(len(src), len(take)) - 1, 5).astype(int):
        ka, da = sift.detectAndCompute(src[i], None)
        kb, db = sift.detectAndCompute(take[i], None)
        if da is None or db is None or len(ka) < 20 or len(kb) < 20:
            continue
        good = [m[0] for m in bf.knnMatch(db, da, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        inl = 0
        if len(good) >= 8:
            p = np.float32([kb[m.queryIdx].pt for m in good])
            q = np.float32([ka[m.trainIdx].pt for m in good])
            _, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3.0)
            inl = 0 if mask is None else int(mask.sum())
        vals.append(1 - min(1.0, inl / (0.25 * len(kb))))
    return float(np.median(vals)) if vals else 1.0


def biggest_jump(clip: np.ndarray) -> float:
    """Largest frame-to-frame change divided by the typical one. A hidden cut is a tall spike."""
    s = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54)) for f in clip]).astype(np.float32)
    d = np.abs(np.diff(s, axis=0)).mean(axis=(1, 2))
    return float(d.max() / max(float(np.median(d)), 0.5)) if len(d) else 0.0


def find_cuts(take: str | Path, expected: list[float], fps: float = 24.0, edge: float = 0.4) -> list[float]:
    """Where the take really cuts. Models often cut earlier or later than asked, so search all of it.

    Returns one time for each expected cut, in order. When a clear cut is missing, the asked time is kept.
    """
    if not expected:
        return []
    clip = frames(take, fps, 160)
    d = np.abs(np.diff(clip.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))
    floor = max(6 * float(np.median(d)), 8.0)
    near = int(edge * fps)
    spikes = [i for i in range(near, len(d) - near) if d[i] >= floor and d[i] == d[max(0, i - near) : i + near + 1].max()]
    found = sorted((i + 1) / fps for i in sorted(spikes, key=lambda i: -d[i])[: len(expected)])
    if len(found) == len(expected):
        return [round(t, 3) for t in found]
    out = list(expected)
    for t in found:
        k = min(range(len(expected)), key=lambda k: abs(expected[k] - t))
        out[k] = round(t, 3)
    return sorted(out)


def score(
    source: str | Path,
    take: str | Path,
    limits: Limits | None = None,
    fps: float = 12.0,
    window: tuple[float, float] | None = None,
) -> Score:
    """Grade a take, or only the part of it inside `window` seconds, against the same part of the source."""
    lim = limits or Limits()
    a, b = frames(source, fps), frames(take, fps)
    s = Score(take=str(take))
    if window:
        # Step one sample inside each edge so a cut on the edge is not counted.
        i, j = int(np.ceil(window[0] * fps)) + (window[0] > 0), int(np.floor(window[1] * fps)) - 1
        a, b = a[i:j], b[i:j]
        if len(b) < 8 or len(a) < 8:
            s.problems.append("shot is too short to check")
            return s
    s.duration_gap = round(probe(take)["duration"] - probe(source)["duration"], 3)

    step = max(1, round(fps / 3))
    fa, fb = embed_faces(a[::step]), embed_faces(b[::step])
    s.faces_source = int(np.median([len(x) for x in fa]))
    s.faces_take = int(np.median([len(x) for x in fb]))
    ident = identity(fa, fb)
    s.identity = None if ident is None else round(ident, 3)

    s.sync, s.lag, s.chance = (round(x, 3) for x in sync(motion_energy(a), motion_energy(b), fps))
    # A mirrored copy is not a new camera either.
    s.angle = round(min(angle_change(a, b), angle_change(a, b[:, :, ::-1].copy())), 3)
    s.jump = round(biggest_jump(b), 2)

    if s.identity is None:
        s.notes.append("no face in view, identity not checked")
    elif s.identity < lim.identity:
        s.problems.append(f"face does not match ({s.identity:.2f}, needs {lim.identity:.2f})")
    if s.sync < s.chance:
        s.notes.append(f"timing is unclear ({s.sync:.2f}, chance reaches {s.chance:.2f}), watch it next to the source")
    elif abs(s.lag) > lim.lag:
        s.problems.append(f"movement is {s.lag:+.2f}s off")
    if s.angle < lim.angle:
        s.problems.append(f"camera barely moved ({s.angle:.2f}, needs {lim.angle:.2f})")
    if s.jump > lim.jump:
        s.problems.append(f"sudden jump inside the shot ({s.jump:.1f}x normal)")
    if s.duration_gap < -0.5:
        s.problems.append(f"take is {-s.duration_gap:.2f}s too short")
    return s
