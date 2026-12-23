"""Decide where to cut the take and which camera to ask for."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .media import frames, probe
from .score import motion_energy

# name: (plain-language camera, CrossView vocabulary)
ANGLES = {
    "front": (
        "moved about 50 degrees around the subject to their front, eye level, medium shot from the waist up, "
        "50mm lens, so the face is seen almost head-on",
        "to the left, same height, same distance",
    ),
    "left": (
        "about 30 degrees to the left around the subject, eye level, medium shot",
        "to the left, same height, same distance",
    ),
    "right": (
        "about 30 degrees to the right around the subject, eye level, medium shot",
        "to the right, same height, same distance",
    ),
    "high": (
        "high in the corner of the room, looking down at about 40 degrees, wide shot, 28mm lens",
        "slightly to the right, higher, further",
    ),
    "low": (
        "on the floor right in front of the subject, looking steeply up, so the ceiling is behind the head, 24mm lens",
        "slightly to the left, lower, same distance",
    ),
    "overhead": (
        "directly above the subject, looking straight down at the top of the head and the floor, 28mm lens",
        "same angle, higher, same distance",
    ),
    "close": (
        "on the opposite side of the subject at eye level, tight close-up of the face, 85mm lens, so the other half "
        "of the room is behind the head",
        "slightly to the left, same height, closer",
    ),
    "wide": (
        "a few steps back and slightly to the side, eye level, full-body wide shot",
        "slightly to the right, same height, further",
    ),
}
DEFAULT_ANGLES = ["high", "overhead", "low", "close"]


@dataclass
class Slice:
    index: int
    start: float
    length: float
    angles: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def cut_points(energy: np.ndarray, fps: float, duration: float, lo: float = 4.0, hi: float = 6.0) -> list[float]:
    """Cut every 4 to 6 seconds, at the calmest moment in each window."""
    cuts, t = [0.0], 0.0
    while duration - t > hi:
        a, b = t + lo, min(t + hi, duration - lo)
        if b <= a:
            cuts.append((t + duration) / 2)
            break
        i, j = int(a * fps), max(int(a * fps) + 1, int(b * fps))
        w = energy[i:j]
        t = (i + int(np.argmin(w))) / fps if len(w) else a
        cuts.append(t)
    return cuts + [duration]


def make_plan(video: str | Path, angles: list[str] | None = None, per_slice: int = 1, fps: float = 12.0) -> list[Slice]:
    angles = angles or DEFAULT_ANGLES
    unknown = [a for a in angles if a not in ANGLES]
    if unknown:
        raise ValueError(f"unknown angle {', '.join(unknown)}. Choose from {', '.join(ANGLES)}")
    dur = probe(video)["duration"]
    c = cut_points(motion_energy(frames(video, fps, 320)), fps, dur)
    per = min(per_slice, len(angles))
    return [
        Slice(i, round(a, 3), round(b - a, 3), [angles[(i * per + k) % len(angles)] for k in range(per)])
        for i, (a, b) in enumerate(zip(c, c[1:]))
    ]


def windows(length: float, n: int, anchor: float = 0.0) -> list[tuple[float, float]]:
    """Equal share of a slice for each of its n cameras, after an optional opening on the source camera."""
    d = (length - anchor) / n
    return [(round(anchor + d * k, 3), round(anchor + d * (k + 1), 3)) for k in range(n)]


def prompt(angles: list[str], length: float, subject: str = "", anchor: float = 0.0) -> str:
    """Plain-language request. Several cameras become one take with hard cuts at known times."""
    keep = f"Keep {subject} exactly the same" if subject else "Keep every person exactly the same"
    shots = [
        f"{a:.1f}-{b:.1f}s: new camera, {ANGLES[name][0]}. The performance continues without a pause."
        for name, (a, b) in zip(angles, windows(length, len(angles), anchor))
    ]
    if anchor:
        shots.insert(0, f"0.0-{anchor:.1f}s: the same camera as video 1.")
    return (
        f"Reshoot this {length:.1f}-second clip as a multi-camera edit. {keep}: face, hair, clothes, objects, "
        "and the timing and rhythm of every movement. Keep the same place and the same light.\n"
        + "\nHard cut.\n".join(shots)
        + "\nEvery new camera stands in a clearly different place from video 1 and is locked off. "
        "Real speed. No on-screen text, no logo."
    )


def crossview_prompt(angle: str) -> str:
    return f"crossview. new camera angle: {ANGLES[angle][1]}."
