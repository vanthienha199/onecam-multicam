"""Cut the passing shots together over the original, untouched sound."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .media import LOCAL, probe, run


@dataclass
class Shot:
    start: float  # seconds on the original timeline
    length: float
    camera: str  # "source" or an angle name
    file: str
    offset: float = 0.0  # where to start reading inside `file`

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Good:
    """A checked shot. `window` is the part of the slice it covers, or None when it covers all of it."""

    camera: str
    file: str
    window: tuple[float, float] | None = None


def edit_list(source: str, slices: list[dict], good: dict[int, list[Good]], open_on_source: float = 1.5) -> list[Shot]:
    """Every shot stays locked to its own time. Anything that did not pass stays on the real camera."""
    shots: list[Shot] = []
    for n, s in enumerate(slices):
        t0, length = s["start"], s["length"]
        g = good.get(s["index"], [])
        whole = [x for x in g if x.window is None]
        parts = [(x, x.window) for x in g if x.window]
        parts += [(x, (length * k / len(whole), length * (k + 1) / len(whole))) for k, x in enumerate(whole)]
        parts.sort(key=lambda x: x[1][0])
        t = min(open_on_source, parts[0][1][0] + (parts[0][1][1] - parts[0][1][0]) / 2) if n == 0 and parts else 0.0
        if t > 0:
            shots.append(Shot(t0, t, "source", source, t0))
        for x, (a, b) in parts:
            a, b = max(a, t), min(b, length)
            if a - t > 1e-3:
                shots.append(Shot(t0 + t, a - t, "source", source, t0 + t))
            if b - a > 1e-3:
                shots.append(Shot(t0 + a, b - a, x.camera, x.file, a))
                t = b
        if length - t > 1e-3:
            shots.append(Shot(t0 + t, length - t, "source", source, t0 + t))
    return shots


def render(source: str | Path, shots: list[Shot], out: str | Path) -> Path:
    p = probe(source)
    w, h, fps = p["width"] // 2 * 2, p["height"] // 2 * 2, p["fps"]
    args, chains = ["ffmpeg", "-v", "error", "-y"], []
    first, clock = 0, 0.0
    for i, s in enumerate(shots):
        # Count frames from the running clock so rounding never drifts the picture off the sound.
        clock += s.length
        last = round(clock * fps)
        args += [*LOCAL, "-i", str(Path(s.file).resolve())]
        chains.append(
            f"[{i}:v]trim=start={s.offset:.4f},setpts=PTS-STARTPTS,fps={fps:.6f},"
            f"tpad=stop_mode=clone:stop_duration=1,trim=end_frame={last - first},setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1,"
            f"format=yuv420p[v{i}]"
        )
        first = last
    args += [*LOCAL, "-i", str(Path(source).resolve())]
    graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(shots))) + f"concat=n={len(shots)}:v=1:a=0[v]"
    args += ["-filter_complex", graph, "-map", "[v]"]
    if p["audio"]:
        args += ["-map", f"{len(shots)}:a:0", "-c:a", "copy"]
    args += [
        "-frames:v",
        str(first),
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(Path(out).resolve()),
    ]
    run(args)
    return Path(out)
