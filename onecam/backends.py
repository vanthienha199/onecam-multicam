"""Places that can draw the new camera angle. Each one takes a clip and returns a clip."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from .media import fetch, probe
from .plan import ANGLES, crossview_prompt, prompt


def _download(url: str, out: Path) -> Path:
    out.write_bytes(fetch(url))
    return out


class LimitReached(RuntimeError):
    """No more generation is possible today. What is finished can still be cut."""


class Higgsfield:
    """Uses the logged-in `higgsfield` CLI and your plan credits. One request holds every camera of a slice."""

    unit = "credits"
    host = "Higgsfield"
    multi_shot = True
    anchor = 1.0  # Seedance holds on to the source view in its first shot, so give it that shot
    defaults = {"seedance_2_5": ["mode=omni_reference", "resolution=480p", "generate-audio=false"]}

    def __init__(self, model: str = "seedance_2_5", options: list[str] | None = None):
        if not shutil.which("higgsfield"):
            raise RuntimeError("the higgsfield CLI is not installed")
        self.model = model
        opts = dict(o.split("=", 1) for o in self.defaults.get(model, []) + (options or []))
        self.options = [w for k, v in opts.items() for w in (f"--{k}", v)]
        self._ids: dict[Path, str] = {}

    def _cli(self, *a: str) -> str:
        p = subprocess.run(["higgsfield", *a, "--json"], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"higgsfield: {(p.stderr or p.stdout).strip()[-400:]}")
        return p.stdout

    def _args(self, clip: Path, angles: list[str], subject: str) -> list[str]:
        if clip not in self._ids:
            self._ids[clip] = json.loads(self._cli("upload", "create", str(clip)))["id"]
        length = probe(clip)["duration"]
        return [
            self.model,
            *self.options,
            "--duration",
            str(max(4, math.ceil(length - 0.05))),
            "--video",
            self._ids[clip],
            "--prompt",
            prompt(angles, length, subject, self.anchor),
        ]

    def cost(self, clip: Path, angles: list[str], subject: str = "") -> float:
        return float(json.loads(self._cli("generate", "cost", *self._args(clip, angles, subject)))["credits"])

    def generate(self, clip: Path, angles: list[str], out: Path, subject: str = "", attempt: int = 0) -> Path:
        res = self._cli("generate", "create", *self._args(clip, angles, subject), "--wait", "--wait-timeout", "15m")
        urls = [u for u in re.findall(r'https://[^"\s]+\.mp4', res) if self._ids[clip] not in u]
        if not urls:
            raise RuntimeError(f"no video came back: {res[-400:]}")
        return _download(urls[-1], out)


class Fal:
    """Open weights on fal.ai: LTX-2.3 with the CrossView IC-LoRA by Cseti. Needs FAL_KEY."""

    unit = "USD"
    host = "fal.ai"
    multi_shot = False
    anchor = 0.0
    endpoint = "fal-ai/ltx-2.3-22b/reference-video-to-video/lora"
    lora = (
        "https://huggingface.co/Cseti/LTX2.3-22B_IC-LoRA-CrossView-Prompt/resolve/main/"
        "LTX2.3-22B_IC-LoRA-CrossView-Prompt_v0.9_13700.safetensors"
    )
    usd_per_megapixel = 0.001805

    def __init__(self, long_side: int = 768):
        self.long_side = long_side

    def _size(self, clip: Path) -> tuple[int, int, int]:
        p = probe(clip)
        k = self.long_side / max(p["width"], p["height"])
        w, h = (max(32, round(x * k / 32) * 32) for x in (p["width"], p["height"]))
        return w, h, round(p["duration"] * p["fps"])

    def cost(self, clip: Path, angles: list[str], subject: str = "") -> float:
        w, h, n = self._size(clip)
        return math.ceil(w * h * n / 1e6) * self.usd_per_megapixel

    def generate(self, clip: Path, angles: list[str], out: Path, subject: str = "", attempt: int = 0) -> Path:
        try:
            import fal_client
        except ImportError as e:
            raise RuntimeError("run: pip install 'onecam-multicam[fal]'") from e
        w, h, _ = self._size(clip)
        res = fal_client.subscribe(
            self.endpoint,
            arguments={
                "prompt": crossview_prompt(angles[0]),
                "video_url": fal_client.upload_file(str(clip)),
                "loras": [{"path": self.lora, "scale": 1.3}],
                "ic_lora_type": "none",
                "preprocessor": "none",
                "enable_prompt_expansion": False,
                "generate_audio": False,
                "num_inference_steps": 30,
                "video_stg_scale": 1.0,
                "video_size": {"width": w, "height": h},
                "seed": 1000 + attempt,
            },
        )
        return _download(res["video"]["url"], out)


class Free:
    """A free Hugging Face GPU, or the same app on a large GPU of your own. LTX-2.3 with the CrossView IC-LoRA."""

    unit = "USD"
    multi_shot = False
    anchor = 0.0
    default = "vanthienha199/onecam-multicam"

    def __init__(self, space: str | None = None):
        try:
            import gradio_client
        except ImportError as e:
            raise RuntimeError("run: pip install -e '.[free]'") from e
        self.space = space or os.environ.get("ONECAM_SPACE") or self.default
        local = self.space.startswith(("http://127.0.0.1", "http://localhost"))
        self.host = "your own computer" if local else f"the Hugging Face Space {self.space}"
        self._handle = gradio_client.handle_file
        token = None if local else os.environ.get("HF_TOKEN")
        try:
            self._client = gradio_client.Client(self.space, token=token, verbose=False)
        except Exception as e:
            raise RuntimeError(f"cannot reach {self.host}: {e}") from e

    def cost(self, clip: Path, angles: list[str], subject: str = "") -> float:
        return 0.0

    def generate(self, clip: Path, angles: list[str], out: Path, subject: str = "", attempt: int = 0) -> Path:
        side, height, distance = ANGLES[angles[0]][1].split(", ")
        seconds = min(6.0, probe(clip)["duration"])
        try:
            made = self._client.predict(
                self._handle(str(clip)), side, height, distance, seconds, attempt + 1, api_name="/new_angle"
            )
        except Exception as e:
            if re.search(r"quota|GPU duration|exceeded", str(e), re.I):
                raise LimitReached(
                    "the free GPU time for today is used up. Run the same command tomorrow and it goes on from here. "
                    "With a free Hugging Face account and HF_TOKEN set you get more time each day"
                ) from e
            raise RuntimeError(f"{self.host} failed: {str(e)[:300]}") from e
        shutil.copy(made["video"] if isinstance(made, dict) else made, out)
        return out


class Folder:
    """No generation. Reads takes you made with any other tool, named s00_front.mp4, s01_high.mp4 and so on."""

    unit = "USD"
    multi_shot = False
    anchor = 0.0

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def cost(self, clip: Path, angles: list[str], subject: str = "") -> float:
        return 0.0

    def generate(self, clip: Path, angles: list[str], out: Path, subject: str = "", attempt: int = 0) -> Path:
        src = self.folder / f"{clip.stem}_{'-'.join(angles)}.mp4"
        if attempt or not src.exists():
            raise FileNotFoundError(f"{src} is missing" if not attempt else "no other version to try")
        shutil.copy(src, out)
        return out
