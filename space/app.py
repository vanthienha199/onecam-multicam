"""One new camera angle for one short clip, on a free Hugging Face GPU or a large one of your own.

LTX-2.3 by Lightricks draws the video. The CrossView IC-LoRA by Cseti moves the camera.
"""

# ruff: noqa: E402, I001
try:
    import spaces  # must come before torch

    gpu = spaces.GPU
except ImportError:  # not on Hugging Face

    def gpu(**_):
        return lambda f: f


import math
import os
import subprocess
import sys
import tempfile
import time

import gradio as gr
import numpy as np
import torch
from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import LTX2InContextPipeline, LTX2ReferenceCondition
from diffusers.utils import encode_video, load_video
from PIL import Image

from onecam.assemble import Good, edit_list, render
from onecam.media import cut, probe
from onecam.plan import make_plan
from onecam.score import score


# The same names and words as onecam/plan.py. Only these are prepared, which keeps the app small enough for a free GPU.
CAMERAS = {
    "front": "to the left, same height, same distance",
    "left": "to the left, same height, same distance",
    "right": "to the right, same height, same distance",
    "high": "slightly to the right, higher, further",
    "low": "slightly to the left, lower, same distance",
    "overhead": "same angle, higher, same distance",
    "close": "slightly to the left, same height, closer",
    "wide": "slightly to the right, same height, further",
}

MAX_FRAMES = 121
MAX_SECONDS = 6.0
PIXELS = 768 * 448
# The step sizes the speed LoRA was made for.
SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]

WORDS_FILE = os.path.join(tempfile.gettempdir(), "camera_words.pt")
if not os.path.exists(WORDS_FILE):
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(
        [sys.executable, os.path.join(here, "words.py"), WORDS_FILE, *dict.fromkeys(CAMERAS.values())], check=True
    )
WORDS = torch.load(WORDS_FILE, map_location="cpu", weights_only=True)

pipe = LTX2InContextPipeline.from_pretrained("dg845/LTX-2.3-Diffusers", dtype=torch.bfloat16, text_encoder=None)
pipe.to("cuda")
pipe.load_lora_weights(
    "Cseti/LTX2.3-22B_IC-LoRA-CrossView-Prompt",
    adapter_name="view",
    weight_name="LTX2.3-22B_IC-LoRA-CrossView-Prompt_v0.9_13700.safetensors",
)
pipe.load_lora_weights(
    "Lightricks/LTX-2.3", adapter_name="speed", weight_name="ltx-2.3-22b-distilled-lora-384-1.1.safetensors"
)
pipe.set_adapters(["view", "speed"], [1.5, 0.6])
pipe.fuse_lora(components=["transformer"])
pipe.unload_lora_weights()
# Keep the weights in 8 bits and compute in 16, so half a GPU is enough.
pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)


def frame_plan(seconds: float) -> tuple[int, float]:
    """The model wants 8k + 1 frames. Keep the clip's real length by adjusting the frame rate."""
    n = min(MAX_FRAMES, max(25, round(seconds * 20 / 8) * 8 + 1))
    return n, n / seconds


def size_for(w: int, h: int) -> tuple[int, int]:
    k = math.sqrt(PIXELS / (w * h))
    return max(256, round(w * k / 32) * 32), max(256, round(h * k / 32) * 32)


@gpu(duration=50)
def draw(video, words, seconds, seed):
    started = time.time()
    frames = [Image.fromarray(np.asarray(f)) for f in load_video(video)]
    n, fps = frame_plan(seconds)
    w, h = size_for(*frames[0].size)
    pick = np.linspace(0, len(frames) - 1, n).round().astype(int)
    ref = [frames[i].resize((w, h), Image.LANCZOS) for i in pick]
    embeds, mask = (x.to("cuda") for x in WORDS[words])
    out, _ = pipe(
        prompt_embeds=embeds,
        prompt_attention_mask=mask,
        reference_conditions=[LTX2ReferenceCondition(frames=ref, strength=1.0)],
        width=w,
        height=h,
        num_frames=n,
        frame_rate=fps,
        sigmas=SIGMAS,
        num_inference_steps=len(SIGMAS) - 1,
        guidance_scale=1.0,
        stg_scale=0.0,
        modality_scale=1.0,
        audio_guidance_scale=1.0,
        audio_stg_scale=0.0,
        audio_modality_scale=1.0,
        generator=torch.Generator("cuda").manual_seed(int(seed)),
        output_type="np",
        return_dict=False,
    )
    path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    encode_video(out[0], fps=fps, output_path=path)
    print(f"{n} frames {w}x{h} in {time.time() - started:.1f}s", flush=True)
    return path


def new_angle(video, camera, seconds, seed):
    if not video:
        raise gr.Error("Add a short clip first.")
    if camera not in CAMERAS:
        raise gr.Error("Pick a camera from the list.")
    if not 1 <= float(seconds) <= MAX_SECONDS:
        raise gr.Error(f"Clips can be 1 to {MAX_SECONDS:.0f} seconds long.")
    return draw(video, CAMERAS[camera], float(seconds), seed)


MAX_VIDEO = 20.0


def whole_video(video, cameras):
    """Slice, draw, check and cut. Shows each shot as it is done, and keeps what is finished if free time runs out."""
    if not video:
        raise gr.Error("Add a video first.")
    if not cameras:
        raise gr.Error("Pick at least one new camera.")
    length = probe(video)["duration"]
    if not 2 <= length <= MAX_VIDEO:
        raise gr.Error(f"Use a video of 2 to {MAX_VIDEO:.0f} seconds here. The full tool on GitHub takes longer ones.")
    work = tempfile.mkdtemp()
    slices = [x.to_dict() for x in make_plan(video, cameras)]
    rows, good, note = [], {}, ""
    yield rows, None, f"{len(slices)} new shots to draw. Each takes about a minute."
    for x in slices:
        name, i = x["angles"][0], x["index"]
        clip = str(cut(video, x["start"], x["length"], os.path.join(work, f"s{i:02d}.mp4"), 720))
        when = f"{x['start']:.1f} to {x['start'] + x['length']:.1f} s"
        try:
            made = draw(clip, CAMERAS[name], min(MAX_SECONDS, x["length"]), 1)
        except Exception as e:
            limit = any(w in str(e).lower() for w in ("quota", "gpu", "exceeded"))
            note = (
                "Your free GPU time for today ran out, so the rest stays on your own camera. Sign in to Hugging Face for "
                "more time each day, or come back tomorrow."
                if limit
                else f"One shot failed, so the rest stays on your own camera. {str(e)[:200]}"
            )
            break
        r = score(clip, made)
        rows.append([when, name, r.verdict.upper(), ". ".join(r.problems + r.notes) or "all checks fine"])
        if r.verdict != "reject":
            good[i] = [Good(name, made)]
        yield rows, None, f"{len(rows)} of {len(slices)} shots done."
    if not good:
        yield rows, None, note or "No shot passed the check this time. Try other cameras."
        return
    out = str(render(video, edit_list(video, slices, good, 1.0), os.path.join(work, "multicam.mp4")))
    yield rows, out, note or "Done. Watch every shot marked CHECK before you share the video."


CSS = """
.gradio-container{max-width:1080px!important}
#top h1{font-size:clamp(2.4rem,6vw,4rem);line-height:.95;letter-spacing:-.04em;font-weight:760;margin:18px 0 12px}
#top h1 span{color:#f3a6bb} #top p{font-size:1.08rem;max-width:44em}
"""
LOOK = gr.themes.Base(
    primary_hue="pink", neutral_hue="stone", font=[gr.themes.GoogleFont("Bricolage Grotesque"), "sans-serif"]
)

with gr.Blocks(title="One camera in, a whole crew out") as demo:
    gr.HTML(
        "<div id='top'><h1>One camera in,<br><span>a whole crew</span> out.</h1><p>Add a short video from a camera that "
        "stands still. AI draws new angles, every shot is checked against your real footage, and the good ones are cut "
        "together over your own sound.</p><p><b>Sign in to Hugging Face first.</b> It is free and gives you more GPU time "
        "each day, about four new shots. Busy times can mean a wait.</p></div>"
    )
    with gr.Tab("Whole video"):
        with gr.Row():
            with gr.Column():
                film = gr.Video(label="Your video, 2 to 20 seconds", sources=["upload"], format="mp4")
                cams = gr.CheckboxGroup(list(CAMERAS), value=["high", "right", "close"], label="New cameras, used in turn")
                run = gr.Button("Make the multicam video", variant="primary")
            with gr.Column():
                result = gr.Video(label="Your multicam video")
                status = gr.Markdown()
        table = gr.Dataframe(headers=["Part", "Camera", "Check", "Why"], label="Every shot, checked", wrap=True)
        run.click(whole_video, [film, cams], [table, result, status], api_name="whole_video")
    with gr.Tab("One new angle"):
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Your clip, up to 6 seconds", sources=["upload"], format="mp4")
                camera = gr.Radio(list(CAMERAS), value="high", label="New camera")
                seconds = gr.Slider(1, MAX_SECONDS, value=4, step=0.001, label="Length of your clip in seconds")
                seed = gr.Number(value=1, precision=0, label="Seed")
                go = gr.Button("Draw the new angle", variant="primary")
            one = gr.Video(label="New angle")
        go.click(new_angle, [video, camera, seconds, seed], one, api_name="new_angle")
    gr.Markdown(
        "Only use videos of people who said yes, and say that the angles were made with AI. They are drawings, not real "
        "footage. This free model is softer than paid ones and can invent things, so watch the result.\n\n"
        "**Want your own copy?** Open the menu with three dots at the top of this page and choose Duplicate this Space. "
        "Longer videos, paid models with sharper pictures, and the code are on "
        "[GitHub](https://github.com/vanthienha199/onecam-multicam)."
    )

if __name__ == "__main__":
    demo.launch(show_error=True, css=CSS, theme=LOOK)
