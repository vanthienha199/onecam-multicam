"""One new camera angle for one short clip, on a free Hugging Face GPU or a large one of your own.

LTX-2.3 by Lightricks draws the video. The CrossView IC-LoRA by Cseti moves the camera.
"""

import math
import tempfile

import gradio as gr
import numpy as np
import torch
from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import LTX2InContextPipeline, LTX2ReferenceCondition
from diffusers.utils import encode_video, load_video
from PIL import Image

try:
    import spaces

    gpu = spaces.GPU
except ImportError:  # not on Hugging Face

    def gpu(**_):
        return lambda f: f


SIDE = [
    "same angle",
    "slightly to the left",
    "slightly to the right",
    "to the left",
    "to the right",
    "far to the left",
    "far to the right",
]
HEIGHT = ["lower", "same height", "higher"]
DISTANCE = ["closer", "same distance", "further"]

MAX_FRAMES = 121
MAX_SECONDS = 6.0
PIXELS = 768 * 448
# The step sizes the speed LoRA was made for.
SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]

pipe = LTX2InContextPipeline.from_pretrained("dg845/LTX-2.3-Diffusers", torch_dtype=torch.bfloat16)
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


def frame_plan(seconds: float) -> tuple[int, float]:
    """The model wants 8k + 1 frames. Keep the clip's real length by adjusting the frame rate."""
    n = min(MAX_FRAMES, max(25, round(seconds * 24 / 8) * 8 + 1))
    return n, n / seconds


def size_for(w: int, h: int) -> tuple[int, int]:
    k = math.sqrt(PIXELS / (w * h))
    return max(256, round(w * k / 32) * 32), max(256, round(h * k / 32) * 32)


def seconds_of_gpu(video, side, height, distance, seconds, seed):
    return 60


@gpu(duration=seconds_of_gpu, size="xlarge")
def draw(video, side, height, distance, seconds, seed):
    frames = [Image.fromarray(np.asarray(f)) for f in load_video(video)]
    n, fps = frame_plan(seconds)
    w, h = size_for(*frames[0].size)
    pick = np.linspace(0, len(frames) - 1, n).round().astype(int)
    ref = [frames[i].resize((w, h), Image.LANCZOS) for i in pick]
    out, _ = pipe(
        prompt=f"crossview. new camera angle: {side}, {height}, {distance}.",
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
    return path


def new_angle(video, side, height, distance, seconds, seed):
    if not video:
        raise gr.Error("Add a short clip first.")
    if side not in SIDE or height not in HEIGHT or distance not in DISTANCE:
        raise gr.Error("Pick the camera from the lists.")
    if not 1 <= float(seconds) <= MAX_SECONDS:
        raise gr.Error(f"Clips can be 1 to {MAX_SECONDS:.0f} seconds long.")
    return draw(video, side, height, distance, float(seconds), seed)


with gr.Blocks(title="onecam-multicam, free angles") as demo:
    gr.Markdown(
        "# One new angle, free\nAdd a clip of up to 6 seconds from a camera that stands still, and pick where the "
        "second camera should be. Sign in to Hugging Face for more free time each day.\n\n"
        "To cut a whole video and check every shot, use "
        "[onecam-multicam](https://github.com/vanthienha199/onecam-multicam). "
        "Only use clips of people who said yes. The result is made with AI."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Your clip", sources=["upload"], format="mp4")
            side = gr.Dropdown(SIDE, value="to the left", label="Around the subject")
            height = gr.Dropdown(HEIGHT, value="higher", label="Camera height")
            distance = gr.Dropdown(DISTANCE, value="same distance", label="Distance")
            seconds = gr.Slider(1, MAX_SECONDS, value=4, step=0.001, label="Length of your clip in seconds")
            seed = gr.Number(value=1, precision=0, label="Seed")
            go = gr.Button("Draw the new angle", variant="primary")
        out = gr.Video(label="New angle")
    go.click(new_angle, [video, side, height, distance, seconds, seed], out, api_name="new_angle")

if __name__ == "__main__":
    demo.launch(show_error=True)
