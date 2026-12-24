"""Turn the camera words into numbers once, in a process of its own.

It needs a 24 GB text model that the drawing step does not. Running it apart frees that memory, and keeps the main
process from touching the GPU before Hugging Face hands one over.
"""

import sys

import torch
from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import LTX2InContextPipeline

out, *words = sys.argv[1:]
pipe = LTX2InContextPipeline.from_pretrained(
    "dg845/LTX-2.3-Diffusers",
    dtype=torch.bfloat16,
    transformer=None,
    vae=None,
    audio_vae=None,
    vocoder=None,
    connectors=None,
)
ready = {}
with torch.no_grad():
    for w in words:
        e, m, _, _ = pipe.encode_prompt(
            f"crossview. new camera angle: {w}.", do_classifier_free_guidance=False, device=torch.device("cpu")
        )
        ready[w] = (e.clone(), m.clone())
        print("ready:", w, flush=True)
torch.save(ready, out)
