# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "accelerate",
#     "diffusers==0.31.0",
#     "numpy<2.4",
#     "pillow>=11",
#     "torch==2.7.*",
#     "torchvision",
#     "transformers==4.46.*",
# ]
# ///
"""Run the author's diffusers pipeline in 32 bits for `export.py`'s check: a text prompt, then the image it made as an
image prompt, each with and without tiling. Save every network's inputs and outputs.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# diffusers copies the model's `pipeline.py` here to import it.
MODULES = tempfile.TemporaryDirectory()
os.environ["HF_MODULES_CACHE"] = MODULES.name
from diffusers import DiffusionPipeline, LCMScheduler, UNet2DConditionModel
from transformers import CLIPTokenizerFast

WEIGHTS = Path(__file__).parent / "weights"
PROMPT = "Old rusty metal bars with peeling paint"
# For the tokenizer
PROMPTS = (
    PROMPT,
    "",
    "Mossy cobblestones, wet after rain!!",
    "The artist's hand-woven 12x12 basket; it's 100% wicker & doesn't shine...",
    "CORRUGATED   steel\tsheet, #3 (galvanized) -- 0.5mm",
    "crème brûlée tiles, naïve façade, Žluťoučký kůň",
    "竹の床, дерево, ξύλο 🪵",
    "terracotta " * 90,
)
STEPS, GUIDANCE = 4, 10.0


def main() -> None:
    unet = UNet2DConditionModel.from_pretrained(WEIGHTS / "unet_lcm")
    pipe = DiffusionPipeline.from_pretrained(WEIGHTS, trust_remote_code=True, unet=unet)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    out, name = {}, ""

    def record(part: str, value: torch.Tensor) -> None:
        out[f"{name}/{part}"] = value.detach().float().numpy()

    def note_step(_, given, named, made) -> None:
        step = sum(key.startswith(f"{name}/predicted") for key in out)
        record(f"latents{step}", given[0])
        record(f"predicted{step}", made[0])
        record("embedding", named["encoder_hidden_states"])

    pipe.unet.register_forward_hook(note_step, with_kwargs=True)
    pipe.vae.post_quant_conv.register_forward_hook(lambda _, given, made: record("decoder_input", given[0]))
    pipe.vae.decoder.register_forward_hook(lambda _, given, made: record("decoded", made))
    pipe.vision_encoder.register_forward_pre_hook(
        lambda _, given, named: record("pixels", named["pixel_values"]), with_kwargs=True
    )
    prompt = PROMPT
    for kind in ("text", "image"):
        for tileable in (True, False):
            name = f"{kind}/{'tiled' if tileable else 'plain'}"
            made = pipe(
                prompt=prompt,
                guidance_scale=GUIDANCE,
                tileable=tileable,
                num_inference_steps=STEPS,
                generator=torch.Generator().manual_seed(0),
                output_type="pt",
            ).images[0]
            for part, value in made.as_dict().items():
                record(part, value)
        made._mode = "pil"
        prompt = made.basecolor
        out["picture"] = np.asarray(prompt)

    drawn = torch.Generator().manual_seed(0)
    out["noise"] = np.concatenate([torch.randn(1, 18, 64, 64, generator=drawn).numpy() for _ in range(STEPS)])
    out["timesteps"] = pipe.scheduler.timesteps.numpy()
    out["alphas"] = pipe.scheduler.alphas_cumprod.numpy()
    tokenizer = CLIPTokenizerFast.from_pretrained(WEIGHTS / "tokenizer")
    out["prompts"] = np.array(PROMPTS)
    for i, text in enumerate(PROMPTS):
        out[f"tokens{i}"] = np.array(tokenizer(text, truncation=True, max_length=77)["input_ids"])
    np.savez(sys.argv[1], **out)


if __name__ == "__main__":
    main()
