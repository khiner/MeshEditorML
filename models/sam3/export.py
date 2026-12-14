# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx==0.32.5", "mlx-vlm==0.8.3", "numpy<2.4", "transformers"]
# ///
"""Regenerate `artifacts/`: the detector, from mlx-vlm's port, as one function, and the tokenizer's file.

* `image2mask.mlx`: display-encoded image (1008, 1008, 3) from 0 to 1, 32 tokens and their attention mask -> mask
  (288, 288), the maximum over the detections that score over 0.5.
* `image2mask.vocab`: the tokenizer, one token per line in id order. The app merges the pair whose joined text is the
  token of the lowest id, which is the tokenizer's merge order.

The check compares the mask with the port's at 32 bits on a drawing, within 0.05.
"""

import json
import sys
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np
from mlx_vlm.models.sam3 import sam3
from mlx_vlm.models.sam3.config import ModelConfig
from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import drawing, require, run_export
from standalone.exported import imported, tracing

ARTIFACTS = HERE / "artifacts"
WEIGHTS = HERE / "weights"
FUNCTION = ARTIFACTS / "image2mask.mlx"
SIDE = 1008
TOKENS = 32


def detector():
    model = sam3.Model(ModelConfig.from_dict(json.loads((WEIGHTS / "config.json").read_text())))
    held = model.sanitize(mx.load(str(WEIGHTS / "model.safetensors")))
    model.load_weights(list(held.items()), strict=False)
    return model.eval()


def mask_function(model, dtype: mx.Dtype):
    """`dtype` is the image encoder's. At the weights' 16 bits it is a fifth faster than at 32, with mask values
    within 0.03 of those."""
    # The port's rotation tables are 32-bit, which would promote every layer after them.
    backbone = model.detector_model.vision_encoder.backbone
    for name in ("_rope_window_cos", "_rope_window_sin", "_rope_global_cos", "_rope_global_sin"):
        setattr(backbone, name, getattr(backbone, name).astype(dtype))

    def run(image: mx.array, tokens: mx.array, used: mx.array) -> mx.array:
        found = model.detect(((image[None] - 0.5) / 0.5).astype(dtype), tokens[None], used[None])
        scores = mx.sigmoid(found["pred_logits"][0]) * mx.sigmoid(found["presence_logits"][0])
        masks = mx.sigmoid(found["pred_masks"][0].astype(mx.float32))
        return mx.max(mx.where((scores > 0.5)[:, None, None], masks, 0.0), axis=0)

    return run


def export() -> None:
    model = detector()
    # The port's `mx.eval` calls, which free memory, are not allowed in a trace.
    with mock.patch.object(mx, "eval"), tracing(FUNCTION, mask_function(model, mx.bfloat16), model) as trace:
        trace(mx.zeros((SIDE, SIDE, 3)), *[mx.zeros((TOKENS,), mx.int32)] * 2)
    tokenizer = json.loads((WEIGHTS / "tokenizer.json").read_text())["model"]
    vocab = tokenizer["vocab"]
    merged = [vocab["".join(pair.split(" ") if isinstance(pair, str) else pair)] for pair in tokenizer["merges"]]
    whole = [token for token in set(vocab) - {"<|startoftext|>", "<|endoftext|>"} if vocab[token] not in set(merged)]
    if merged != sorted(merged) or any(len(token.removesuffix("</w>")) != 1 for token in whole):
        sys.exit("the tokenizer's merges are not its tokens in id order, which the app's tokenizer assumes")
    (ARTIFACTS / "image2mask.vocab").write_text("\n".join([*sorted(vocab, key=vocab.get), ""]))


def check() -> None:
    read = Sam3Processor.from_pretrained(str(WEIGHTS)).preprocess_text("red circle")
    prompt = [mx.array(np.array(read[key][0]), mx.int32) for key in ("input_ids", "attention_mask")]
    image = mx.array(drawing(SIDE, SIDE))
    ours = imported(FUNCTION)(image, *prompt)[0]
    theirs = mask_function(detector(), mx.float32)(image, *prompt)
    if not mx.any(theirs > 0.5):
        sys.exit("the port finds nothing in the drawing")
    require({"mask at most": mx.abs(ours - theirs).max().item()}, 0.05)


if __name__ == "__main__":
    run_export(__doc__, export, check)
