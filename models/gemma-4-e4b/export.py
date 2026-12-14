# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf>=0.19", "jinja2>=3.1"]
# ///
"""Regenerate `artifacts/` for each of the model's nodes.

* `NODE.gguf`: the model.
* `NODE.prompt`: the model's chat template with `{prompt}` for the node's prompt and `{image}` for an image, and
  reasoning off. With it on, reasoning arrives in place of the answer.
* `image2text.mmproj`: the image projector.
"""

import sys
from pathlib import Path

import gguf
import jinja2

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import linked

ARTIFACTS = HERE / "artifacts"
MODEL = HERE / "weights" / "gemma-4-E4B-it-Q8_0.gguf"
PROJECTOR = HERE / "weights" / "mmproj-gemma-4-E4B-it-BF16.gguf"
CONTENTS = {"text2text": "{prompt}", "image2text": "{image}{prompt}"}


def main() -> None:
    text = gguf.GGUFReader(MODEL).fields["tokenizer.chat_template"].contents()
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(text)
    for node, content in CONTENTS.items():
        messages = [{"role": "user", "content": content}]
        # llama.cpp adds the start token.
        prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False, bos_token="")
        linked(ARTIFACTS / f"{node}.gguf", MODEL.resolve(strict=True))
        (ARTIFACTS / f"{node}.prompt").write_text(prompt)
        print(f"{node}: {prompt!r}")
    linked(ARTIFACTS / "image2text.mmproj", PROJECTOR.resolve(strict=True))


if __name__ == "__main__":
    main()
