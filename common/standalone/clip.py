"""CLIP's tokenizer as the file the app reads."""

import json
import sys
from pathlib import Path


def write_vocabulary(tokenizer_file: Path, file: Path) -> None:
    """One token per line in id order, which is the merge order the app follows."""
    tokenizer = json.loads(tokenizer_file.read_text())["model"]
    vocab = tokenizer["vocab"]
    merged = [vocab["".join(pair.split(" ") if isinstance(pair, str) else pair)] for pair in tokenizer["merges"]]
    whole = [token for token in set(vocab) - {"<|startoftext|>", "<|endoftext|>"} if vocab[token] not in set(merged)]
    if merged != sorted(merged) or any(len(token.removesuffix("</w>")) != 1 for token in whole):
        sys.exit("the tokenizer's merges are not its tokens in id order, which the app's tokenizer assumes")
    file.write_text("\n".join([*sorted(vocab, key=vocab.get), ""]))
