"""Write a tokenizer's vocabulary as a GGUF file for llama.cpp's library to tokenize with."""

import json
import sys
from pathlib import Path

import gguf


def _write(file: Path, arch: str, **fields) -> None:
    writer = gguf.GGUFWriter(str(file), arch=arch)
    for name, value in fields.items():
        getattr(writer, f"add_{name}")(value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()


def write(tokenizer_file: Path, file: Path) -> None:
    tokenizer = json.loads(tokenizer_file.read_text())
    model, added = tokenizer["model"], tokenizer["added_tokens"]
    ids = [*model["vocab"].values(), *(token["id"] for token in added)]
    if ids != list(range(len(ids))):
        sys.exit(f"{tokenizer_file}: the token ids have gaps or are out of order, which is not handled")
    if any(isinstance(pair, str) for pair in model["merges"]):
        sys.exit(f"{tokenizer_file}: merges stored as strings are not handled")
    kinds = [gguf.TokenType.NORMAL] * len(model["vocab"])
    kinds += [gguf.TokenType.CONTROL if token["special"] else gguf.TokenType.USER_DEFINED for token in added]
    _write(
        file,
        "qwen3",
        tokenizer_model="gpt2",
        tokenizer_pre="qwen2",
        token_list=[*model["vocab"], *(token["content"] for token in added)],
        token_types=kinds,
        token_merges=[" ".join(pair) for pair in model["merges"]],
        add_bos_token=False,
    )


def write_sentencepiece(model_file: Path, file: Path) -> None:
    """The app tokenizes with special-token parsing off, as SentencePiece reads a control token's name as plain text."""
    from sentencepiece import sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto.FromString(model_file.read_bytes())
    _write(
        file,
        "gemma",
        tokenizer_model="llama",
        tokenizer_pre="default",
        token_list=[piece.piece for piece in model.pieces],
        token_scores=[piece.score for piece in model.pieces],
        # SentencePiece piece types and GGUF token types share their numbers.
        token_types=[piece.type for piece in model.pieces],
        unk_token_id=model.trainer_spec.unk_id,
        bos_token_id=model.trainer_spec.bos_id,
        eos_token_id=model.trainer_spec.eos_id,
        pad_token_id=model.trainer_spec.pad_id,
        add_bos_token=False,
        add_eos_token=False,
        add_space_prefix=False,
    )
