"""The `meshml` command."""

import argparse
import os
import re
import textwrap
from pathlib import Path

from . import MODELS, linked, manifest, store
from .fetch import fetch, pin


def nodes_folder() -> Path:
    return Path(os.environ.get("MESHML_NODES") or Path.home() / ".meshml" / "nodes")


def validate() -> bool:
    """Return whether any manifest is invalid, as the exit code."""
    models = sorted(path.parent.name for path in MODELS.glob("*/model.toml"))
    invalid = 0
    for model in models:
        try:
            manifest.load(model)
        except ValueError as problems:
            invalid += 1
            print(f"{model}:\n{textwrap.indent(str(problems), '  ')}")
    print(f"{len(models) - invalid} valid, {invalid} invalid")
    return invalid > 0


def install(model: str) -> None:
    """Link the model's exported `artifacts/NODE.*` files and folders into the folder MeshEditor loads nodes from."""
    artifacts = (MODELS / model / "artifacts").resolve()
    exported = sorted({file for node in manifest.load(model).nodes for file in artifacts.glob(f"{node}.*")})
    if not exported:
        raise FileNotFoundError(f"{model}: run its export.py first; {artifacts} holds no file of its nodes")
    for file in exported:
        link = linked(nodes_folder() / file.name, file.resolve())
        print(f"{link} -> {link.resolve()}")


def summarize_store(prune: bool) -> None:
    def size(blobs: list[Path]) -> str:
        return f"{len(blobs)} blobs, {sum(blob.stat().st_size for blob in blobs) / 1e9:.2f} GB"

    print(f"{store.root()}: {size(store.blobs())}")
    if prune:
        manifests = "".join(path.read_text() for path in MODELS.glob("*/model.toml"))
        unused = store.unused(set(re.findall("[0-9a-f]{64}", manifests)), [MODELS, nodes_folder()])
        total = size(unused)
        for blob in unused:
            print(f"removed {blob.name[:16]}  {blob.stat().st_size / 1e6:9.1f} MB")
            blob.unlink()
        print(f"removed {total}")


def main() -> int | None:
    parser = argparse.ArgumentParser(prog="meshml", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name: str, run, help: str) -> argparse.ArgumentParser:
        added = commands.add_parser(name, help=help)
        added.set_defaults(run=run)
        return added

    command("validate", validate, "check every model.toml")
    fetches = "download a model's pinned weights, code and datasets into the store and link them"
    command("fetch", fetch, fetches).add_argument("model")
    command("install", install, "put a model's functions where MeshEditor loads them").add_argument("model")
    pins = command("pin", pin, "print a [source] table for a Hugging Face repository")
    pins.add_argument("repo")
    pins.add_argument("--revision", default="main")
    pins.add_argument("--dataset", action="store_true", help="the repository is a dataset")
    pins.add_argument("pattern", nargs="*", help="file patterns, by default *.safetensors and *.gguf")
    stores = command("store", summarize_store, "summarize the store")
    stores.add_argument("--prune", action="store_true", help="remove the blobs no manifest names and no link uses")

    arguments = vars(parser.parse_args())
    return arguments.pop("run")(**arguments)
