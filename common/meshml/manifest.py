"""Read and validate a model's `model.toml`."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import MODELS

LICENSE_CLASSES = ("open", "gated", "research-only")


@dataclass(frozen=True)
class Source:
    """Pinned files, linked under `folder` of the model's directory."""

    folder: str
    files: dict[str, str]  # File name to sha256
    repo: str
    revision: str
    repo_type: str
    # Base address of files outside Hugging Face
    url: str


@dataclass(frozen=True)
class Manifest:
    dir: Path
    nodes: tuple[str, ...]
    sources: tuple[Source, ...]


def parse(raw: dict, dir: Path) -> Manifest:
    """Raise a `ValueError` that holds every problem found, one per line."""
    problems, sources = [], []

    def require(held, problem: str) -> None:
        if not held:
            problems.append(problem)

    def add_source(table: dict, where: str, folder: str, repo_type: str = "model") -> None:
        repo, revision, url = (str(table.get(key, "")) for key in ("repo", "revision", "url"))
        files = table.get("files", {})
        # A custom model's own weights have neither repo nor url.
        require(repo or url or where == "source", f"{where}.repo is missing")
        require(
            not repo or re.fullmatch("[0-9a-f]{40}", revision), f"{where}.revision is not a 40-character commit hash"
        )
        require(files, f"{where}.files lists no files")
        for file, sha in files.items():
            require(re.fullmatch("[0-9a-f]{64}", str(sha)), f"{where}.files: {file} has no sha256")
        sources.append(Source(folder, files, repo, revision, repo_type, url))

    def check_license(table: dict, where: str) -> None:
        kind, classes = table.get("class"), ", ".join(LICENSE_CLASSES)
        require(kind in LICENSE_CLASSES, f"{where}.class is {kind!r}, expected one of: {classes}")
        require(table.get("spdx"), f"{where}.spdx is missing (an SPDX id, or the license's name when it has none)")
        for entry in table.get("depends", ()):
            named = entry.get("class") in LICENSE_CLASSES and entry.get("name")
            require(named, f"{where}.depends: each entry needs a name and a class")

    require(raw.get("nodes"), "nodes lists no node")
    add_source(raw.get("source", {}), "source", "weights")
    if "code" in raw:
        add_source(raw["code"], "code", "code")
    for table, folder, repo_type in (("also", "weights", "model"), ("data", "data", "dataset")):
        for entry in raw.get(table, []):
            name = entry.get("name", "")
            require(name, f"each [[{table}]] needs a name")
            add_source(entry, f"{table} '{name}'", f"{folder}/{name}", repo_type)
            if table == "data":
                check_license(entry.get("license", {}), f"data '{name}'.license")
    check_license(raw.get("license", {}), "license")

    if problems:
        raise ValueError("\n".join(problems))
    return Manifest(dir, tuple(raw["nodes"]), tuple(sources))


def load(model: str) -> Manifest:
    path = MODELS / model / "model.toml"
    return parse(tomllib.loads(path.read_text()), path.parent)
