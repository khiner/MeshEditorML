"""The content-addressed store: each blob is an immutable file at `<root>/blobs/<first two hex>/<sha256>`."""

import hashlib
import os
import shutil
from pathlib import Path

from . import linked


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def root() -> Path:
    return Path(os.environ.get("MESHML_STORE") or "~/.meshml/store").expanduser()


def blob(sha: str) -> Path:
    return root() / "blobs" / sha[:2] / sha


def add(file: Path, expect: str | None = None) -> str:
    """Move the file into the store."""
    sha = sha256_file(file)
    if expect is not None and sha != expect:
        raise ValueError(f"{file.name}: sha256 is {sha}, expected {expect}")
    stored = blob(sha)
    stored.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the destination, then rename, so a reader never sees a partial blob.
    partial = stored.with_name(f"{sha}.partial")
    shutil.move(file, partial)
    partial.chmod(0o444)
    partial.rename(stored)
    return sha


def link(sha: str, dest: Path) -> Path:
    return linked(dest, blob(sha))


def blobs() -> list[Path]:
    return [path for path in sorted((root() / "blobs").glob("??/*")) if path.suffix != ".partial"]


def unused(named: set[str], folders: list[Path]) -> list[Path]:
    """Blobs that `named` does not list and no link under `folders` points to."""
    links = (path for folder in folders for path in folder.rglob("*") if path.is_symlink())
    used = named | {path.resolve().name for path in links}
    return [path for path in blobs() if path.name not in used]
