"""Shared tooling for MeshEditorML."""

from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"


def linked(link: Path, target: Path | str) -> Path:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(target)
    return link
