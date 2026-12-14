"""Fetch a model's pinned files into the store, and pin a repository's files for a new manifest."""

import fnmatch
import shutil
import tempfile
import urllib.request
from pathlib import Path

import huggingface_hub

from . import manifest, store


def fetch(model: str) -> None:
    pinned = manifest.load(model)
    for source in pinned.sources:
        for file, sha in source.files.items():
            if not store.blob(sha).is_file():
                # On the store's volume, so the file moves into the store without a copy
                scratch = store.root() / "tmp" / sha
                if source.repo:
                    # The next attempt resumes a failed download from its partial file in scratch.
                    downloaded = huggingface_hub.hf_hub_download(
                        source.repo, file, revision=source.revision, local_dir=scratch, repo_type=source.repo_type
                    )
                elif source.url:
                    (downloaded := scratch / file).parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(f"{source.url}/{file}", downloaded)
                else:
                    missing = f"{file} ({sha}) is not in the store, and only the model's training makes it"
                    raise FileNotFoundError(missing)
                store.add(Path(downloaded), expect=sha)
                shutil.rmtree(scratch, ignore_errors=True)
            link = store.link(sha, pinned.dir / source.folder / file)
            print(f"{link.relative_to(pinned.dir)} -> {link.resolve()}")


def pin(repo: str, revision: str, dataset: bool, pattern: list[str]) -> None:
    """The hub has a sha256 only for LFS files, so other files are downloaded and hashed here."""
    kind = "dataset" if dataset else "model"
    patterns = pattern or (["*.parquet"] if dataset else ["*.safetensors", "*.gguf"])
    info = huggingface_hub.HfApi().repo_info(repo, repo_type=kind, revision=revision, files_metadata=True)
    print(f'[source]\nrepo = "{repo}"\nrevision = "{info.sha}"\n[source.files]')
    for sibling in info.siblings or []:
        name = sibling.rfilename
        if any(fnmatch.fnmatch(name, wanted) for wanted in patterns):
            if sibling.lfs:
                sha = sibling.lfs.sha256
            else:
                with tempfile.TemporaryDirectory() as scratch:
                    file = huggingface_hub.hf_hub_download(
                        repo, name, revision=info.sha, local_dir=scratch, repo_type=kind
                    )
                    sha = store.sha256_file(Path(file))
            size = f"  # {sibling.size / 1e6:,.1f} MB" if sibling.size else ""
            print(f'"{name}" = "{sha}"{size}')
