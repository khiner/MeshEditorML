import pytest

from meshml import cli

MANIFEST = f"""
nodes = ["image2depth", "image2scene"]
source.files = {{ "model.safetensors" = "{"a" * 64}" }}
license = {{ class = "open", spdx = "MIT" }}
"""


def test_install_links_every_file_and_folder_exported_under_a_node(tmp_path, monkeypatch):
    nodes, model = tmp_path / "nodes", tmp_path / "models" / "depth"
    monkeypatch.setenv("MESHML_NODES", str(nodes))
    monkeypatch.setattr(cli, "MODELS", model.parent)
    monkeypatch.setattr(cli.manifest, "MODELS", model.parent)
    model.mkdir(parents=True)
    (model / "model.toml").write_text(MANIFEST)
    with pytest.raises(FileNotFoundError, match="export.py"):
        cli.install("depth")
    assert not nodes.exists()

    (model / "artifacts" / "image2depth.mlx").mkdir(parents=True)
    for file in ("image2depth.mlx/weights.safetensors", "image2depth.prompt", "build.log"):
        (model / "artifacts" / file).write_text(file)
    # Installing again replaces the links.
    for _ in range(2):
        cli.install("depth")
        assert sorted(link.name for link in nodes.iterdir()) == ["image2depth.mlx", "image2depth.prompt"]
        for file in ("image2depth.mlx/weights.safetensors", "image2depth.prompt"):
            assert (nodes / file).read_text() == file
