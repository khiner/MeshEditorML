from pathlib import Path

import pytest

from meshml import manifest

PINNED = {"name": "other", "repo": "org/repo", "revision": "a" * 40, "files": {"model.safetensors": "b" * 64}}
OPEN = {"class": "open", "spdx": "Apache-2.0"}
ARCHIVE = {"url": "https://example.org/archive", "files": {"abc.tar.gz": "d" * 64}}
VALID = {"nodes": ["image2depth"], "source": PINNED, "license": OPEN}


@pytest.mark.parametrize(
    "tables, expected",
    [
        ({}, [("weights", "org/repo", "", "model")]),
        ({"source": ARCHIVE}, [("weights", "", ARCHIVE["url"], "model")]),
        # A custom model's own weights
        ({"source": {"files": PINNED["files"]}}, [("weights", "", "", "model")]),
        (
            {"code": ARCHIVE, "also": [PINNED], "data": [PINNED | {"license": OPEN}]},
            [
                ("weights", "org/repo", "", "model"),
                ("code", "", ARCHIVE["url"], "model"),
                ("weights/other", "org/repo", "", "model"),
                ("data/other", "org/repo", "", "dataset"),
            ],
        ),
    ],
)
def test_each_source_is_linked_under_its_own_folder(tables, expected):
    parsed = manifest.parse(VALID | tables, Path())
    assert parsed.nodes == ("image2depth",)
    assert [(s.folder, s.repo, s.url, s.repo_type) for s in parsed.sources] == expected


@pytest.mark.parametrize(
    "tables, problems",
    [
        ({"nodes": []}, ["nodes lists no node"]),
        ({"source": PINNED | {"revision": "main"}}, ["40-character commit hash"]),
        ({"source": PINNED | {"files": {"model.safetensors": ""}}}, ["has no sha256"]),
        ({"source": {}}, ["source.files lists no files"]),
        ({"code": {"files": ARCHIVE["files"]}}, ["code.repo is missing"]),
        ({"also": [PINNED | {"name": ""}]}, ["[[also]] needs a name"]),
        ({"license": OPEN | {"class": "free"}}, ["license.class"]),
        ({"license": {"class": "open"}}, ["license.spdx"]),
        ({"license": OPEN | {"depends": [{"name": "encoder"}]}}, ["license.depends"]),
        ({"data": [PINNED | {"revision": "main"}]}, ["data 'other'.revision", "data 'other'.license.spdx"]),
    ],
)
def test_invalid_manifest_names_its_problems(tables, problems):
    with pytest.raises(ValueError) as error:
        manifest.parse(VALID | tables, Path())
    assert all(problem in str(error.value) for problem in problems)
