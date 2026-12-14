import hashlib

import pytest

from meshml import store


@pytest.fixture
def add(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHML_STORE", str(tmp_path / "store"))

    def add(text: str, **options) -> str:
        file = tmp_path / "file"
        file.write_text(text)
        sha = store.add(file, **options)
        assert sha == hashlib.sha256(text.encode()).hexdigest() and not file.exists()
        return sha

    return add


def test_add_moves_a_file_to_its_hash_once(add):
    shas = [add("weights"), add("weights")]
    assert store.blobs() == [store.blob(shas[0])]
    assert store.blobs()[0].read_text() == "weights"


def test_add_rejects_an_unexpected_hash(add):
    with pytest.raises(ValueError, match="expected"):
        add("weights", expect="0" * 64)
    assert store.blobs() == []


def test_unused_spares_what_is_named_or_linked(add, tmp_path):
    named, linked, neither = add("named"), add("linked"), add("neither")
    link = store.link(linked, tmp_path / "models" / "weights" / "file")
    assert link.read_text() == "linked"
    assert store.unused({named}, [tmp_path / "models"]) == [store.blob(neither)]
