# MeshEditorML

Models for the ML nodes of [MeshEditor](https://github.com/khiner/MeshEditor): open models pinned from upstream, and custom models trained here.

## Layout

Each model has one directory under `models/`, however many nodes it serves.

```
models/<name>/
  model.toml       the nodes it serves, its pinned weights, code and datasets (with hashes), and its license
  export.py        regenerates everything under artifacts/; its `# /// script` header declares its Python environment
  native.py        a port of the original network to MLX where the export needs one, or a custom network's definition
  reference.py     runs the original model and saves its output to the given .npz file, for the export check to compare against
  train.py         trains a custom model
  README.md        what the model is, license terms beyond the manifest, limits, and features not exposed
  weights/  code/  data/  runs/  artifacts/     ignored by git
common/            shared Python, imported by path: the `meshml` package and command, and `standalone/` helpers used only by model programs
```

## Names

* A node is named `{in}2{out}` when it crosses domains (`image2depth`, `mesh2rig`, `text2motion`) and `{domain}-{verb}` when it stays in one (`image-denoise`, `image-edit`, `audio-separate`).
* An open model keeps its upstream name in kebab-case, with a size suffix only when variants coexist: `depth-anything-3`, `flux2-klein-4b`.
* A custom model is named after the node it implements: `audio-distort`.

## Tools

Run `meshml` from `common/` with `uv run meshml`. Run a model's program from the model's directory with `uv run export.py`.
Programs that export MLX functions pin MLX to the version MeshEditor links.

| Command | Does |
|-|-|
| `meshml validate` | Check every `model.toml` |
| `meshml pin REPO` | Print a `[source]` table for a Hugging Face repository at its current commit |
| `meshml fetch MODEL` | Download a model's pinned weights, datasets and code archive, verify their hashes, and link them under `weights/`, `data/` and `code/` |
| `meshml install MODEL` | Link a model's exported files into `~/.meshml/nodes` (or `MESHML_NODES`), where MeshEditor looks for them |
| `meshml store [--prune]` | Summarize the store; with `--prune`, delete unused blobs |

Where it can, `export.py` compares the export with the original model and fails if they differ by more than rounding. With `--check`, where supported, it only compares the existing export.

### Manifests

* Each model records a license class: `open`, `gated` or `research-only`.
* A source outside Hugging Face is written by hand: a base `url` that the file names are appended to, and each file's sha256.
* Upstream code that is not installable as a package is pinned in a `[code]` table, and additional weights or libraries in `[[also]]` tables.
* A custom model's weights are written to the store by its training, and pinned in `[source]` by hash alone.

### How MeshEditor runs a model

MeshEditor looks up each node's files by the node's name and runs them in its own process, without Python. Each model's `export.py` describes its files.

| File | Contents |
|-|-|
| `NODE.mlx/` | An exported MLX function: `weights.safetensors`, which the app maps, and one `.mlxfn` file per traced set of input shapes, named by those shapes, or by the inputs' ranks if it serves any shape. For `text2image`, `image-edit`, `text2material`, `image2material`, `text2music` and `text2audio` it is the whole pipeline |
| `NODE.vocab.gguf`, `NODE.prompt` | The tokenizer vocabulary and the prompt template of such a pipeline |
| `NODE.vocab` | A tokenizer's vocabulary, one entry per line: CLIP's for `image2mask` and `text2material`, SentencePiece's for `text2musicstream`, and phonemes for `text2speech` |
| `text2musicstream.charsmap` | SentencePiece's table of character replacements, which the app applies to a prompt before it splits the prompt into tokens |
| `NODE.mlmodelc` | A compiled model for BNNS Graph. `audio-transfer` has one per timbre: `audio-transfer.TIMBRE.mlmodelc` |
| `audio-transfer.TIMBRE.state` | The state of a timbre's network after silence, which the app starts the network from |
| `NODE.gguf`, `NODE.prompt` | A language model, run through llama.cpp's library, and its prompt template |
| `speech2text.ggml` | The speech recognizer, run through whisper.cpp's library |
| `speech2face.NAME.face` | One performer's matrices and settings, which turn the face network's output into shape weights |
| A folder | A library the app loads, with its weights: Open Image Denoise, and the C++ ports of the rigging and motion models |
| `image2mesh.trellis/` | The object model, as twenty such function folders that the app calls in sequence |

A node can run from another node's file and have none of its own: `image2points` runs from `image2normal.mlx`.
Two nodes can also link to one folder: `text2material.mlx` and `image2material.mlx` hold one set of weights and a trace for each kind of prompt.

### Building MeshEditor with the model nodes

MeshEditor includes its model nodes only when built with `ML=1`. That build needs this repository as a submodule, the models installed, and MLX, llama.cpp (language model and prompt tokens), espeak-ng (phonemes) and whisper.cpp:

```sh
git submodule update --init external/MeshEditorML
brew install mlx llama.cpp espeak-ng whisper-cpp
(cd external/MeshEditorML/common && uv run meshml install MODEL) # For each model, after its export
ML=1 script/Build
```

Without `ML=1`, MeshEditor links none of these libraries and hides the model nodes and commands. A document that uses them still opens: stored model results load, and a model node without one reports a fault.

In an `ML=1` build, `MeshEditorProjectTest` also runs each model node and command once. These smoke tests do not check model output, and they fail if a model is not installed.

### The store

Weights, code archives and datasets are stored outside git as blobs named by their sha256, at `MESHML_STORE` or `~/.meshml/store` by default.
A blob is unused if no manifest names it and no model folder or installed node links to it. Run `meshml store --prune` after removing a model to delete its weights.

Run the tests of `meshml` from `common/` with `uv run pytest`.
