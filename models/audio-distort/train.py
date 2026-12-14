# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2", "pyarrow>=18", "safetensors", "soundfile>=0.13", "torch>=2.9"]
# ///
"""Train the network on EGFxSet's clean notes and the same notes through its three overdrive pedals.

    uv run train.py [STEPS]

It writes `runs/<time>/` with the weights and a log, and links the result as `weights/model.safetensors`.
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import soundfile as sf
import torch
from safetensors.torch import save_file

from native import HISTORY, PEDALS, SAMPLE_RATE, WEIGHTS, Distort, stored

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import store

CROP = 16384
BATCH = 32
USED = 4 * SAMPLE_RATE  # A note rings for about four of its five seconds.
# The RAT's recordings sit about two samples ahead of the others', and a causal network cannot lead its input.
DELAY = {"RAT": 2}


def is_validation(string: int, fret: int) -> bool:
    """Hold out one fretboard position in ten, across every pickup, so validation notes are unheard pitches."""
    return (string * 31 + fret) % 10 == 0


def is_misaligned(pedal: str, pickup: str, string: int, fret: int) -> bool:
    odd = fret == 0 or (pedal == "TubeScreamer" and string == 1 and fret >= 18)
    return pickup == "Middle" or (pickup == "Bridge-Middle" and odd)


def load_pairs() -> tuple[list, list]:
    """Training and validation examples of (clean, effect, pedal index)."""
    notes = {effect: {} for effect in ("Clean", *PEDALS)}
    for file in sorted((HERE / "data" / "egfxset" / "data").glob("*.parquet")):
        table = pq.read_table(file, filters=pc.field("effect").isin(list(notes)))
        for row in table.to_pylist():
            audio, _ = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            notes[row["effect"]][row["pickup"], row["string"], row["fret"]] = audio[:USED]
    train, validation = [], []
    for key, clean in notes["Clean"].items():
        for index, pedal in enumerate(PEDALS):
            if key in notes[pedal] and not is_misaligned(pedal, *key):
                effect = np.pad(notes[pedal][key], (DELAY.get(pedal, 0), 0))[:USED]
                (validation if is_validation(*key[1:]) else train).append((clean, effect, index))
    return train, validation


def esr(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Error-to-signal ratio, plus the same after pre-emphasis."""

    def ratio(p, t):
        return ((p - t) ** 2).sum(-1) / ((t**2).sum(-1) + 1e-8)

    def emphasised(x):
        return x[..., 1:] - 0.95 * x[..., :-1]

    return ratio(predicted, target) + ratio(emphasised(predicted), emphasised(target))


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    train, validation = load_pairs()
    print(f"{len(train)} training notes, {len(validation)} validation notes")

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = Distort().to("mps")
    one_hot = torch.eye(len(PEDALS), device="mps")
    optimizer = torch.optim.Adam(net.parameters(), 3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 1e-4)

    def error(clean: np.ndarray, effect: np.ndarray, pedals: list[int]) -> torch.Tensor:
        """The `esr` of each clip of (batch, HISTORY + samples)."""
        clean, effect = (torch.from_numpy(audio).to("mps")[:, None] for audio in (clean, effect))
        return esr(net(clean, one_hot[pedals]), effect[..., HISTORY:])

    def batch_loss() -> torch.Tensor:
        clips = []
        for index in rng.integers(len(train), size=BATCH):
            clean, effect, pedal = train[index]
            start = int(rng.integers(0, USED - CROP - HISTORY))
            crop = slice(start, start + HISTORY + CROP)
            clips.append((clean[crop], effect[crop], pedal))
        clean, effect, pedals = zip(*clips, strict=True)
        return error(np.stack(clean), np.stack(effect), list(pedals)).mean()

    @torch.no_grad()
    def validate() -> dict[str, float]:
        scores = {pedal: [] for pedal in PEDALS}
        for clean, effect, pedal in validation:
            scores[PEDALS[pedal]].append(error(clean[None], effect[None], [pedal]).item() / 2)
        return {pedal: float(np.mean(s)) for pedal, s in scores.items()}

    run = HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    start = time.perf_counter()
    with (run / "log.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            loss = batch_loss()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            if step % 500 == 0 or step == steps:
                entry = {"step": step, "loss": loss.item(), "validation_esr": validate()}
                entry["seconds"] = round(time.perf_counter() - start, 1)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(entry, flush=True)

    weights = run / "model.safetensors"
    save_file(stored(net.cpu().state_dict()), weights)
    sha = store.add(weights)
    for link in (weights, WEIGHTS):
        store.link(sha, link)
    print(f"weights {sha}")


if __name__ == "__main__":
    main()
