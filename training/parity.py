"""Compare Rust action logits and values with the original FP32 PyTorch model."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from .fit import Net
from .records import reach, symmetry_tables, territory


@torch.no_grad()
def compare(executable, directory):
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model = Net(
        state["head.weight"].shape[1],
        len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
        state["stem.0.weight"].size(1),
        context=any(k.startswith("context.") for k in state),
    )
    model.load_state_dict(state)
    model.eval()
    lines = subprocess.check_output(
        [executable, directory / "best.bin"], text=True
    ).splitlines()
    positions, values, actions = [], [], []
    for line in lines:
        us, them, walls, shooter, value, *pairs = line.split()
        shot = (1 << int(shooter)) if int(shooter) < 64 else 0
        positions.append((int(us), int(them), int(walls), shot))
        values.append(float(value))
        actions.append((list(map(int, pairs[::2])), list(map(float, pairs[1::2]))))
    us, them, walls, shot = np.asarray(positions, dtype=np.uint64).T
    free = ~(us | them | walls)
    phase = np.where(shot, np.uint64(2**64 - 1), np.uint64(0))
    planes = np.stack(
        [us, them, walls, shot, phase, reach(us, free), reach(them, free), free], axis=1
    )
    if model.stem[0].in_channels == 16:
        planes = np.concatenate((planes, territory(planes)), axis=1)
    x = ((planes[..., None] >> np.arange(64, dtype=np.uint64)) & 1).astype(np.float32)
    out = (
        model(torch.from_numpy(x.reshape(-1, planes.shape[1], 8, 8)))
        .numpy()
        .reshape(len(lines), -1)
    )
    expected = np.tanh(out[:, -64:].mean(1) / 2)
    value_err = np.max(np.abs(expected - values))
    _, mapping = symmetry_tables()
    err, mismatches, count = 0.0, 0, 0
    for row, (ids, logits) in zip(np.pad(out, ((0, 0), (0, 1))), actions, strict=True):
        scores = row[mapping[0, ids]].sum(axis=1)
        err = max(err, float(np.max(np.abs(scores - logits))))
        mismatches += int(scores.argmax() != np.argmax(logits))
        count += len(ids)
    print(
        f"{len(lines)} positions, {count} legal actions, max errors {value_err=:.3g} "
        f"logit={err:.3g}, {mismatches} top-1 disagreements"
    )
    if not (value_err < 2e-5 and err < 2e-4):
        raise ValueError("Rust and PyTorch disagree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    compare(args.infer, args.directory)
