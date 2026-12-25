"""Compare Rust action logits and values with the original FP32 PyTorch model."""

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from games.ataxx import verify as rules

from . import ataxx
from .fit import load_frozen
from .records import ray_masks, reach, symmetry_tables, territory


def parse_actions(pairs, value):
    if not pairs or len(pairs) % 2:
        raise ValueError("Expected action ID and logit pairs")
    ids = list(map(int, pairs[::2]))
    logits = list(map(float, pairs[1::2]))
    if not math.isfinite(value) or not all(map(math.isfinite, logits)):
        raise ValueError("Non-finite Rust prediction")
    return ids, logits


def parse_prediction(line):
    """Check the Rust action list independently before indexing Python logits."""
    us, them, walls, shooter, value, *pairs = line.split()
    us, them, walls, shooter = map(int, (us, them, walls, shooter))
    value = float(value)
    if not 0 <= shooter <= 64 or (shooter < 64 and not us & (1 << shooter)):
        raise ValueError("Invalid shooting queen")
    ids, logits = parse_actions(pairs, value)

    # A missing action must fail even if the remaining scores agree exactly.
    shot = 1 << shooter if shooter < 64 else 0
    origins = shot or us
    occupied = us | them | walls
    rays = ray_masks()
    expected = set()
    for source in range(64):
        if not origins & (1 << source):
            continue
        for target in range(64):
            ray = rays[64 * source + target]
            if ray and not ray & occupied:
                expected.add(64 * (64 if shot else source) + target)
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Expected every legal action exactly once")
    return (us, them, walls, shot), value, (ids, logits)


def parse_ataxx(line):
    us, them, value, *pairs = line.split()
    us, them = int(us), int(them)
    if not (0 < us <= rules.FULL and 0 < them <= rules.FULL) or us & them:
        raise ValueError("Invalid Ataxx occupancy")
    planes = rules.features(us, them)
    value = float(value)
    ids, logits = parse_actions(pairs, value)
    expected = rules.legal(planes, None, False)
    if len(ids) != len(expected) or set(ids) != expected.keys():
        raise ValueError("Expected every legal Ataxx action exactly once")
    return planes, value, (ids, logits)


@torch.no_grad()
def compare(executable, directory):
    model = load_frozen(directory / "best.pt")
    lines = subprocess.check_output(
        [executable, directory / "best.bin"], text=True
    ).splitlines()
    if not lines:
        raise ValueError("Rust inference returned no positions")
    positions, values, actions = [], [], []
    parse = parse_ataxx if model.game == "ataxx" else parse_prediction
    for number, line in enumerate(lines, start=1):
        try:
            position, value, policy = parse(line)
        except ValueError as error:
            raise ValueError(
                f"Invalid Rust prediction on line {number}: {error}"
            ) from error
        positions.append(position)
        values.append(value)
        actions.append(policy)
    if model.game == "ataxx":
        side = 7
        _, mapping = ataxx.symmetry_tables()
        planes = np.asarray(positions, dtype=np.uint64)
    else:
        side = 8
        _, mapping = symmetry_tables()
        us, them, walls, shot = np.asarray(positions, dtype=np.uint64).T
        free = ~(us | them | walls)
        phase = np.where(shot, np.uint64(2**64 - 1), np.uint64(0))
        planes = np.stack(
            [us, them, walls, shot, phase, reach(us, free), reach(them, free), free],
            axis=1,
        )
        if model.stem[0].in_channels == 16:
            planes = np.concatenate((planes, territory(planes)), axis=1)
    area = side * side
    x = ((planes[..., None] >> np.arange(area, dtype=np.uint64)) & 1).astype(np.float32)
    out = (
        model(torch.from_numpy(x.reshape(-1, planes.shape[1], side, side)))
        .numpy()
        .reshape(len(lines), -1)
    )
    if not np.isfinite(out).all():
        raise ValueError("Non-finite PyTorch prediction")
    expected = np.tanh(out[:, -area:].mean(1) / 2)
    value_err = np.max(np.abs(expected - values))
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
