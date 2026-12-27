"""Create the initial policy/value network for self-play without a checkpoint."""

import argparse
from pathlib import Path

import torch

from .export import write_native
from .model import Net


def initialize(game, destination, seed):
    """Use the trainer's default network without changing its random stream."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Net(game=game)
    write_native(model, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=("amazons", "ataxx"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    initialize(args.game, args.destination, args.seed)


if __name__ == "__main__":
    main()
