"""Validate game metadata without starting a training run."""

import argparse
from pathlib import Path

from . import GameConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a game TOML file")
    args = parser.parse_args()
    try:
        game = GameConfig.load(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{game.id}  {game.width}x{game.height}  {' -> '.join(game.phases)}")


if __name__ == "__main__":
    main()
