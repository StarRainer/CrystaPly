"""Local training configuration shared by CrystaPly games."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GameConfig:
    id: str
    width: int
    height: int
    phases: tuple[str, ...]

    @classmethod
    def load(cls, path: Path) -> "GameConfig":
        with path.open("rb") as stream:
            game = tomllib.load(stream).get("game")
        if not isinstance(game, dict):
            raise ValueError("Missing [game] table")

        name = game.get("id")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a nonempty game ID")
        for key in ("width", "height"):
            if type(game.get(key)) is not int or game[key] <= 0:
                raise ValueError(f"Expected a positive integer for game.{key}")
        phases = game.get("phases")
        if not isinstance(phases, list) or not phases or not all(
            isinstance(phase, str) and phase.strip() for phase in phases
        ):
            raise ValueError("Expected a list of named decision phases")
        if len(set(phases)) != len(phases):
            raise ValueError("Decision phase names must be unique")
        return cls(name, game["width"], game["height"], tuple(phases))
