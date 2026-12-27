"""Audit exact opening and trajectory repeats across self-play directories."""

import argparse
from collections import Counter
from itertools import chain, groupby
import json
from pathlib import Path

from .annotations import decisions
from .generate import MAGIC, manifest
from .sampling import Schedule
from .targets import Proof


def summarize(game, directories, turns):
    if turns < 1:
        raise ValueError("Expected a positive prefix length")
    width = turns * (2 if game == "amazons" else 1)
    openings, prefixes, sequences = Counter(), Counter(), Counter()
    ids = set()
    phases = {}
    for directory in directories:
        path = directory / "selfplay.bin"
        info = manifest(path, game)
        rows = decisions(path, game, dataset_id=info["dataset_id"], ordered=True)
        n = 0
        for gid, episode in groupby(rows, key=lambda row: row.game):
            if gid != info["generation_seed"] + n:
                raise ValueError("Unexpected game ID")
            n += 1
            ids.add(gid)
            searched = []
            first = next(episode)
            schedule = Schedule(first, info)
            for row in chain((first,), episode):
                schedule.check(row)
                if row.target is None:
                    continue
                searched.append(row.played)
                target = row.target
                if target.proof != Proof.UNKNOWN:
                    continue
                phase = "shot" if row.phase else "move"
                stats = phases.setdefault(phase, Counter())
                stats["unresolved"] += 1
                stats["non_best"] += row.played != target.best_action
                stats["legal"] += len(target.visits)
                stats["visited"] += sum(v > 0 for v in target.visits)
            opening = tuple(schedule.opening_actions)
            moves = opening + tuple(searched)
            openings[opening] += 1
            sequences[moves] += 1
            if len(moves) >= width:
                prefixes[moves[:width]] += 1
        if n != info["games"]:
            raise ValueError("Missing self-play games")
    return dict(
        games=sequences.total(),
        distinct_ids=len(ids),
        distinct_random_openings=len(openings),
        prefix_turns=turns,
        long_enough=prefixes.total(),
        distinct_prefixes=len(prefixes),
        distinct_games=len(sequences),
        repeated_games=sequences.total() - len(sequences),
        phases=phases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=MAGIC)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--turns", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(summarize(args.game, args.directories, args.turns), indent=2))
