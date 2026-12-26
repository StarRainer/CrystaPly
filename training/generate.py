"""Run a Rust generator in a fresh directory and bind its inputs to a v2 shard."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

MAGIC = {"ataxx": b"CPAX02\0\0", "amazons": b"CPAZ02\0\0"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_shard(path, expected=None):
    """Bind the exact buffer consumed by replay, even across path replacement."""
    raw = memoryview(Path(path).read_bytes())
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Replayed bytes do not match the expected shard")
    return raw


def cache_path(path, game):
    with path.open("rb") as stream:
        if stream.read(8) != MAGIC[game]:
            raise ValueError(f"Expected a v2 {game} shard. Regenerate older files.")
    return path.with_name(f"{path.name}.{game}-{digest(path)}.npz")


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def manifest(path, game):
    data = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
    if (
        data["game"] != game
        or data["format"] != 2
        or data["dataset_id"] != digest(path)
    ):
        raise ValueError("Manifest does not match this shard")
    return data


def generate(args):
    if not (0 <= args.start < args.start + args.games <= 2**63):
        raise ValueError("Expected a nonempty range of nonnegative signed game IDs")
    if not (0 < args.visits < 2**32 and 0 < args.workers < 2**63):
        raise ValueError("Invalid visit or worker count")
    for schedule in (args.deepen, args.sharpen):
        if schedule and not (0 <= schedule[0] < 2**63 and 0 < schedule[1] < 2**32):
            raise ValueError("Invalid sampling schedule")
    if args.deepen and not 0 < args.visits * args.deepen[2] < 2**32:
        raise ValueError("Invalid multiplied visit count")
    generator = args.generator.resolve(strict=True)
    model = args.model
    info = dict(
        format=2,
        game=args.game,
        engine_commit=revision(),
        generator_id=digest(generator),
        model_id=digest(model) if model else None,
        search="uct" if args.game == "amazons" and not model else "puct",
        generation_seed=args.start,
        games=args.games,
        visits=args.visits,
        workers=args.workers,
        deepen=args.deepen,
        sharpen=args.sharpen,
    )
    args.directory.mkdir(parents=True, exist_ok=False)
    shard = args.directory / "selfplay.bin"
    cmd = [
        generator,
        shard,
        *(str(n) for n in (args.start, args.games, args.visits, args.workers)),
    ]
    if model:
        cmd.append(model)
    for name in ("deepen", "sharpen"):
        if info[name]:
            cmd.extend([f"--{name}", *map(str, info[name])])
    subprocess.run(cmd, check=True)
    with shard.open("rb") as stream:
        if stream.read(8) != MAGIC[args.game]:
            raise ValueError("Generator returned the wrong game or format")
    if digest(generator) != info["generator_id"] or (
        model and digest(model) != info["model_id"]
    ):
        raise ValueError("Generator or model changed during generation")
    info["dataset_id"] = digest(shard)
    with (args.directory / "manifest.json").open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
    print(shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=MAGIC)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--start", type=int, default=0, help="first game ID and seed")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--visits", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deepen", type=int, nargs=3)
    parser.add_argument("--sharpen", type=int, nargs=2)
    generate(parser.parse_args())
