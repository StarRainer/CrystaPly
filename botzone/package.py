"""Build and smoke-test a standalone CrystaPly submission offline."""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

from botzone.smoke import MARKER, smoke_session
from games.amazons import verify as amazons
from games.ataxx import verify as ataxx
from training.model_format import inspect_model

GAMES = {"Amazons": ("main.rs", amazons), "Ataxx": ("ataxx.rs", ataxx)}

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 4 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path):
    with path.open("rb") as stream:
        data = stream.read(LIMIT + 1)
    if not data.strip() or len(data) > LIMIT or b"\0" in data:
        raise ValueError("Expected a nonempty UTF-8 source file up to 4 MiB")
    return data


def flatten(root, crate, filename, inputs):
    """Inline the current CrystaPly layout. Reject unhandled external modules."""
    src = root / crate / "src"
    origin = src / filename
    if not origin.resolve().is_relative_to(root) or origin in inputs:
        raise ValueError("Module is outside the project or already included")
    raw = read_source(origin)
    inputs[origin] = digest(raw)
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    text = re.sub(r"(?m)^//!", "//", text)
    text = re.sub(r"(?m)^([ \t]*(?:pub )?use )crystaply_", r"\1crate::crystaply_", text)
    if crate.startswith("games/"):
        text = re.sub(
            r"(?m)^use crate::(?!crystaply_)",
            f"use crate::crystaply_{src.parent.name}::",
            text,
        )
    text = re.sub(r"(?m)^pub use (game|board)::", r"pub use self::\1::", text)

    def child(match):
        visibility, name = match.groups()
        # A module declared in policy.rs lives under policy/. Crate roots
        # and binary entry points resolve children directly under src/.
        parent = Path(filename)
        directory = (
            parent.parent
            if crate == "botzone" or parent.name in ("lib.rs", "mod.rs")
            else parent.with_suffix("")
        )
        body = flatten(root, crate, directory / (name + ".rs"), inputs)
        return f"{visibility or ''}mod {name} {{\n{body}\n}}"

    return re.sub(r"(?m)^(pub )?mod (\w+);[ \t]*$", child, text)


def bundle(root, game):
    entry, _ = GAMES[game]
    slug = game.lower()
    inputs = {}
    sections = []
    for package, crate in [
        ("engine", "crystaply_engine"),
        (f"games/{slug}", f"crystaply_{slug}"),
    ]:
        body = flatten(root, package, "lib.rs", inputs)
        sections.append(f"pub mod {crate} {{\n{body}\n}}")
    if game == "Amazons":
        sections.append("use std::convert::TryFrom;")
    sections.append(flatten(root, "botzone", entry, inputs))
    source = "\n".join(sections)
    if re.search(
        r"(?m)^\s*(?:pub\S*\s+)?mod\s+\w+\s*;|\b(?:include|include_str|include_bytes)!\s*\(",
        source,
    ):
        raise ValueError("Unresolved external Rust module or file inclusion")
    return source.encode("utf-8"), {
        path.relative_to(root).as_posix(): h for path, h in inputs.items()
    }


def git_info(root):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    try:
        revision = git("rev-parse", "--verify", "HEAD").decode("ascii")
        return {"commit": revision, "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


KEEP_OFF = b"const BOTZONE_KEEP_RUNNING: bool = false;"
KEEP_ON = b"const BOTZONE_KEEP_RUNNING: bool = true;"
ENV_MODE = b'std::env::var("CRYSTAPLY_KEEP_RUNNING").as_deref() == Ok("1")'

REUSE_PREFIX = b"self.keep_running && "
ENV_REUSE = (
    REUSE_PREFIX + b'std::env::var("CRYSTAPLY_REUSE_TREE").as_deref() == Ok("1")'
)


def reuse_binding(reuse):
    return REUSE_PREFIX + (b"true" if reuse else b"false")


def configure_protocol(source, persistent):
    # A standalone artifact must obey its descriptor even in a local test shell.
    for token in (KEEP_OFF, ENV_MODE, MARKER.encode()):
        if source.count(token) != 1:
            raise ValueError("Missing or ambiguous protocol binding in the player")
    source = source.replace(ENV_MODE, b"BOTZONE_KEEP_RUNNING")
    return source.replace(KEEP_OFF, KEEP_ON) if persistent else source


DATA_PREFIX = b"const BOTZONE_DATA: Option<&str> = "
DATA_MARKER = DATA_PREFIX + b"None;"
STORAGE_LIMIT = 256 * 1024 * 1024
PARAMS = ("CRYSTAPLY_PUCT_EXPLORATION", "CRYSTAPLY_PUCT_FPU", "CRYSTAPLY_TIME_MS")


def storage_path(version, game):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", version) or re.fullmatch(
        r"(?i)con|prn|aux|nul|(?:com|lpt)[0-9]", version
    ):
        raise ValueError("Unsafe storage version name")
    return f"data/{game.lower()}/{version}"


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def encode_config(model, exploration, fpu, millis):
    if millis <= 0 or not all(math.isfinite(v) and v >= 0 for v in (exploration, fpu)):
        raise ValueError("Invalid search settings")
    body = struct.pack("<4sffQ", b"CPS1", exploration, fpu, millis)
    return body + struct.pack("<I", zlib.crc32(body, zlib.crc32(model)))


def search_config(path, model):
    # Only the three inference settings cross the local configuration boundary.
    if path.stat().st_size > 16384:
        raise ValueError("Runtime file exceeds 16 KiB")
    try:
        cfg = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys
        )
        if not isinstance(cfg, dict) or set(cfg) - set(PARAMS) - {"CRYSTAPLY_NN_MODEL"}:
            raise ValueError
        if any(type(cfg[key]) not in (str, int, float) for key in PARAMS):
            raise ValueError
        exploration, fpu = (float(cfg[key]) for key in PARAMS[:2])
        ms = str(cfg[PARAMS[2]])
        if not re.fullmatch("[1-9][0-9]{0,19}", ms):
            raise ValueError
        return encode_config(model, exploration, fpu, int(ms))
    except (KeyError, ValueError, TypeError, OverflowError, struct.error):
        raise ValueError(
            "Expected two finite nonnegative PUCT parameters and positive integer milliseconds"
        ) from None


def validate_model(model, game):
    inspect_model(model, game.lower())


def storage_binding(folder):
    return DATA_PREFIX + f'Some("{folder}");'.encode()


def storage_assets(args, source):
    if not args.runtime or not args.data_version or not args.model:
        raise ValueError(
            "Storage requires --data-version, --runtime and --model together"
        )
    folder = storage_path(args.data_version, args.game)
    if source.count(DATA_MARKER) != 1:
        raise ValueError("Expected one storage binding in the player")
    path = args.model
    if not path.is_file() or not 16 <= path.stat().st_size <= STORAGE_LIMIT - 24:
        raise ValueError("Invalid model size or storage limit exceeded")
    model = path.read_bytes()
    validate_model(model, args.game)
    cfg = search_config(args.runtime, model)
    assets = {folder + "/model.bin": model, folder + "/search.cfg": cfg}
    return source.replace(DATA_MARKER, storage_binding(folder)), assets


def write_assets(root, assets):
    for name, data in assets.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def describe_assets(assets):
    return [
        {"path": name, "bytes": len(data), "sha256": digest(data)}
        for name, data in assets.items()
    ]


def check_dependencies(command, folder, sample, assets):
    """Test missing files independently before restoring both temporary resources."""

    def expect_failure():
        missing = subprocess.run(
            command,
            input=sample,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=folder,
            timeout=5,
        )
        if not missing.returncode or missing.stdout.strip():
            raise ValueError("Missing model or settings did not prevent play")

    expect_failure()
    write_assets(folder, assets)
    for name, data in assets.items():
        path = folder / name
        path.unlink()
        try:
            expect_failure()
        finally:
            with path.open("xb") as stream:
                stream.write(data)


def compile_source(data, assets, persistent, rules):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        src = folder / "submission.rs"
        binary = folder / ("bot.exe" if os.name == "nt" else "bot")
        src.write_bytes(data)
        # Resolve the pinned toolchain from the project even when building in a temp directory.
        subprocess.run(
            ["rustc", "-D", "warnings", "-O", str(src), "-o", str(binary)],
            cwd=ROOT,
            timeout=120,
            check=True,
        )
        sample = f"1\n{rules.FIRST}\n"
        if assets:
            check_dependencies([str(binary)], folder, sample, assets)
        if persistent:
            smoke_session([str(binary)], folder, assets=assets, rules=rules)
            return "compiled+persistent"
        result = subprocess.run(
            [str(binary)],
            input=sample,
            text=True,
            capture_output=True,
            cwd=folder,
            timeout=5,
            check=True,
        )
        if len(result.stdout.splitlines()) != 1 or not rules.play_move(
            rules.initial_board(), 0, result.stdout
        ):
            raise ValueError("Invalid move in the opening smoke test")
        return "compiled+opening"


def build(args):
    if args.out.exists():
        raise ValueError("Choose a new output directory")
    source, files = bundle(ROOT, args.game)
    assets = {}
    if any(x is not None for x in (args.model, args.runtime, args.data_version)):
        if args.persistent is None:
            raise ValueError(
                "Select --persistent or --single-run for a storage-backed player"
            )
        source, assets = storage_assets(args, source)
    persistent = bool(args.persistent)
    reuse = getattr(args, "reuse_tree", False)
    if reuse and (not persistent or (args.game == "Amazons" and not assets)):
        raise ValueError("Tree reuse requires persistent PUCT play")
    if source.count(ENV_REUSE) != 1:
        raise ValueError("Missing or ambiguous tree reuse binding")
    source = source.replace(ENV_REUSE, reuse_binding(reuse))
    source = configure_protocol(source, persistent)
    if len(source) > LIMIT:
        raise ValueError("Bundled source exceeds 4 MiB")
    _, rules = GAMES[args.game]
    checks = compile_source(source, assets, persistent, rules)
    report = dict(
        game=args.game,
        language="rs",
        simple_io=True,
        persistent=persistent,
        reuse_tree=reuse,
        artifact="submission.rs",
        bytes=len(source),
        sha256=digest(source),
        storage=describe_assets(assets),
        checked=True,
        checks=checks,
        files=files,
        git=git_info(ROOT),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / ".gitignore").write_text("*\n", encoding="ascii")
    write_assets(args.out, assets)
    (args.out / "submission.rs").write_bytes(source)
    (args.out / "build.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return report


def main():
    cli = argparse.ArgumentParser(
        prog="python -m botzone.package",
        description=__doc__,
        epilog="Supply --model, --runtime, --data-version and a mode together for neural play.",
    )
    cli.add_argument(
        "--game",
        choices=GAMES,
        default="Amazons",
        help="Game to package (default Amazons)",
    )
    cli.add_argument(
        "--out", required=True, type=Path, help="New local build directory"
    )
    cli.add_argument("--model", type=Path, help="Exported inference weights")
    cli.add_argument("--runtime", type=Path, help="Private search settings JSON")
    cli.add_argument("--data-version", help="New version under data/<game>")
    cli.add_argument(
        "--reuse-tree",
        action="store_true",
        help="Experimentally retain matched subtrees between persistent PUCT turns",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--persistent",
        action="store_true",
        default=None,
        help="Keep one process alive between turns",
    )
    mode.add_argument(
        "--single-run",
        dest="persistent",
        action="store_false",
        help="Exit after each move (default without storage)",
    )
    args = cli.parse_args()
    # Prevent local training settings and credentials from reaching subprocesses.
    for key in list(os.environ):
        if key.startswith(("BOTZONE_", "CRYSTAPLY_")):
            del os.environ[key]
    os.environ["CRYSTAPLY_TIME_MS"] = "0"
    try:
        report = build(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        cli.error(str(error))
    print(f"{report['checks']}  {args.out / 'build.json'}")


if __name__ == "__main__":
    main()
