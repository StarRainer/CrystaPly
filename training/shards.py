"""Self-play file formats, cache identities and manifest checks for both games."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

MAGIC = {"ataxx": b"CPAX02\0\0", "amazons": b"CPAZ02\0\0"}
EXTENDED = {"ataxx": b"CPAX03\0\0", "amazons": b"CPAZ03\0\0"}
# Earlier caches could skip the terminal win proof check on v2 shards.
CACHE_VERSION = 2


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
    return cache_identity(path, game)[0]


def cache_identity(path, game):
    """Use the same digest for the cache filename and replay validation."""
    with path.open("rb") as stream:
        if stream.read(8) not in (MAGIC[game], EXTENDED[game]):
            raise ValueError(
                f"Expected a v2 or v3 {game} shard. Regenerate older files."
            )
    dataset_id = digest(path)
    name = f"{path.name}.{game}-v{CACHE_VERSION}-{dataset_id}.npz"
    return path.with_name(name), dataset_id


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


def search_mode(options):
    """The sampler determines both the shard version and the search method."""
    candidates = options.get("gumbel")
    forced = options.get("forced_playouts")
    if candidates is not None:
        if (
            type(candidates) is not int
            or not 1 <= candidates <= 65535
            or options.get("reuse_tree")
            or options.get("root_noise")
            or options.get("temperature")
            or options.get("sharpen")
            or forced is not None
        ):
            raise ValueError(
                "Gumbel needs 1..65535 candidates, a fresh root and no other action sampler"
            )
        return 3, "gumbel"
    if forced is not None:
        # Rust reads f32. Half the smallest subnormal rounds to zero.
        if type(forced) not in (float, int) or not 2.0**-150 < forced <= 3.4028234e38:
            raise ValueError("Forced playouts need a positive finite f32 multiplier")
        return 3, "puct"
    return 2, "puct"


def check_source(info):
    if not isinstance(info, dict):
        raise ValueError("Manifest must be a JSON object")
    model_id = info.get("model_id")
    if (
        info.get("search") not in ("puct", "gumbel")
        or not isinstance(model_id, str)
        or not re.fullmatch("[0-9a-f]{64}", model_id)
    ):
        raise ValueError("Manifest must identify neural self-play and its model digest")
    version = info.get("format")
    if type(version) is not int or (version, info["search"]) != search_mode(info):
        raise ValueError("Manifest search mode or format conflicts with the sampler")


def manifest(path, game):
    data = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
    check_source(data)
    with path.open("rb") as stream:
        magic = stream.read(8)
    if (
        data.get("game") != game
        or magic != (EXTENDED if data["format"] == 3 else MAGIC)[game]
        or data.get("dataset_id") != digest(path)
    ):
        raise ValueError("Manifest does not match this shard")
    return data
