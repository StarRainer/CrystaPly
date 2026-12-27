"""Check a local Botzone build and optionally match saved storage receipts."""

import argparse
import json
import re
import struct
from pathlib import Path

from botzone import package


def load_record(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError(f"Expected a JSON file up to 1 MiB at {path}")
    record = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=package.unique_keys
    )
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return record


def local_file(root, relative):
    path = root / relative
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Missing or linked bundle file: {relative}")
    return path


def check_file(record, data, name):
    if (
        type(record.get("bytes")) is not int
        or record["bytes"] != len(data)
        or record.get("sha256") != package.digest(data)
    ):
        raise ValueError(f"File size or SHA-256 differs from build.json: {name}")


def check_resources(root, game, storage):
    """Only open canonical paths derived from a validated storage version."""
    if not isinstance(storage, list) or len(storage) != 2:
        raise ValueError("Expected exactly one model and one search configuration")
    if not all(isinstance(r, dict) and isinstance(r.get("path"), str) for r in storage):
        raise ValueError("Invalid storage descriptor")
    parts = storage[0]["path"].split("/")
    if len(parts) != 4:
        raise ValueError("Invalid storage path")
    folder = package.storage_path(parts[2], game)
    model_name, config_name = f"{folder}/model.bin", f"{folder}/search.cfg"
    records = {r["path"]: r for r in storage}
    if set(records) != {model_name, config_name}:
        raise ValueError("Expected both files under the same game and version")

    model_path = local_file(root, model_name)
    cfg_path = local_file(root, config_name)
    if (
        model_path.stat().st_size > package.STORAGE_LIMIT - 24
        or cfg_path.stat().st_size != 24
    ):
        raise ValueError("Invalid model or search configuration size")
    model, cfg = model_path.read_bytes(), cfg_path.read_bytes()
    check_file(records[model_name], model, model_name)
    check_file(records[config_name], cfg, config_name)
    package.validate_model(model, game)
    # Re-encode the two floats and budget to check the magic and model-bound CRC.
    if cfg != package.encode_config(model, *struct.unpack_from("<ffQ", cfg, 4)):
        raise ValueError("Invalid search configuration or mismatched model")
    assets = [
        dict(
            local=str(root / name),
            remote=name.removeprefix("data/"),
            bytes=records[name]["bytes"],
            sha256=records[name]["sha256"],
        )
        for name in (model_name, config_name)
    ]
    return folder, assets


def verified_receipt(row):
    """Accept completed uploads and remote checks, including legacy receipts."""
    action = row.get("action")
    if action not in ("upload", "verify") or row.get("verified") is not True:
        return False
    # Only legacy read-only checks omitted dry_run. Upload previews can be
    # verified when the remote file already has the requested content.
    legacy = "account_id" not in row
    if row.get("dry_run") is not False and not (
        legacy and action == "verify" and "dry_run" not in row
    ):
        return False
    if not legacy or "verification" in row:
        if row.get("verification") != "remote_sha256":
            return False
    uploaded, reused = row.get("uploaded"), row.get("reused")
    if action == "verify":
        # A reconciliation verifies the file without proving who uploaded it.
        return uploaded is None and reused is None
    if legacy and "uploaded" not in row:
        # Older upload receipts only reported reuse.
        return "reused" not in row or type(reused) is bool
    return (uploaded is True and reused is False) or (
        uploaded is False and reused is True
    )


def match_receipts(assets, account, receipts):
    """Compare saved Botzone storage.py results without contacting the site."""
    if account is None and not receipts:
        return "not_checked"
    if (
        not assets
        or not re.fullmatch("[a-f0-9]{24}", account or "")
        or len(receipts) != len(assets)
    ):
        raise ValueError("Supply --account and one --receipt per storage file")
    pending = {item["remote"]: item for item in assets}
    for path in receipts:
        row = load_record(path)
        remote = row.get("remote")
        if not isinstance(remote, str) or remote not in pending:
            raise ValueError(f"Unknown or duplicate remote file in {path}")
        expected = pending.pop(remote)
        owners = [row[key] for key in ("account_id", "author_id") if key in row]
        if not owners or any(owner != account for owner in owners):
            raise ValueError(f"Wrong storage account in {path}")
        if not verified_receipt(row):
            raise ValueError(
                f"Expected a verified upload or verification receipt: {path}"
            )
        if (
            type(row.get("bytes")) is not int
            or row["bytes"] != expected["bytes"]
            or row.get("sha256") != expected["sha256"]
        ):
            raise ValueError(f"Storage receipt differs from the local file: {remote}")
    return "receipts_matched"


def verify(directory, account=None, receipts=()):
    root = directory.resolve(strict=True)
    report = load_record(local_file(root, "build.json"))
    game, persistent = report.get("game"), report.get("persistent")
    # Builds made before tree reuse was introduced have no reuse_tree field.
    reuse = report.get("reuse_tree", False)
    checks = "compiled+persistent" if persistent else "compiled+opening"
    if (
        not isinstance(game, str)
        or game not in package.GAMES
        or report.get("language") != "rs"
        or report.get("simple_io") is not True
        or type(persistent) is not bool
        or type(reuse) is not bool
        or report.get("checked") is not True
        or report.get("checks") != checks
        or report.get("artifact") != "submission.rs"
    ):
        raise ValueError(
            "Expected a checked CrystaPly Rust build with matching process mode"
        )
    source_path = local_file(root, "submission.rs")
    source = package.read_source(source_path)
    check_file(report, source, source_path.name)
    source.decode("utf-8")
    folder, assets = check_resources(root, game, report.get("storage"))
    binding = package.storage_binding(folder)
    keep = package.KEEP_ON if persistent else package.KEEP_OFF
    if (
        source.count(package.DATA_PREFIX) != 1
        or binding not in source
        or source.count(keep) != 1
        or package.ENV_MODE in source
        or f"pub mod crystaply_{game.lower()} {{".encode() not in source
        or (reuse and not persistent)
        or source.count(package.REUSE_PREFIX) != int("reuse_tree" in report)
        or ("reuse_tree" in report and package.reuse_binding(reuse) not in source)
    ):
        raise ValueError(
            "Game, storage or process settings disagree with submission.rs"
        )
    return dict(
        game=game,
        language="rs",
        protocol="simple",
        persistent=persistent,
        reuse_tree=reuse,
        source=str(source_path),
        sha256=report["sha256"],
        storage=assets,
        storage_status=match_receipts(assets, account, receipts),
    )


def main():
    parser = argparse.ArgumentParser(
        prog="python -m botzone.verify", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("directory", type=Path, help="Bundle containing build.json")
    parser.add_argument(
        "--account", help="Expected Botzone account ID for all receipts"
    )
    parser.add_argument(
        "--receipt",
        action="append",
        type=Path,
        default=[],
        help="Saved storage upload or verify JSON, once per file",
    )
    args = parser.parse_args()
    try:
        result = verify(args.directory, args.account, args.receipt)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
