"""Convert a frozen policy/value checkpoint for offline Rust inference."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .model import export, load_frozen
from .model_format import inspect_model
from .publish import publish


def export_native(checkpoint, destination):
    """Publish only a complete, finite model. Never overwrite earlier weights."""
    if destination.exists():
        raise FileExistsError(destination)
    try:
        model = load_frozen(checkpoint)
    except (KeyError, AttributeError) as exc:
        raise ValueError("Expected a frozen best.pt state dictionary") from exc
    write_native(model, destination)


def write_native(model, destination):
    """Validate a complete network before publishing to a new path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "native.bin"
        export(model, staged, local=True)
        data = staged.read_bytes()
        inspect_model(data, model.game, local=True)
        if not np.isfinite(np.frombuffer(data, dtype="<f4", offset=16)).all():
            raise ValueError("Non-finite exported weights")
        publish(staged, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_native(args.checkpoint, args.destination)


if __name__ == "__main__":
    main()
