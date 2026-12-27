"""Checks for Rust model files shared by training, local play and packaging."""

import math
import struct

DEPLOYABLE_WIDTHS = (16, 24, 32, 48)
NATIVE_WIDTHS = (*DEPLOYABLE_WIDTHS, 128)


def inspect_model(model, game, *, local=False):
    """Check serialized float counts before preparing any storage resources."""
    if len(model) < 16:
        raise ValueError("Truncated model header")
    magic, channels, blocks = struct.unpack_from("<8sII", model)
    if game not in ("ataxx", "amazons"):
        raise ValueError("Unknown game")
    if game == "ataxx":
        formats = {b"CPAXNET1": (8, False), b"CPAXNET2": (8, True)}
    else:
        formats = {
            b"CPAZNET1": (8, False),
            b"CPAZNET2": (16, False),
            b"CPAZNET3": (8, True),
            b"CPAZNET4": (16, True),
        }
    widths = NATIVE_WIDTHS if local else DEPLOYABLE_WIDTHS
    if magic not in formats or channels not in widths or blocks > 64:
        raise ValueError("Unsupported model for the selected game")
    planes, context = formats[magic]
    if context and not blocks:
        raise ValueError("Context models require a residual block")
    stem = (9 * planes + 1) * channels
    residual = blocks * 2 * (9 * channels + 1) * channels
    head = (channels + 1) * (18 if game == "ataxx" else 60)
    gates = blocks * (2 * channels + 1) * 2 * channels if context else 0
    if len(model) != 16 + 4 * (stem + residual + head + gates):
        raise ValueError("Model size does not match its header")
    return planes, channels, blocks, context


def validate_weights(model, game, *, local=False):
    """Match the Rust loader before launching a player, without NumPy."""
    inspect_model(model, game, local=local)
    weights = struct.iter_unpack("<f", memoryview(model)[16:])
    if not all(math.isfinite(value) for (value,) in weights):
        raise ValueError("Non-finite model weights")
