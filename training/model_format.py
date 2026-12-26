"""Shape and serialized length checks shared by packing and offline inference."""

import struct


def inspect_model(model, game):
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
    if magic not in formats or channels not in (16, 24, 32, 48) or blocks > 64:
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
