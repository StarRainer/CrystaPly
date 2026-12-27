"""PyTorch policy/value network and frozen weight conversion."""

import struct
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from .model_format import DEPLOYABLE_WIDTHS, NATIVE_WIDTHS


def conv(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs)
    )


class Net(nn.Module):
    """Spatial residual trunk. The last head plane is the pooled value logit."""

    def __init__(self, width=16, blocks=2, inputs=8, *, context=False, game="amazons"):
        super().__init__()
        if inputs not in (8, 16):
            raise ValueError("Expected 8 or 16 feature planes")
        self.stem = conv(inputs, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(conv(width, width), nn.ReLU(), conv(width, width))
            for _ in range(blocks)
        )
        if game not in ("ataxx", "amazons") or (game == "ataxx" and inputs != 8):
            raise ValueError("Invalid game or input shape")
        self.game = game
        self.head = nn.Conv2d(width, 18 if game == "ataxx" else 60, 1)
        self.context = nn.ModuleList()
        if context:
            if not blocks:
                raise ValueError("Global context requires at least one block")
            for _ in self.blocks:
                layer = nn.Linear(2 * width, 2 * width)
                # Start from the unmodified residual branch on warm start.
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
                self.context.append(layer)

    def warm_start(self, state):
        """Allow an older trunk to initialize additional inputs and gates."""
        state = dict(state)
        stem = state["stem.0.weight"]
        if self.stem[0].in_channels == 16 and stem.size(1) == 8:
            state["stem.0.weight"] = F.pad(stem, (0, 0, 0, 0, 0, 8))
        if self.context and not any(k.startswith("context.") for k in state):
            for key, tensor in self.context.state_dict().items():
                state["context." + key] = torch.zeros_like(tensor)
        self.load_state_dict(state)

    @torch.no_grad()
    def grow_from(self, state):
        """Expand a validated checkpoint without changing its initial function."""
        width, inputs = state["stem.0.weight"].shape[:2]
        blocks = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
        context = any(k.startswith("context.") for k in state)
        size = self.head.in_channels
        if (
            width > size
            or blocks > len(self.blocks)
            or inputs > self.stem[0].in_channels
            or (context and not self.context)
        ):
            raise ValueError("Growth cannot remove channels, blocks, inputs or context")

        # Validate the complete source before initializing any new parameters.
        source = Net(width, blocks, inputs, context=context, game=self.game)
        source.load_state_dict(state)
        dest = self.state_dict()
        for key, old in state.items():
            new = dest[key]
            if old.shape == new.shape:
                new.copy_(old)
            elif key.startswith("context."):
                # Both input statistics and outputs are packed in two groups.
                new.zero_()
                for row in range(2):
                    a = new[row * size : row * size + width]
                    b = old[row * width : (row + 1) * width]
                    if old.ndim == 1:
                        a.copy_(b)
                    else:
                        a[:, :width].copy_(b[:, :width])
                        a[:, size : size + width].copy_(b[:, width:])
            elif key == "head.weight":
                new.zero_()
                new[:, :width].copy_(old)
            elif old.ndim == 4:
                # New filters can respond immediately, but they cannot affect
                # the old features until the cross-channel weights are trained.
                new[:width].zero_()
                new[:width, : old.shape[1]].copy_(old)
            else:
                new[:width].copy_(old)

        for block in self.blocks[blocks:]:
            block[2][1].weight.zero_()
            block[2][1].bias.zero_()
        for layer in self.context[blocks if context else 0 :]:
            layer.weight.zero_()
            layer.bias.zero_()

    def features(self, x):
        x = F.relu(self.stem(x))
        for i, block in enumerate(self.blocks):
            h = block[1](block[0](x))
            if self.context:
                # Pool the playable area before the second convolution.
                stats = torch.cat([h.mean((2, 3)), h.amax((2, 3)) / 4], 1)
                gain, bias = self.context[i](stats).chunk(2, dim=1)
                h = torch.addcmul(
                    bias[:, :, None, None], h, 1 + gain.tanh()[:, :, None, None]
                )
            x = F.relu(x + block[2](h))
        return x

    def forward(self, x):
        return self.head(self.features(x))


def policy_value(output, indices, pad):
    flat = output.float().flatten(1)
    value = output[:, -1].float().mean((1, 2))
    raw = F.pad(flat, (0, 1)).gather(1, indices.flatten(1)).view_as(indices)
    logits = raw.sum(2).masked_fill(pad, -1e9)
    return logits, value


def load_frozen(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Creating the teacher must not change student initialization or shuffling.
    with torch.random.fork_rng(devices=[]):
        model = Net(
            state["head.weight"].size(1),
            len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
            state["stem.0.weight"].size(1),
            context=any(k.startswith("context.") for k in state),
            game="ataxx" if state["head.weight"].size(0) == 18 else "amazons",
        )
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def fold_conv(layer):
    """Fold a Conv2d/BatchNorm2d pair using its running statistics."""
    kernel, norm = layer
    # Only change the mode of the two leaf copies, even during training.
    return nn.utils.fusion.fuse_conv_bn_eval(copy(kernel).eval(), copy(norm).eval())


@torch.no_grad()
def export(model, path, *, local=False):
    if model.head.in_channels not in (NATIVE_WIDTHS if local else DEPLOYABLE_WIDTHS):
        raise ValueError(
            "Unsupported export width. Use training.export for local PyTorch teachers"
        )
    layers = [model.stem] + [layer for b in model.blocks for layer in (b[0], b[2])]
    with path.with_suffix(".part").open("wb") as f:
        magic = b"CPAZNET2" if model.stem[0].in_channels == 16 else b"CPAZNET1"
        if model.context:
            magic = b"CPAZNET4" if model.stem[0].in_channels == 16 else b"CPAZNET3"
        if model.game == "ataxx":
            magic = b"CPAXNET2" if model.context else b"CPAXNET1"
        f.write(struct.pack("<8sII", magic, model.head.in_channels, len(model.blocks)))
        for layer in [*layers, model.head]:
            fused = layer if layer is model.head else fold_conv(layer)
            for tensor in (fused.weight.permute(2, 3, 1, 0), fused.bias):
                f.write(tensor.contiguous().cpu().numpy().astype("<f4").tobytes())
        for layer in model.context:
            for tensor in (layer.weight.T, layer.bias):
                f.write(tensor.contiguous().cpu().numpy().astype("<f4").tobytes())
    path.with_suffix(".part").replace(path)
