"""Train a compact policy and value network on game-disjoint local records."""

import argparse
import hashlib
import io
import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import annotations, ataxx, records
from .checkpoint import Progress
from .generate import digest
from .model_format import DEPLOYABLE_WIDTHS, NATIVE_WIDTHS
from .records import future_arrows, territory_cache
from .replies import reply_indices
from .sampling import full_search_mask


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


@torch.no_grad()
def export(model, path, *, local=False):
    if model.head.in_channels not in (NATIVE_WIDTHS if local else DEPLOYABLE_WIDTHS):
        raise ValueError(
            "Unsupported export width. Use training.export for local PyTorch teachers"
        )
    model.eval()
    layers = [model.stem] + [layer for b in model.blocks for layer in (b[0], b[2])]
    with path.with_suffix(".part").open("wb") as f:
        magic = b"CPAZNET2" if model.stem[0].in_channels == 16 else b"CPAZNET1"
        if model.context:
            magic = b"CPAZNET4" if model.stem[0].in_channels == 16 else b"CPAZNET3"
        if model.game == "ataxx":
            magic = b"CPAXNET2" if model.context else b"CPAXNET1"
        f.write(struct.pack("<8sII", magic, model.head.in_channels, len(model.blocks)))
        for layer in [*layers, model.head]:
            fused = (
                nn.utils.fusion.fuse_conv_bn_eval(*layer)
                if layer is not model.head
                else layer
            )
            for tensor in (fused.weight.permute(2, 3, 1, 0), fused.bias):
                f.write(tensor.contiguous().cpu().numpy().astype("<f4").tobytes())
        for layer in model.context:
            for tensor in (layer.weight.T, layer.bias):
                f.write(tensor.contiguous().cpu().numpy().astype("<f4").tobytes())
    path.with_suffix(".part").replace(path)


class Shards:
    def __init__(
        self,
        paths,
        device,
        *,
        arrows=False,
        territory=False,
        game="amazons",
        reanalysis=(),
        policy_mix=None,
        fingerprint=False,
        full_search_only=False,
        replies=False,
        host_batches=False,
    ):
        if game not in ("ataxx", "amazons") or (
            game == "ataxx" and (arrows or territory)
        ):
            raise ValueError("Invalid features for this game")
        self.game = game
        rules = ataxx if game == "ataxx" else records
        self.side = rules.SIDE
        self.pad = rules.PAD
        if bool(reanalysis) != (policy_mix is not None) or (
            policy_mix is not None and not 0 <= policy_mix <= 1
        ):
            raise ValueError("Use reanalysis together with a policy fraction in [0, 1]")
        overlays = {}
        for file in reanalysis:
            info, rows = annotations.load(file)
            key = info["dataset_id"]
            if key in overlays:
                raise ValueError("Multiple annotations for one shard")
            overlays[key] = info, rows
        self.annotated = sum(len(rows) for _, rows in overlays.values())
        # Large teachers reserve accelerator memory for activations. Keep
        # compact records and row permutations together on the host.
        storage = torch.device("cpu") if host_batches else device
        arrays = []
        offset = 0
        examples = hashlib.sha256() if fingerprint else None
        game_ids = set()
        for path in paths:
            f = rules.make_cache(path)
            with np.load(f) as data:
                current = set(np.unique(data["games"]))
                if game_ids & current:
                    raise ValueError("Overlapping game identifiers")
                game_ids |= current
                shard = {
                    k: data[k] for k in ("planes", "ids", "weights", "outcome", "games")
                }
                overlay = overlays.pop(digest(path), None) if overlays else None
                if overlay:
                    annotations.apply(shard, path, game, *overlay, policy_mix)
                if arrows:
                    shard["future"] = future_arrows(
                        shard["games"], shard["planes"], shard["outcome"]
                    )
                if territory:
                    base = shard["planes"]
                    shard["planes"] = np.concatenate(
                        (base, territory_cache(f, base)), axis=1
                    )
                # Map future labels on the complete game. Fast moves are
                # still part of the history even when they have no loss.
                mask = full_search_mask(path, game, shard) if full_search_only else None
                if replies:
                    shard["reply"] = reply_indices(
                        shard["games"], rules.ends_turn(shard["planes"]), mask, offset
                    )
                if mask is not None:
                    shard = {key: values[mask] for key, values in shard.items()}
                offset += len(shard["games"])
                if examples is not None:
                    # Include cached arrays and derived features in the identity.
                    for key, array in shard.items():
                        examples.update(f"{key}:{array.dtype}:{array.shape}".encode())
                        if array.size:
                            examples.update(
                                memoryview(np.ascontiguousarray(array)).cast("B")
                            )
                arrays.append(
                    {k: torch.from_numpy(v).to(storage) for k, v in shard.items()}
                )
        self.fingerprint = examples.hexdigest() if examples is not None else None
        if overlays:
            raise ValueError("Reanalysis file does not match any input shard")
        self.data = {k: torch.cat([x[k] for x in arrays]) for k in arrays[0]}
        split = self.data.pop("games") % 20 == 0
        self.train = torch.where(~split)[0]
        self.valid = torch.where(split)[0]
        if not len(self.valid) or not len(self.train):
            raise ValueError("Need both training and held-out games")
        inverse, actions = rules.symmetry_tables()
        self.inverse = torch.tensor(inverse, device=device)
        self.actions = torch.tensor(actions, device=device)
        self.device = device
        print(
            json.dumps(
                dict(
                    games=len(game_ids),
                    train=len(self.train),
                    valid=len(self.valid),
                    annotated=self.annotated,
                )
            ),
            flush=True,
        )

    def _gather(self, key, rows):
        return self.data[key].index_select(0, rows).to(self.device, non_blocking=True)

    def action_batch(self, rows, transform):
        ids = self._gather("ids", rows).long()
        target = self._gather("weights", rows).float()
        return self.actions[transform, ids], ids == self.pad, target

    def reply_batch(self, rows, transform):
        replies = self.data["reply"].index_select(0, rows)
        valid = replies >= 0
        # A safe local row keeps the softmax finite on terminal positions.
        labels = self.action_batch(torch.where(valid, replies, rows), transform)
        return *labels, valid.to(self.device, non_blocking=True)

    def batch(self, rows, transform):
        planes = self._gather("planes", rows)
        x = ((planes.unsqueeze(1) >> self.inverse[transform, :, None]) & 1).float()
        x = x.view(-1, self.side, self.side, planes.size(1)).permute(0, 3, 1, 2)
        labels = self.action_batch(rows, transform)
        result = self._gather("outcome", rows).float()
        future = None
        if "future" in self.data:
            masks = self._gather("future", rows)
            future = (
                (masks.unsqueeze(1) >> self.inverse[transform, :, None]) & 1
            ).float()
        return x, *labels, result, future


def policy_value(output, indices, pad):
    flat = output.float().flatten(1)
    value = output[:, -1].float().mean((1, 2))
    raw = F.pad(flat, (0, 1)).gather(1, indices.flatten(1)).view_as(indices)
    logits = raw.sum(2).masked_fill(pad, -1e9)
    return logits, value


def losses(model, batch, mixed, auxiliary=None, reply_head=None, replies=None):
    x, indices, pad, target, result, future = batch
    with torch.autocast("cuda", enabled=mixed, dtype=torch.bfloat16):
        hidden = model.features(x)
        output = model.head(hidden)
        if auxiliary is not None:
            ownership = auxiliary(hidden).flatten(1)
        if reply_head is not None:
            prediction = reply_head(hidden)
    logits, value = policy_value(output, indices, pad)
    policy = -(F.log_softmax(logits, 1) * target).sum(1)
    value_loss = F.binary_cross_entropy_with_logits(value, result, reduction="none")
    arrow_loss = None
    if auxiliary is not None:
        ours, known = future.unbind(2)
        ce = F.binary_cross_entropy_with_logits(
            ownership.float(), ours, reduction="none"
        )
        arrow_loss = (ce * known).sum(1) / known.sum(1).clamp_min(1)
    reply_loss = None
    if reply_head is not None:
        reply_ids, reply_pad, weights, valid = replies
        # The action tables reserve a final channel for the main value head.
        padded = F.pad(prediction, (0, 0, 0, 0, 0, 1))
        scores, _ = policy_value(padded, reply_ids, reply_pad)
        reply_loss = -(F.log_softmax(scores, 1) * weights).sum(1) * valid
    return policy, value_loss, logits, value, target, result, reply_loss, arrow_loss


@torch.no_grad()
def validate(model, data, batch_size):
    model.eval()
    stats = torch.zeros(9, device=data.device)
    for rows in data.valid.split(batch_size):
        batch = data.batch(rows, 0)
        pol, val, scores, v, target, result, *_ = losses(model, batch, False)
        correct = (scores.argmax(1) == target.argmax(1)).float()
        mask = batch[0][:, 4, 0, 0] if data.game == "amazons" else torch.zeros_like(v)
        decisive = result != 0.5
        stats += torch.stack(
            [
                pol.sum(),
                val.sum(),
                (((v >= 0) == (result > 0.5)) & decisive).sum(),
                decisive.sum(),
                (correct * (1 - mask)).sum(),
                (correct * mask).sum(),
                mask.sum(),
                (~batch[2]).sum(1).float().log().sum(),
                (v.sigmoid() - result).square().sum(),
            ]
        )
    p, v, acc, fraction, move, shot, nshot, uniform, brier = (
        stats / len(data.valid)
    ).tolist()
    return dict(
        policy_ce=p,
        value_bce=v,
        value_acc=acc / fraction if fraction else None,
        move_top1=move / max(1 - nshot, 1e-9),
        shot_top1=shot / max(nshot, 1e-9) if data.game == "amazons" else None,
        uniform_ce=uniform,
        value_brier=brier,
    )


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


def throttle(device, duty_cycle, start):
    if duty_cycle < 1:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        time.sleep((time.perf_counter() - start) * (1 / duty_cycle - 1))
    return time.perf_counter()


@torch.no_grad()
def distill(data, teacher, batch_size, policy_mix, value_mix, duty_cycle=1.0):
    """Blend once in original action order. Augmentation then maps both targets."""
    if not (0 <= policy_mix <= 1 and 0 <= value_mix <= 1):
        raise ValueError("Teacher fractions must be in [0, 1]")
    teacher.eval()
    if teacher.game != data.game:
        raise ValueError("Teacher and replay games differ")
    inputs = teacher.stem[0].in_channels
    if inputs > data.data["planes"].size(1):
        raise ValueError("Missing teacher input planes")
    if value_mix:
        # Shards store binary outcomes as bytes. Soft labels need fractions.
        data.data["outcome"] = data.data["outcome"].float()
    interval = time.perf_counter()
    for step, rows in enumerate(data.train.split(batch_size), start=1):
        x, indices, pad, target, result, _ = data.batch(rows, 0)
        logits, value = policy_value(teacher(x[:, :inputs]), indices, pad)
        if policy_mix:
            weights = target.lerp(logits.softmax(1), policy_mix)
            data.data["weights"].index_copy_(0, rows, weights.to(data.data["weights"]))
        if value_mix:
            data.data["outcome"].index_copy_(
                0,
                rows,
                result.lerp(value.sigmoid(), value_mix).to(data.data["outcome"]),
            )
        if step % 32 == 0 or step * batch_size >= len(data.train):
            interval = throttle(data.device, duty_cycle, interval)


def train(args):
    if args.continue_run and (args.output / "PAUSE").exists():
        raise ValueError("Remove PAUSE before continuing this run")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    inputs = {}
    if args.checkpoint_every:
        inputs = {path: digest(path) for path in (*args.files, *args.reanalysis)}

    def weight_source(path):
        if not args.checkpoint_every:
            return path
        # Bind the bytes consumed by torch.load, even if a producer replaces
        # best.pt during distillation or initialization.
        raw = path.read_bytes()
        identity = hashlib.sha256(raw).hexdigest()
        if inputs.setdefault(path, identity) != identity:
            raise ValueError("Training inputs changed during preparation")
        return io.BytesIO(raw)

    teacher = load_frozen(weight_source(args.teacher)) if args.teacher else None
    data = Shards(
        args.files,
        device,
        arrows=args.arrow_weight > 0,
        game=args.game,
        reanalysis=args.reanalysis,
        policy_mix=args.policy_mix,
        fingerprint=bool(args.checkpoint_every),
        full_search_only=args.full_search_only,
        replies=args.reply_weight > 0,
        host_batches=args.teacher_only
        or (teacher is not None and teacher.head.in_channels not in DEPLOYABLE_WIDTHS),
        territory=args.territory
        or (teacher is not None and teacher.stem[0].in_channels == 16),
    )
    if teacher is not None:
        distill(
            data,
            teacher.to(device=device, memory_format=torch.channels_last),
            args.batch,
            args.teacher_policy,
            args.teacher_value,
            args.duty_cycle,
        )
        del teacher
        if not args.territory:
            data.data["planes"] = data.data["planes"][:, :8].contiguous()
    model = Net(
        args.width,
        args.blocks,
        16 if args.territory else 8,
        context=args.context,
        game=args.game,
    ).to(device=device, memory_format=torch.channels_last)
    if args.resume and not args.continue_run:
        state = torch.load(
            weight_source(args.resume), map_location="cpu", weights_only=True
        )
        if args.grow:
            model.grow_from(state)
        else:
            model.warm_start(state)
        del state
    params = list(model.parameters())
    auxiliary = None
    if args.arrow_weight > 0:
        # A training-only head. Checkpoints and inference stay compatible.
        auxiliary = nn.Conv2d(args.width, 1, 1).to(device)
        params.extend(auxiliary.parameters())
    reply_head = None
    if args.reply_weight > 0:
        # Isolate initialization so a paired run sees the same minibatches.
        with torch.random.fork_rng(devices=[]):
            reply_head = nn.Conv2d(args.width, model.head.out_channels - 1, 1).to(
                device
            )
        params.extend(reply_head.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, fused=device.type == "cuda")
    steps = args.epochs * math.ceil(len(data.train) / args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, args.lr, total_steps=steps)
    progress = Progress(
        args,
        data,
        mixed,
        rng,
        model,
        auxiliary,
        optim,
        schedule,
        reply_head,
        inputs=inputs,
    )
    progress.start(args.continue_run, export)
    for _ in range(len(progress.history), args.epochs):
        start = time.perf_counter() - progress.seconds
        model.train()
        if progress.order is None:
            order = torch.randperm(len(data.train), device=data.train.device)
            progress.order = data.train[order]
        batches = progress.order.split(args.batch)
        interval = time.perf_counter()
        for step in range(progress.batch + 1, len(batches) + 1):
            rows = batches[step - 1]
            optim.zero_grad(set_to_none=True)
            transform = rng.randrange(8)
            batch = data.batch(rows, transform)
            replies = (
                data.reply_batch(rows, transform) if reply_head is not None else None
            )
            policy, value, *_, reply, arrow = losses(
                model, batch, mixed, auxiliary, reply_head, replies
            )
            loss = policy + args.value_weight * value
            if reply is not None:
                loss = loss + args.reply_weight * reply
            if arrow is not None:
                loss = loss + args.arrow_weight * arrow
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            schedule.step()
            if progress.every and progress.step(step, time.perf_counter() - start):
                return
            if step % 32 == 0 or step == len(batches):
                interval = throttle(device, args.duty_cycle, interval)
        stats = validate(model, data, args.batch)
        score = stats["policy_ce"] + args.value_weight * stats["value_bce"]
        if not math.isfinite(score):
            raise ValueError("Non-finite validation loss")
        progress.finish_epoch(model, export, stats, score, time.perf_counter() - start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--game", choices=("amazons", "ataxx"), default="amazons")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=NATIVE_WIDTHS, default=16)
    parser.add_argument(
        "--teacher-only",
        action="store_true",
        help="keep PyTorch weights for distillation and skip the Rust export",
    )
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--arrow-weight", type=float, default=0.0)
    parser.add_argument(
        "--reply-weight",
        type=float,
        default=0.0,
        help="training-only loss for predicting the opponent's next policy",
    )
    parser.add_argument("--territory", action="store_true")
    parser.add_argument(
        "--context", action="store_true", help="pool global features in each block"
    )
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    parser.add_argument("--duty-cycle", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--full-search-only",
        action="store_true",
        help="train and validate only on decisions assigned the multiplied --deepen budget",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="STEPS",
        help="save last.pt every N optimizer steps and enable the PAUSE file",
    )
    parser.add_argument(
        "--continue-run",
        action="store_true",
        help="repeat the same training command and restore last.pt in --output",
    )
    parser.add_argument("--teacher", type=Path, help="frozen PyTorch checkpoint")
    parser.add_argument("--teacher-policy", type=float, default=0.0)
    parser.add_argument("--teacher-value", type=float, default=0.0)
    parser.add_argument(
        "--reanalysis",
        type=Path,
        action="append",
        default=[],
        help="search annotations, at most one per input shard",
    )
    parser.add_argument(
        "--policy-mix", type=float, help="fraction from reanalysis in [0, 1]"
    )
    parser.add_argument(
        "--grow", action="store_true", help="allow a wider or deeper model on resume"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    if args.width not in DEPLOYABLE_WIDTHS and not args.teacher_only:
        parser.error(
            "this width requires --teacher-only and a separate student for deployment"
        )
    if args.checkpoint_every < 0 or (args.continue_run and not args.checkpoint_every):
        parser.error("set a positive --checkpoint-every to continue a run")
    weights = (args.value_weight, args.arrow_weight, args.reply_weight)
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("expected a finite positive learning rate")
    if any(not math.isfinite(w) or w < 0 for w in weights):
        parser.error("expected finite nonnegative loss weights")
    if args.game == "ataxx" and (args.arrow_weight or args.territory):
        parser.error("arrow and territory targets require Amazons")
    if not (0 <= args.teacher_policy <= 1 and 0 <= args.teacher_value <= 1):
        parser.error("teacher fractions must be in [0, 1]")
    if bool(args.teacher) != bool(args.teacher_policy or args.teacher_value):
        parser.error("provide --teacher together with at least one positive fraction")
    if args.teacher and args.reanalysis:
        parser.error("use separate runs for teacher distillation and reanalysis")
    if args.grow and not args.resume:
        parser.error("--grow requires --resume")
    if not (0 <= args.blocks <= 64 and args.epochs > 0 and args.batch > 0):
        parser.error("expected 0..64 blocks and positive epochs and batch size")
    if not (0 < args.memory_fraction <= 1 and 0 < args.duty_cycle <= 1):
        parser.error("expected memory fraction and duty cycle in (0,1]")
    train(args)


if __name__ == "__main__":
    main()
