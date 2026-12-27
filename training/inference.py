"""FP32 inference from Rust exports or frozen training checkpoints."""

import hashlib
import io
import math
import struct
import time

import numpy as np
import torch
from torch import nn

from . import ataxx, records
from .fit import Net, load_frozen, policy_value
from .model_format import inspect_model
from .wire import BATCH, ROW

METADATA = np.dtype([("tree", "<u8"), ("seq", "<u4"), ("count", "<u2"), ("row", "<u2")])


@torch.no_grad()
def load_export(data, game):
    """Read HWIO kernels and folded biases directly. No checkpoint is needed."""
    planes, width, depth, context = inspect_model(data, game, local=True)
    params = np.frombuffer(data, dtype="<f4", offset=16)
    if not np.isfinite(params).all():
        raise ValueError("Non-finite model parameters")
    cursor = 0

    def read(shape):
        nonlocal cursor
        end = cursor + math.prod(shape)
        tensor = torch.from_numpy(params[cursor:end].reshape(shape).copy())
        cursor = end
        return tensor

    def kernel(inputs, outputs, size):
        layer = nn.Conv2d(inputs, outputs, size, padding=size // 2)
        layer.weight.copy_(read((size, size, inputs, outputs)).permute(3, 2, 0, 1))
        layer.bias.copy_(read((outputs,)))
        return layer

    with torch.random.fork_rng(devices=[]):
        model = Net(width, depth, planes, context=context, game=game)
        model.stem = kernel(planes, width, 3)
        for block in model.blocks:
            block[0] = kernel(width, width, 3)
            block[2] = kernel(width, width, 3)
        model.head = kernel(width, model.head.out_channels, 1)
        for projection in model.context:
            projection.weight.copy_(read((2 * width, 2 * width)).T)
            projection.bias.copy_(read((2 * width,)))
    if cursor != params.size:
        raise ValueError("Unexpected unused weights")
    return model.eval().requires_grad_(False)


def load_checkpoint(data, game):
    """Fold the same convolution pairs as export, without a deployment width cap."""
    model = load_frozen(io.BytesIO(data))
    if model.game != game:
        raise ValueError("Checkpoint belongs to another game")
    model.stem = nn.utils.fusion.fuse_conv_bn_eval(*model.stem)
    for block in model.blocks:
        for index in (0, 2):
            block[index] = nn.utils.fusion.fuse_conv_bn_eval(*block[index])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite checkpoint parameters")
    return model


class Slot:
    """Own all graph addresses, including the output, for one static shape."""

    def __init__(self, runner, n):
        self.runner = runner
        self.n = n
        self.graph = None
        self.signature = struct.pack("<III", n, runner.inputs, runner.columns)
        cuda = runner.device.type == "cuda"
        self.plane_host = torch.zeros(
            (n, runner.inputs + 2), dtype=torch.long, pin_memory=cuda
        )
        self.id_host = torch.full(
            (n, runner.columns), runner.pad, dtype=torch.long, pin_memory=cuda
        )
        self.host = torch.empty(
            (n, runner.columns + 5), dtype=torch.int32, pin_memory=cuda
        )
        self.echo = torch.empty((n, runner.columns), dtype=torch.int16, pin_memory=cuda)
        # These arrays share pinned storage for the entire lifetime of the slot.
        self.planes = self.plane_host.numpy()
        self.actions = self.id_host.numpy()
        self.results = self.host.numpy()
        self.projected_ids = self.echo.numpy().view("<u2")
        self.masks = self.plane_host.to(runner.device, copy=True)
        self.ids = self.id_host.to(runner.device, copy=True)
        if cuda:
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            self.uploaded = torch.cuda.Event()
            self.computed = torch.cuda.Event()
            self.done = torch.cuda.Event()
        if runner.graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output, self.projected = self.forward()
            torch.cuda.current_stream().wait_stream(stream)

    def forward(self):
        r = self.runner
        # Expand integer bit planes in NHWC order, preserving bit 63.
        x = ((self.masks[:, None, : r.inputs] >> r.shifts) & 1).float()
        x = x.view(self.n, r.side, r.side, r.inputs).permute(0, 3, 1, 2)
        scores, value = policy_value(r.model(x), r.mapping[self.ids], self.ids == r.pad)
        # Keep the four uint32 identity words in the very same output row
        # as the FP32 predictions, including during graph capture and DMA.
        token = self.masks[:, r.inputs :].view(torch.int32)
        values = (value * 0.5).tanh()[:, None].view(torch.int32)
        return torch.cat(
            (token, values, scores.view(torch.int32)), dim=1
        ), self.ids.short()

    def submit(self, masks, ids, tokens):
        r = self.runner
        count, width = ids.shape
        # Copy only real rows from the wire. Clear every unused cell before
        # replaying a graph that previously held a larger request.
        self.planes[:count, : r.inputs] = masks.view(np.int64)
        self.planes[:count, r.inputs :] = tokens if tokens is not None else 0
        self.actions[:count, :width] = ids
        self.actions[:count, width:] = r.pad
        if count < self.n:
            self.planes[count:] = 0
            self.actions[count:] = r.pad
        self.shape = count, width
        if r.streams is None:
            self._upload()
            self._download(*self._compute())
            return
        # Each graph owns its allocations. Only the read-only weights and the
        # three streams are shared. The next slot may upload during this graph.
        upload, compute, download = r.streams
        previous = torch.cuda.current_stream()
        try:
            torch.cuda.set_stream(upload)
            self._upload()
            self.uploaded.record(upload)
            torch.cuda.set_stream(compute)
            compute.wait_event(self.uploaded)
            predictions = self._compute()
            self.computed.record(compute)
            torch.cuda.set_stream(download)
            download.wait_event(self.computed)
            self._download(*predictions)
        finally:
            torch.cuda.set_stream(previous)

    def _upload(self):
        cuda = self.runner.device.type == "cuda"
        if cuda and self.runner.profile:
            self.events[0].record()
        self.masks.copy_(self.plane_host, non_blocking=cuda)
        self.ids.copy_(self.id_host, non_blocking=cuda)
        if cuda and self.runner.profile:
            self.events[1].record()

    def _compute(self):
        profile = self.runner.profile and self.runner.device.type == "cuda"
        if profile:
            self.events[2].record()
        if self.graph is None:
            result = self.forward()
        else:
            self.graph.replay()
            result = self.output, self.projected
        if profile:
            self.events[3].record()
        return result

    def _download(self, output, projected):
        cuda = self.runner.device.type == "cuda"
        if cuda and self.runner.profile:
            self.events[4].record()
        self.host.copy_(output, non_blocking=cuda)
        self.echo.copy_(projected, non_blocking=cuda)
        if cuda:
            if self.runner.profile:
                self.events[5].record()
            self.done.record()

    def finish(self, *, copy=True):
        count, width = self.shape
        if self.runner.device.type == "cuda":
            self.done.synchronize()
            if self.runner.profile:
                for i, name in enumerate(("upload", "forward", "download")):
                    self.runner.timings[name] += (
                        self.events[2 * i].elapsed_time(self.events[2 * i + 1]) / 1000
                    )
        results = self.results[:count, : width + 5]
        projected = self.projected_ids[:count, :width]
        if copy:
            return results.copy(), projected.copy()
        return results, projected


class Inference:
    """One job and model. A single host thread owns all lanes."""

    @torch.inference_mode()
    def __init__(
        self,
        data,
        game,
        backend,
        batch_size,
        *,
        fixed=False,
        profile=False,
        memory_mib=1536,
        checkpoint=False,
    ):
        if (
            backend not in ("torch-cpu", "cuda", "cuda-graph")
            or not 1 <= batch_size <= 512
        ):
            raise ValueError("Invalid inference configuration")
        self.device = torch.device("cpu" if backend == "torch-cpu" else "cuda")
        self.graph = backend == "cuda-graph"
        self.profile = profile
        self.model_id = hashlib.sha256(data).hexdigest()
        self.game = game
        self.batch_size = batch_size
        self.fixed = fixed
        self.slots = {}
        self.depth = 1
        self.pending = {}
        self.streams = None
        self.reset_metrics()
        self.side = 7 if game == "ataxx" else 8
        layout = ataxx if game == "ataxx" else records
        self.columns = layout.MAX_ACTIONS
        self.pad = layout.PAD
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("Requested CUDA backend is unavailable")
            total = torch.cuda.get_device_properties(0).total_memory
            if not 0 < memory_mib * 1024**2 <= total:
                raise ValueError("Invalid CUDA allocator allowance")
            torch.cuda.set_per_process_memory_fraction(memory_mib * 1024**2 / total)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        load = load_checkpoint if checkpoint else load_export
        self.model = load(data, game).to(self.device, memory_format=torch.channels_last)
        self.inputs = self.model.stem.in_channels
        self.shifts = torch.arange(self.side**2, device=self.device)[:, None]
        mapping = layout.symmetry_tables()[1][0]
        self.valid_id = np.any(mapping != mapping[self.pad], axis=1)
        self.legal_ids = frozenset(np.flatnonzero(self.valid_id[: self.pad]).tolist())
        self.valid_id[self.pad] = True
        self.seen = np.empty((batch_size, self.pad + 1), dtype=np.bool_)
        self.row_indices = np.arange(batch_size)[:, None]
        self.mapping = torch.as_tensor(mapping, device=self.device)
        self._slot(batch_size)

    def reset_metrics(self):
        if self.pending:
            raise ValueError("Drain all lanes before resetting metrics")
        self.sizes = {}
        self.timings = dict(
            upload=0.0, forward=0.0, download=0.0, setup=0.0, evaluate=0.0
        )
        self.order = hashlib.sha256()
        self.actual = 0
        self.padded = 0

    def _slot(self, n, lane=0):
        key = n, lane
        if key not in self.slots:
            if self.pending or self.streams is not None:
                raise ValueError("Cannot capture a new shape while pipelining")
            started = time.perf_counter()
            self.slots[key] = Slot(self, n)
            self.timings["setup"] += time.perf_counter() - started
        return self.slots[key]

    def shape(self, count):
        if not 1 <= count <= self.batch_size:
            raise ValueError("Invalid row count")
        if self.fixed:
            return self.batch_size
        return min(self.batch_size, max(32, 1 << (count - 1).bit_length()))

    @torch.inference_mode()
    def prewarm(self, counts, depth):
        """Allocate all graph addresses before enqueuing any replay."""
        if depth not in (1, 2) or self.pending or self.streams is not None:
            raise ValueError("Invalid pipeline configuration")
        cuda = self.device.type == "cuda"
        if depth == 2 and cuda and not self.graph:
            raise ValueError("Two CUDA lanes require graph replay")
        for n in sorted({self.shape(count) for count in counts}):
            for lane in range(depth):
                self._slot(n, lane)
        if cuda:
            torch.cuda.synchronize()
            if depth == 2:
                self.streams = tuple(torch.cuda.Stream() for _ in range(3))
        self.depth = depth

    def predict(self, masks, ids, *, tokens=None):
        """Inputs are uint64 bit planes and padded, ordered uint16 action IDs."""
        self._submit(masks, ids, tokens, 0, None)
        raw, projected = self._finish(0)
        return (raw[:, 4:].view(np.float32) if tokens is None else raw), projected

    @torch.inference_mode()
    def _submit(self, masks, ids, tokens, lane, batch):
        if not 0 <= lane < self.depth or lane in self.pending:
            raise ValueError("Unavailable inference lane")
        count, width = ids.shape
        if not (
            1 <= count <= self.batch_size
            and 1 <= width <= self.columns
            and masks.shape == (count, self.inputs)
            and masks.dtype == np.uint64
            and ids.dtype == np.uint16
        ):
            raise ValueError("Invalid evaluation tensor")
        if batch is not None and count == 1:
            # A one-row wire frame has no padding. Its width equals its sole
            # action count, so one set checks bounds, geometry and uniqueness.
            actions = set(ids[0].tolist())
            if len(actions) != width or not actions.issubset(self.legal_ids):
                raise ValueError("Invalid action projection or padding")
        else:
            self._check_ids(ids, count)
        n = self.shape(count)
        slot = self._slot(n, lane)
        if batch is not None:
            self.order.update(batch.tokens)
            self.order.update(batch.ids)
            self.order.update(batch.boards)
        if tokens is not None:
            self.order.update(slot.signature)
        self.pending[lane] = slot, batch, time.perf_counter()
        slot.submit(masks, ids, tokens)

    def _check_ids(self, ids, count):
        if ids.max() > self.pad:
            raise ValueError("Invalid evaluation tensor")
        # Mark (row, action) pairs. Duplicate legal IDs collapse into a
        # single mark. Repeated padding never contributes to either count.
        seen = self.seen[:count]
        seen.fill(False)
        seen[self.row_indices[:count], ids] = True
        seen[:, self.pad] = False
        if (
            np.count_nonzero(seen) != np.count_nonzero(ids != self.pad)
            or not self.valid_id[ids].all()
            or (ids[:, 0] == self.pad).any()
            or ((ids[:, :-1] == self.pad) & (ids[:, 1:] != self.pad)).any()
        ):
            raise ValueError("Invalid action projection or padding")

    def _finish(self, lane):
        slot, batch, started = self.pending[lane]
        # Wire replies become bytes before slot reuse. Direct predict() callers
        # can retain arrays across requests and need independent storage.
        raw, projected = slot.finish(copy=batch is None)
        n, count = slot.n, len(raw)
        output = raw[:, 4:].view(np.float32)
        valid_value = (
            -1 <= float(output[0, 0]) <= 1
            if count == 1
            else np.all(np.abs(output[:, 0]) <= 1)
        )
        if not valid_value or not np.isfinite(output).all():
            raise ValueError("Non-finite or out-of-range prediction")
        self.sizes[n] = self.sizes.get(n, 0) + 1
        self.actual += count
        self.padded += n - count
        self.timings["evaluate"] += time.perf_counter() - started
        del self.pending[lane]
        return raw, projected

    def submit(self, batch, lane):
        """Validate row boundaries and return the IDs used for projection."""
        n, k = batch.rows, batch.width
        if (
            METADATA.itemsize != ROW.size
            or len(batch.tokens) != BATCH.size + n * ROW.size
        ):
            raise ValueError("Incompatible request layout")
        boards = np.frombuffer(batch.boards, dtype="<u8").reshape(n, self.inputs)
        ids = np.frombuffer(batch.ids, dtype="<u2").reshape(n, k)
        if n == 1:
            _, _, count, row = ROW.unpack_from(batch.tokens, BATCH.size)
            if row or count != k:
                raise ValueError("Invalid search identities or action padding")
        else:
            self._check_rows(batch, ids)
        tags = np.frombuffer(batch.tokens, dtype="<i8", offset=BATCH.size).reshape(n, 2)
        self._submit(boards, ids, tags, lane, batch)

    def _check_rows(self, batch, ids):
        n, k = ids.shape
        metadata = np.frombuffer(batch.tokens, dtype=METADATA, offset=BATCH.size)
        counts = metadata["count"]
        if (
            counts.min() == 0
            or counts.max() != k
            or np.unique(metadata["tree"]).size != n
            or not np.array_equal(metadata["row"], np.arange(n))
            or np.any((np.arange(k) >= counts[:, None]) != (ids == self.pad))
        ):
            raise ValueError("Invalid search identities or action padding")

    def finish(self, lane):
        if lane not in self.pending:
            raise ValueError("No pending batch for this lane")
        _, batch, _ = self.pending[lane]
        results, projected = self._finish(lane)
        return batch.reply(projected.tobytes(), results.tobytes())

    def evaluate(self, batch):
        self.submit(batch, 0)
        return self.finish(0)

    def report(self):
        gpu = self.device.type == "cuda"
        return dict(
            precision="fp32",
            torch_version=str(torch.__version__),
            device=torch.cuda.get_device_name() if gpu else "cpu",
            cuda=torch.version.cuda if gpu else None,
            peak_device_bytes=torch.cuda.max_memory_reserved() if gpu else 0,
            shapes=self.sizes,
            layout_digest=self.order.hexdigest(),
            fixed_shape=self.fixed,
            rows=self.actual,
            padding=self.padded,
            profile=self.profile,
            timings=self.timings,
        )
