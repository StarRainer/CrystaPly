"""Recover a training run at an optimizer step, including a partial epoch."""

import json
import math

import torch

from .generate import digest


def run_settings(args, data, mixed, inputs=None):
    settings = dict(
        vars(args),
        torch_version=str(torch.__version__),
        bf16=mixed,
        train=len(data.train),
        valid=len(data.valid),
        annotated=data.annotated,
    )
    settings.pop("continue_run")
    for option in ("full_search_only", "reply_weight", "teacher_only"):
        if not settings.get(option):
            settings.pop(option, None)
    if args.checkpoint_every:
        files = [*args.files, *args.reanalysis, args.resume, args.teacher]
        current = {path: digest(path) for path in files if path is not None}
        if inputs and any(
            current[path] != identity for path, identity in inputs.items()
        ):
            raise ValueError("Training inputs changed during preparation")
        settings["inputs"] = [current[path] for path in files if path is not None]
        settings["examples"] = data.fingerprint
        settings["device_used"] = str(data.device)
    return json.loads(json.dumps(settings, default=str))


def save_atomic(state, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_history(history, value_weight):
    best = math.inf
    for epoch, row in enumerate(history, 1):
        if (
            type(row["epoch"]) is not int
            or row["epoch"] != epoch
            or row["seconds"] < 0
            or any(
                not _finite(v) and not (v is None and k in ("value_acc", "shot_top1"))
                for k, v in row.items()
            )
        ):
            raise ValueError("Invalid training history")
        score = row["policy_ce"] + value_weight * row["value_bce"]
        best = min(best, score)
        if not math.isfinite(score) or row["best"] != best:
            raise ValueError("Inconsistent best score")


def _check_tensors(tensors):
    # Verify on CPU before moving state to a device or repairing any outputs.
    for tensor in tensors.values():
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite checkpoint tensor")


def _check_adam(optimizer, saved, steps):
    # AdamW accepts missing moments and initializes them on the next update.
    # Every parameter in this trainer participates in every backward pass.
    params = optimizer.param_groups[0]["params"]
    (group,) = saved["param_groups"]
    moments = saved["state"]
    ids = list(range(len(params)))
    if group["params"] != ids or moments.keys() != set(ids if steps else []):
        raise ValueError("Inconsistent optimizer parameters")
    for i, values in moments.items():
        _check_tensors(values)
        if (
            values["step"].item() != steps
            or values["exp_avg"].shape != params[i].shape
            or values["exp_avg_sq"].shape != params[i].shape
        ):
            raise ValueError("Inconsistent optimizer state")


class Progress:
    """The committed snapshot owns the metrics and best weights as well."""

    def __init__(
        self,
        args,
        data,
        mixed,
        rng,
        model,
        auxiliary,
        optimizer,
        scheduler,
        reply_head=None,
        *,
        inputs=None,
    ):
        self.folder = args.output
        self.every = args.checkpoint_every
        self.settings = run_settings(args, data, mixed, inputs)
        self.device = data.device
        self.train = data.train
        self.rng = rng
        self.parts = dict(model=model, optimizer=optimizer, scheduler=scheduler)
        if auxiliary is not None:
            self.parts["auxiliary"] = auxiliary
        if reply_head is not None:
            self.parts["reply_head"] = reply_head
        self.history = []
        self.best_weights = None
        self.order = None
        self.batch = 0
        self.seconds = 0.0

    @property
    def best(self):
        return self.history[-1]["best"] if self.history else math.inf

    def start(self, continuing, export):
        info = self.folder / "run.json"
        if continuing:
            self.restore(info, export)
            return
        self.folder.mkdir(parents=True, exist_ok=False)
        info.write_text(json.dumps(self.settings, indent=2), encoding="utf8")
        if self.every:
            self.save()

    def save(self):
        state = dict(
            format=1,
            settings=self.settings,
            parts={k: v.state_dict() for k, v in self.parts.items()},
            rng=self.rng.getstate(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
            history=self.history,
            best=self.best_weights,
            order=self.order,
            batch=self.batch,
            seconds=self.seconds,
        )
        save_atomic(state, self.folder / "last.pt")

    def _check_progress(self, state):
        history, batch, order = state["history"], state["batch"], state["order"]
        epochs = self.settings["epochs"]
        batches = math.ceil(len(self.train) / self.settings["batch"])
        if (
            not isinstance(history, list)
            or len(history) > epochs
            or bool(history) != (state["best"] is not None)
            or type(batch) is not int
            or not 0 <= batch <= batches
            or (batch > 0) != (order is not None)
            or (batch and len(history) == epochs)
            or not _finite(state["seconds"])
            or state["seconds"] < 0
            or (not batch and state["seconds"] != 0)
        ):
            raise ValueError("Inconsistent training cursor")
        _check_history(history, self.settings["value_weight"])
        # Shards.train is sorted by torch.where and excludes held-out games.
        if order is not None and (
            not isinstance(order, torch.Tensor)
            or order.dtype != torch.long
            or order.device.type != "cpu"
            or order.layout != torch.strided
            or order.shape != self.train.shape
            or not torch.equal(order.sort().values, self.train.cpu())
        ):
            raise ValueError("Invalid training order")

        parts = state["parts"]
        if parts.keys() != self.parts.keys():
            raise ValueError("Invalid checkpoint parts")
        steps = len(history) * batches + batch
        scheduler = parts["scheduler"]
        expected = self.parts["scheduler"].state_dict()
        rates = [group["lr"] for group in parts["optimizer"]["param_groups"]]
        expected.update(last_epoch=steps, _step_count=steps + 1, _last_lr=rates)
        if (
            type(scheduler["last_epoch"]) is not int
            or type(scheduler["total_steps"]) is not int
            or type(scheduler["_step_count"]) is not int
            or not all(_finite(lr) and lr > 0 for lr in rates)
            or scheduler != expected
        ):
            raise ValueError("Inconsistent learning rate schedule")
        _check_adam(self.parts["optimizer"], parts["optimizer"], steps)
        for name in parts.keys() - {"optimizer", "scheduler"}:
            _check_tensors(parts[name])
        if state["best"] is not None:
            _check_tensors(state["best"])

    def restore(self, info, export):
        state = torch.load(
            self.folder / "last.pt", weights_only=True, map_location="cpu"
        )
        if (
            not isinstance(state, dict)
            or type(state.get("format")) is not int
            or state.get("format") != 1
            or state.get("settings") != self.settings
            or json.loads(info.read_text(encoding="utf8")) != self.settings
        ):
            raise ValueError("Training settings or inputs changed since checkpoint")
        try:
            self._check_progress(state)
            for key, part in self.parts.items():
                part.load_state_dict(state["parts"][key])
            model = self.parts["model"]
            if state["best"] is not None:
                model.load_state_dict(state["best"])
            self.rng.setstate(state["rng"])
            torch.set_rng_state(state["torch_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            elif state["cuda_rng"] is not None:
                raise ValueError("Unexpected CUDA RNG state")
        except torch.OutOfMemoryError:
            raise
        except (KeyError, TypeError, AttributeError, IndexError, RuntimeError) as exc:
            raise ValueError("Invalid training checkpoint") from exc

        self.history = state["history"]
        self.best_weights = state["best"]
        self.batch = state["batch"]
        self.seconds = state["seconds"]
        if state["order"] is not None:
            self.order = state["order"].to(self.train.device)

        # Repair interrupted exports only after the entire restore succeeds.
        # Export can allocate layers, so isolate it from the next shuffle.
        if self.best_weights is not None:
            devices = [self.device] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                self.publish_best(model, export)
                model.load_state_dict(state["parts"]["model"])
        self.write_metrics()

    def publish_best(self, model, export):
        save_atomic(model.state_dict(), self.folder / "best.pt")
        if not self.settings.get("teacher_only"):
            export(model, self.folder / "best.bin")

    def write_metrics(self):
        tmp = self.folder / "metrics.tmp"
        with tmp.open("w", encoding="utf8") as log:
            for row in self.history:
                print(json.dumps(row), file=log)
        tmp.replace(self.folder / "metrics.jsonl")

    def step(self, batch, seconds):
        self.batch = batch
        self.seconds = seconds
        paused = (self.folder / "PAUSE").exists()
        if paused or self.parts["scheduler"].last_epoch % self.every == 0:
            self.save()
        if paused:
            print(
                json.dumps(dict(paused=True, epoch=len(self.history) + 1, batch=batch)),
                flush=True,
            )
        return paused

    def finish_epoch(self, model, export, stats, score, seconds):
        improved = score < self.best
        stats.update(
            epoch=len(self.history) + 1, seconds=seconds, best=min(score, self.best)
        )
        self.history.append(stats)
        self.order = None
        self.batch = 0
        self.seconds = 0.0
        if self.every:
            if improved:
                self.best_weights = model.state_dict()
                for key, value in self.best_weights.items():
                    self.best_weights[key] = value.to("cpu", copy=True)
            self.save()
        if improved:
            self.publish_best(model, export)
        self.write_metrics()
        print(json.dumps(stats), flush=True)
