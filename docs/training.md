# Local training and inference

Use Python 3.11 or later from the repository root. The configuration checker
uses the standard library and runs on a CPU.

```sh
python -m training configs/amazons.toml
python -m unittest discover -s training
```

Expected output from the first command is `amazons  8x8  move -> shoot`.
Invalid configuration produces a diagnostic and a nonzero exit code.

[Game metadata](../configs/amazons.toml) specifies a game ID, positive board
dimensions, and ordered decision phases. These describe the Rust ruleset.
Changing the metadata alone cannot change the board or the legal moves.

Use `python -m training configs/ataxx.toml` for Ataxx metadata. The
[Ataxx guide](ataxx.md#train-and-play) covers its self-play generator,
`training.fit --game ataxx` and export checks. The examples below use
Amazons, the default game for the shared trainer.

## Build a small training run

Use an isolated Python environment. Install the optional dependencies with
`python -m pip install ".[neural]"`. A CPU can run the small example below.
For larger runs, use a CUDA-enabled PyTorch installation. Keep generated
data and models in the ignored directories below.

```sh
cargo build --locked --release -p crystaply-amazons --examples
cargo build --locked --release -p crystaply-botzone
python -m training.initialize amazons checkpoints/demo-seed.bin --seed 7
python -m training.generate amazons datasets/demo --generator target/release/examples/distill --start 0 --games 40 --visits 32 --workers 2 --model checkpoints/demo-seed.bin
python -m training.fit datasets/demo/selfplay.bin --device cpu --epochs 2 --output checkpoints/demo
python -m training.parity target/release/examples/infer checkpoints/demo
```

On Windows, append `.exe` to the executable names. The example exercises the
pipeline with a small sample. A successful parity report lists the number of
positions, legal actions and maximum errors. It rejects missing or duplicated
actions and non-finite predictions. Measure playing strength separately.
Use fresh dataset and output paths when repeating the example.

Both generators need weights for their game. `training.initialize` creates a
random network with the trainer's default architecture and exports it for
Rust. It uses the CPU, takes an optional `--seed` and refuses to replace a
file. Use the same software versions and seed to reproduce the initial
weights. In later rounds, supply the previous model's `best.bin` instead.

The Rust command `distill FILE START_ID GAMES VISITS WORKERS MODEL`
starts from the standard board, varies the opening and records each
decision after that opening. It uses neural PUCT by default.
The visit count applies to queen moves. Shots receive half as many simulations,
with a minimum of one. Solved winning positions put their target mass on a
proven win. Both stages of a turn receive the same game outcome.

The following optional switches change self-play while preserving the shard
format and the full search distribution for each decision. A turn consists
of a queen move and its shot. Count turns from zero, including the random
opening.

- `--deepen BEFORE ONE_IN FACTOR` multiplies the budget by `FACTOR` on
  average once per `ONE_IN` decisions before turn `BEFORE`. The teacher
  draws separately for each move and shot.
- `--root-noise WEIGHT TOTAL` mixes an independent Dirichlet draw into the
  network priors at each search root. For K legal decisions each component
  has shape TOTAL / K. A queen move and the subsequent shot have separate
  legal sets and draws. Use a model, a weight in [0, 1] and a total
  concentration in [1e-6, 1e6]. The game ID and absolute decision index
  determine the draw independently of worker or batch order. A single
  legal action needs no noise.
- `--temperature TURN EARLY LATE` samples from visits raised to the power
  1 / temperature. Use EARLY before TURN and LATE from TURN onwards.
  Zero takes a most visited action, one samples proportionally to visits.
  Both phases of an Amazons turn use the same temperature. Neither setting
  changes the stored counts. Choose this schedule or `--sharpen`.
- `--sharpen AFTER ONE_IN` starts at turn `AFTER`. Sample proportionally
  to visits once per `ONE_IN` decisions on average and take the most
  visited action otherwise.

Use positive integers for the frequencies and multiplier. With all switches
omitted, the default sampler keeps its original seed sequence. Compare models
on the same held-out games when changing the sampling distribution.

To randomize search cost throughout a game, set BEFORE above its turn
limit. For example, `--visits 32 --deepen 401 4 13` requests 32 simulations
on fast moves and 416 on one move in four on average. This averages 128
requested simulations before proofs and tree reuse. Shots use half the
base budget and an independent draw. Use `training.fit --full-search-only`
with the generated shards and their manifests to keep only decisions
assigned the larger budget in both splits. A proof may finish early.
Fast moves remain in the trajectory for legal replay and future labels.
Every input must have a multiplier above one. Ensure both splits have
full searches. Compare actual evaluator calls, wall time, games and retained
examples when matching compute.

Use a fresh file for each run and disjoint ranges of game IDs. Include multiple
files as positional arguments to `training.fit`. Every game whose ID is
divisible by 20 goes to validation. Rotations and reflections transform the
training inputs and action labels together. Leave match openings out of
training and choose them independently of model selection.

## Search evidence and training targets

Training reads v2 (`CPAZ02` and `CPAX02`) and v3 (`CPAZ03` and `CPAX03`)
shards for Amazons and Ataxx. Regenerate v1 shards with the current
tools. Keep game IDs disjoint and in the signed
64-bit nonnegative range. Model export formats are unchanged.

To keep provenance, use `python -m training.generate amazons datasets/run
--generator target/release/examples/distill --model checkpoints/demo/best.bin
--start 60 --games 40 --visits 32`. For Ataxx select `ataxx`, `ataxx_selfplay` and
Ataxx weights. This creates a fresh directory with `selfplay.bin` and `manifest.json`.
The manifest records the seed range (game IDs), scheduling options, working
checkout revision and digests of the generator, model and shard. Generation
replays every game before publishing the directory. An interrupted run leaves
the destination available for a fresh attempt. Existing runs are never replaced.

### Optional search targets

The two optional self-play modes below write v3.
Every searched decision adds one little-endian unsigned 32-bit weight
per legal action between the search header and the original action/visit
entries. The action order is unchanged. Existing v2 files derive labels
from visits and proofs. The trainer normalizes either representation.
Exact wins and draws always use the proven action. Unlabeled opening moves
are unchanged. Reanalysis runs clean PUCT on the historical positions,
so omit `--verify` when using v3 inputs.

- `--forced-playouts K` uses the [KataGo exploration and pruning approach](https://arxiv.org/abs/1902.10565).
  After an action is visited, the root prioritizes it while its visits are
  below the square root of K times its search prior times total edge visits.
  A positive K is required. The most visited action keeps its count.
  Other labels can lose up to their rounded-up quota while their PUCT
  score stays below the leader at fixed Q. A residual singleton is removed.
  Play still samples the original visits. This can accompany root noise.
- `--gumbel CANDIDATES` uses [Gumbel planning](https://openreview.net/forum?id=bERaNdoegnO).
  One Gumbel draw per legal action determines the top candidates without
  replacement. Each round allocates visits across survivors and retains
  the better half by perturbed log prior plus scaled Q. The limit is
  clipped to the budget and legal action count. Odd rounds round up.
  Exact proofs take priority. The final survivor comparison chooses the move.
  Internal nodes follow the improved policy minus the fraction of visits
  already spent. Unvisited Q estimates combine the network value and the
  prior-weighted mean of visited Q values. The implementation uses the
  games' fixed reward range. The target omits the Gumbel draws and
  quantizes the improved probabilities in units of 2^-24. A fresh tree
  is required. Omit `--reuse-tree`, `--sharpen`, `--temperature`,
  `--root-noise` and `--forced-playouts` in this mode.

For example, add `--gumbel 8` to the
Amazons generation command above and choose a fresh output directory.
Use the same evaluator, game IDs and budget to compare plain PUCT.
Report actual evaluator calls and wall time as well as the nominal cap.

Run `python -m training.diversity amazons datasets/demo --turns 8` on one or
more generation directories. The report counts distinct random openings,
fixed-length prefixes and full action sequences. Games shorter than the
prefix are counted only in the opening and full-game figures. For Amazons,
the replay reconstructs the missing opening from the seed and checks its
final board. A turn includes both decisions. Symmetric games and different
paths to the same position remain distinct. Coverage and choices away from
the search recommendation are counted separately for unresolved moves
and shots. Compare these counts alongside [paired results](arena.md).

### Self-play reuse

For native CPU PUCT self-play, add `--reuse-tree` to follow the actual
sampled action after each decision. This is opt-in and works with multiple
workers. Amazons can inherit both the move and shot subtrees. Ataxx checks
the full repetition history. Each game starts with a fresh session. The
batched backends reject the switch. The Botzone player has its own
[process and tree settings](botzone.md#persistent-play).

A sampled child with `h` visits has already completed `h - 1` child
simulations. Only the remaining work counts against the next decision's
fixed total. A missing, incomplete or oversized subtree triggers a fresh
search. This also covers a smaller shooting budget or a return to the base
budget after `--deepen`. Search proofs can still stop early.

Use `--eval-cache ENTRIES` independently or with tree reuse. The capacity is
per active game, from 0 (default, disabled) through 1024. A cache hit requires
an identical board, including rule history, and the same ordered actions.
Each slot holds one position, value and raw logits. A collision replaces the
old entry. Games never share cached predictions. This can save evaluations
when a subtree exceeds the new budget and the search must rebuild its visits.
Memory grows with the worker count, capacity, history and action widths.

Root noise is local to each search. A promoted subtree retains its earlier
visits under clean priors, so noisy searches with and without reuse can
produce different trajectories. The evaluation cache always stores clean
predictions. Offline reanalysis uses clean priors and rejects `--verify`
for noisy source searches. Botzone play never enables self-play noise.

For an A/B check without root noise, generate two separate directories with identical seeds,
model, generator and sampling options, enabling reuse in just one. Compare
`dataset_id` to require byte-identical shards before comparing generation
times. The native PUCT manifest reports `hits` (including expanded roots
with zero child visits), `over_budget`, `inherited` child visits, newly
performed `simulations` and actual `evaluations` under `report`.
The complete training distributions include both old and new visits.
Their total, `stats.simulations`, must equal `report.inherited` plus
`report.simulations`. The generator checks this before publishing.
`report.evaluations` counts calls to the evaluator after cache lookups.
Add `report.cache_hits` to recover the number of evaluation requests.
A smaller call count can still take longer if lookups and copies are costly.

### Batched generation

Neural generation supports the same batching switches as reanalysis below.
Use one worker for a batched generator. For example, append
`--backend batch-cpu --batch-size 8
--active-roots 16` to the Amazons command. The generator searches independent
games together and writes them in game ID order. Its `stats.training` count
excludes random openings and held-out games. Different floating-point
backends can play different moves. Compare search targets on frozen games
before comparing throughput on fresh trajectories. If the supervisor itself
is forcibly terminated, its private staging directory can survive beside the
destination. It can contain model bytes. Keep the parent directory private
and discard the abandoned temporary directory once the processes have exited.

### Inspect training targets

To inspect the original search, use `samples()` on the binary file.
The last item of each row is a [Target](../training/targets.py).
Compare raw visits with the policy adjusted by the PUCT solver.

```python
from training import records  # use training.ataxx for Ataxx

searched = corrected = 0
for *_, target in records.samples("datasets/demo/selfplay.bin"):
    searched += 1
    if target.visits != target.policy_counts:
        corrected += 1
print(f"{searched} decisions with raw visits, {corrected} corrected policies")
```

| Field | Meaning |
| --- | --- |
| `actions`, `visits` | Game-specific legal action IDs and their raw child visit counts, including zeros |
| `budget` | Requested simulations for this decision after scheduling. A proof can end search early. |
| `root_value` | Search score in [−1, 1] for the player making the decision |
| `proof` | Win, loss, draw or unknown. An unresolved zero estimate and a proven draw are distinct. |
| `best_action`, `played_action` | Search recommendation and actual move. Sampling can select a different action. |
| `policy_counts` | Counts used for training. A proven win or Ataxx draw puts unit mass on the recommended action. |
| `outcome` | Final result for the same player. A win scores 1, a draw 0.5 and a loss 0. |

The [Rust writer](../training/targets.rs) stores the root value, budget,
proof and recommended action once per searched decision. The reader rebuilds
the policy from raw counts. The default trainer normalizes `policy_counts`
and learns the final outcome. It keeps the existing `records()` interface
and compact NumPy caches. Keep the binary shards for later analysis.

Consume the entire iterator to verify game endings. The Amazons reader
checks each move and shot from the first recorded position, including the
change of perspective after the shot. Both readers check consecutive proofs
from the correct player's perspective. A visited winning terminal action
must carry a win proof. Regenerate older shards that lack this evidence.
The new cache filenames force a fresh replay when reading older data.

## Reanalyze training decisions

Reanalysis runs a neural PUCT search on selected decisions from existing
games. It writes a separate binary file. The original moves, search data
and game outcomes remain available for a baseline run.

After the [small CPU run](#build-a-small-training-run), use the exported
model to generate a fresh shard. First reproduce a sample with the original
model and budgets. Then increase the visits on the same sample and train
with a mixture of both policies.

```sh
python -m training.generate amazons datasets/run-1 --generator target/release/examples/distill --start 40 --games 20 --visits 8 --model checkpoints/demo/best.bin
python -m training.reanalysis amazons datasets/run-1 --worker target/release/examples/reanalyze --model checkpoints/demo/best.bin --samples 40 --seed 7 --factor 1 --verify --output datasets/run-1/check.bin
python -m training.reanalysis amazons datasets/run-1 --worker target/release/examples/reanalyze --model checkpoints/demo/best.bin --samples 40 --seed 7 --factor 4 --output datasets/run-1/reanalysis/search-1.bin
python -m training.fit datasets/run-1/selfplay.bin --reanalysis datasets/run-1/reanalysis/search-1.bin --policy-mix 0.5 --resume checkpoints/demo/best.pt --device cpu --output checkpoints/reanalyzed
python -m training.parity target/release/examples/infer checkpoints/reanalyzed
```

For [Ataxx](ataxx.md#train-and-play), change the game to `ataxx`, add
`--game ataxx` to `training.fit`, and use the Ataxx checkpoint and executables
`ataxx_selfplay`, `ataxx_reanalyze` and `ataxx_infer`. Use fresh paths.
Windows executable paths need the `.exe` suffix.

- The sampling unit is a searched decision. IDs divisible by 20 stay in
  validation. Random openings supply replay history only. Sampling is
  uniform by default. Use `--sampling stratified` to balance decision
  phase, remaining space and legal action count. An optional `--per-game`
  cap applies before sampling. Keep the input shard, count, seed, cap and
  sampling mode fixed for paired searches. Preserve the original `selfplay.bin`
  and `manifest.json`. Current generators always write games in increasing ID
  order. Older parallel generators may have used a different physical order,
  changing the sample even with identical seeds. Insufficient samples cause
  an error.
- Each of the `--workers` processes loads the model once and replays whole
  games. Ataxx retains circular bans. Amazons starts with the first recorded
  board after the opening. Moves and shots use their own recorded budgets
  multiplied by `--factor`. The next position always follows the original action.
- `--verify` requires a neural source and compares the raw visit map, root
  value, proof and recommended action exactly. Use the original build and
  hardware for this check. Different floating-point behavior may change search.
  For a new teacher, omit `--verify`. The report includes actual simulations,
  changed recommendations, proofs and search time summed across workers.
  A changed choice can be equally good or worse. Test strength with side swaps.
  Use the JSON `stages` for wall time by phase and `workload_id` to match
  sampled keys and budgets across worker counts. Time the full command
  externally to include Python startup. Keep the inputs and model fixed.
  Run `python -m training.compare_search baseline.bin candidate.bin --exact`
  on two outputs to check ordered actions, visits, values, proofs and choices.
  Omit `--exact` to measure changes in the visit distributions and proofs.
  Mismatched input, model, budgets, masks or contradictory proofs fail either way.
- Reanalysis indexes validated game histories and packed records in memory.
  Set `--index-mib 0` to replay the file on each pass. The default 256 MiB
  allowance estimates the input and index only. It excludes search workers,
  sampled targets and output. Large inputs fall back to repeated replay.
  Training always validates the original games separately.
- The default `--backend cpu` searches one root at a time in each worker.
  Use `--backend batch-cpu` to check the same evaluator with independent
  searches in flight. Each tree waits for its own leaf before advancing.
  For 128 channels, native self-play and reanalysis apply each layer to up
  to 16 leaves at a time to reuse its weights. Larger batches are split in
  order. On x86-64 with AVX2 and FMA, a full group reuses each block of
  residual convolution weights across all 16 leaves. Narrow networks and
  single leaves run serially.
  Each worker thread retains its largest batch workspace outside the tree
  budget, up to 2.72 MiB (1.56 MiB for grids and 1.16 MiB for transforms).
  Growing the workspace can temporarily hold both allocations.
  On x86-64 with AVX2 and FMA, 32- and 48-channel networks reuse one
  transform buffer per thread. It takes 22.5 KiB for 32 channels and
  grows to 33.75 KiB for 48 channels. Products reuse space as the
  convolution consumes each transformed input. For 128 channels, single
  positions and partial groups use separate 72 KiB regions of a stack
  buffer for inputs and products.
  `--batch-size` bounds the evaluation group, `--active-roots` limits
  concurrent trees per worker and `--wait-us` caps collection time after
  the first leaf. Partial groups run immediately when there is no more work.
  `--tree-mib` is divided across workers. The scheduler reserves space for
  growth before starting a root and fails if even one tree cannot fit.
  The allowance includes retained position histories and estimated window
  results. File buffers, Python data and model weights use additional memory.
  Reports identify memory-limited decisions separately from proof stops.
  Multiple workers write separate streams merged in input order.
  Worker reports include leaf counts, batch sizes and selection, evaluation
  and backup times. Queuing overlaps selection. Per-root elapsed times
  include waits and can overlap, so use command wall time for throughput.
- With the neural extra installed, `--backend torch-cpu`, `cuda` or
  `cuda-graph` runs one native search process against a resident PyTorch
  evaluator. Set `--workers 1`. All three read the exported model and
  project legal logits in FP32. CUDA disables TF32. The graph variant
  preallocates persistent buffers for the requested batch and smaller tails.
  Use `--fixed-shape` to disable time-based collection and use one layout,
  and `--profile` to collect GPU timings. Compare the layout digest as well
  as the workload digest when repeating a measurement.
  `--gpu-mib` caps the PyTorch allocator, excluding driver and other usage.
  `--timeout` limits seconds without progress, including interpreter startup.
  Failure cancels the whole run. Retry in a new process with the original input.
- `--check-inference` additionally runs the native evaluator on every submitted
  leaf and rejects absolute value errors at or above 0.00002 or logit errors
  at or above 0.0002. For Amazons, all external backends enforce this
  comparison automatically. Differences between FP32 convolution kernels
  can exceed the value tolerance even when the best action agrees. If a
  check fails, discard the run and retry with the native CPU backend.
  For Ataxx the check is optional. Report whether it ran when timing jobs.
  For cross-backend comparisons use `training.compare_search` without
  `--exact`. Exact `--verify` is reserved for CPU search on CPU-generated data.
- Repeat `--reanalysis` for disjoint input shards, with at most one file
  per shard. The trainer checks the checksum, shard digest, game ID, absolute
  decision index, phase, legal actions, budgets and proof compatibility.
  The file also records the model and worker digests and checkout revision.
  The `training.annotations.load` helper returns this metadata and the rows.
- `--policy-mix` is required with annotations. Zero keeps the original
  policies. A positive fraction blends normalized counts by action ID before
  symmetry augmentation. One uses the new policy alone. A proven win or draw
  takes priority over a mixture, preferring the new proof if both agree.
  Unselected rows, validation games, cached arrays and value labels stay
  unchanged. Run teacher distillation separately.

### Measure offline inference on a fixed leaf trace

Use `--trace-only` on an external reanalysis run to record the actual request
order, sizes, legal actions, bit planes, window boundaries and arrival times.
Use a fresh `.bin` path under `artifacts/`. The file contains private positions,
identifiers and reply digests. Keep it local. It contains no weights and cannot
be used as training annotations. Capture runs all search checks before publishing
the trace. Use `--check-inference` for a native reference on Ataxx. Amazons
always checks every prediction against Rust. A trace is limited to 768 MiB and
100,000 batches. Reduce the sample count if necessary.

```sh
python -m training.reanalysis amazons datasets/run-1 --worker target/release/examples/reanalyze --model checkpoints/demo/best.bin --samples 40 --seed 7 --factor 1 --backend torch-cpu --trace-only --output artifacts/leaves.bin
python -m training.leaf_bench artifacts/leaves.bin --model checkpoints/demo/best.bin --mode service --depth 1
python -m training.leaf_bench artifacts/leaves.bin --model checkpoints/demo/best.bin --mode service --depth 2
```

Use `--backend cuda-graph` **at capture** for a GPU comparison. Both runs
reuse the recorded backend, model and shapes. Two lanes have separate buffers
and graph instances with shared read-only weights. Eager CUDA supports one
lane. CPU replay exercises the same bookkeeping with synchronous computation.
Each pass must reproduce the exact reply bytes for every batch. Use the same
software and device for capture and replay. A changed numerical result stops
the benchmark. Replay never reruns search or the native reference.

| Mode | Timed work after setup and warmup |
| --- | --- |
| `slot` | Predecoded views, input staging, transfers, forward, output copies, reply packing and digest verification. A complete checked pass precedes timing. |
| `service` | In-memory frames through request parsing, identity and action validation, inference, reply construction and verification. |
| `pipe` | A second Python process sends the same frames and verifies replies over binary pipes. Both ends drain at window boundaries. |

The pipe driver uses the CPB2 evaluation payloads and an offline replay
schedule. It preloads another copy of the trace. It measures transport without
Rust tree operations or search startup. The live CPB2 client still alternates
one request and one reply. Replay can enqueue adjacent recorded batches with
dependent leaves, so it measures a service capacity bound.

Compare `median_rows_per_second` on the **same trace ID**. Rows exclude padding.
Use `--repeat` for timed passes and `--profile` separately for CUDA event
durations. The three device stages can overlap. Their sums and per-batch
latencies are distinct from wall time. `--paced` in service mode follows
offsets measured at receipt during capture, including the old synchronous
waits and recording overhead. It cannot predict when a new search would issue
requests. Use unpaced measurements for saturated supply.

## Distill a larger network

For either game, use `--teacher-only` to train a PyTorch model without
automatically exporting Rust weights. A width of 128 requires this flag. The existing
`--grow --resume` and `--context` options also work in this mode. The
teacher writes `best.pt` and, when checkpointing is enabled, `last.pt`.
Only the latter contains the optimizer and the position in the training run.
For Ataxx, [play the frozen teacher offline](arena.md#compare-an-ataxx-teacher-with-a-native-model)
to measure strength at fixed simulation counts and fixed time per move.
Teacher-only runs and students learning from a 128-channel teacher keep
the replay data in host memory and transfer one batch at a time. Allow
extra host memory for concatenating the shards during startup.

For example, use the quick-start shard to train a teacher and then a
deployable student. For Ataxx use Ataxx shards and add `--game ataxx` to
both commands.

```sh
python -m training.fit datasets/demo/selfplay.bin --teacher-only --width 128 --blocks 2 --context --checkpoint-every 50 --output checkpoints/teacher
python -m training.fit datasets/demo/selfplay.bin --teacher checkpoints/teacher/best.pt --teacher-policy 0.5 --teacher-value 0.5 --output checkpoints/student
```

### Run a wide teacher in Rust

Both games support 128 channels for local inference. Convert a trusted frozen
checkpoint once. This folds batch normalization into each convolution, checks
the weights and writes a new file. The converter refuses to replace a previous
export. Use `best.pt` for conversion and keep `last.pt` for resuming training.

```sh
python -m training.export checkpoints/teacher/best.pt checkpoints/teacher/best.bin
python -m training.parity target/release/examples/infer checkpoints/teacher
python -m training.generate amazons datasets/local-teacher --generator target/release/examples/distill --model checkpoints/teacher/best.bin --start 100 --games 4 --visits 8
python -m training.reanalysis amazons datasets/local-teacher --worker target/release/examples/reanalyze --model checkpoints/teacher/best.bin --samples 8 --factor 1 --verify --output datasets/local-teacher/check.bin
```

Build the release examples first. For Ataxx, select `ataxx` and use
`ataxx_infer`, `ataxx_selfplay` and `ataxx_reanalyze` with its own model.
The default CPU backend evaluates positions entirely in Rust, sharing one
model across self-play threads. On x86-64 it uses AVX2 and FMA when available.
The local format also works with external batch inference. Time the backends
on the same openings and budgets. Keep local weights private. The Botzone
packager accepts only the deployment widths 16, 24, 32 and 48.

Pass a frozen PyTorch checkpoint to `training.fit` with `--teacher PATH`.
Set `--teacher-policy` and `--teacher-value` independently to the fraction
of each training target supplied by the teacher. Both default to zero.
At least one must be positive when using a teacher. A fraction of one
replaces the corresponding training target completely.

The teacher evaluates each training row once before optimization. Its policy
is normalized over the recorded legal actions. The value is the expected
score for the player to move. A win scores 1, a loss 0 and a draw 0.5.
An Amazons queen move and its shot have the same player.
The blended labels stay in memory and follow the same symmetry transforms
as the original samples. The shard files and validation targets stay intact.
Keep validation games out of the teacher's training history too.

Choose the student's depth, width and input planes independently. A teacher
can use territory planes even if the student omits them. Use `--resume`
for the student's starting weights. Only the student is exported. Compare
against an undistilled student with the same initialization and training
schedule. Play paired games at equal time against the same deployable
baseline. For Ataxx, use the
[teacher arena](arena.md#compare-an-ataxx-teacher-with-a-native-model)
to compare a 128-channel teacher at equal simulation counts.

## Pause and continue a training run

For either game, add `--checkpoint-every N` to a new training command.
Choose a positive number of optimizer steps. The trainer saves `last.pt`
at startup, every N updates, after each validation and on a pause request.
Frequent saves reduce the work lost to interruptions at the cost of disk I/O.
The default is zero, which disables these snapshots.

For example, using the demo shard from the quick start, run the following
in the repository root.

```sh
python -m training.fit datasets/demo/selfplay.bin --device cpu --epochs 10 --output checkpoints/long --checkpoint-every 50
```

1. Once the output directory exists, create an empty file named `PAUSE`
   inside it from another terminal. For example, run
   `python -c "from pathlib import Path; Path('checkpoints/long/PAUSE').touch()"`.
2. Wait for a JSON line with `"paused": true` and for the process to exit.
   The trainer checks the file after each optimizer update. Data preparation
   or validation may finish first. A forced exit can lose updates since
   the last completed save.
3. Remove the marker with
   `python -c "from pathlib import Path; Path('checkpoints/long/PAUSE').unlink()"`.
   Repeat the original command with `--continue-run` appended.

```sh
python -m training.fit datasets/demo/selfplay.bin --device cpu --epochs 10 --output checkpoints/long --checkpoint-every 50 --continue-run
```

Use one writer per directory. Keep the original files, arguments, device
and PyTorch version. The trainer checks the settings, input digests and
replayed examples before restoring the model, any auxiliary head, AdamW,
the scheduler, shuffled rows, augmentation and PyTorch random states.
It resumes at the next batch and rebuilds metrics and best exports from the
committed snapshot. GPU kernels can introduce numerical variation. Keep
`run.json` and `last.pt` together in the private run directory.

## Inspect and use a checkpoint

By default the trainer writes a new directory containing run settings, validation metrics
and the best PyTorch state (`best.pt`) and Rust weights (`best.bin`). Use
`--resume PATH_TO_BEST_PT` with the same width and block count to initialize
a new training run. Optimizer state starts fresh. The parity command checks
the value and every legal action logit on a deterministic set of positions.

The input planes describe friendly and opposing queens, arrows, the shooting
queen, the shot phase, the two sides' immediate reachable squares and empty
squares. Each queen move adds origin, destination and direction-distance
logits. Shots use a destination logit. The model normalizes scores over legal
actions only. A pooled logit gives the win probability for the current player.

On x86-64 CPUs with AVX2 and FMA, the Rust evaluator transforms 32-, 48- and 128-channel
residual kernels into the Winograd domain at load time. This trades temporary
memory and startup work for faster repeated inference. The serialized model
format is unchanged. Use the parity check after exporting each new model and
measure both single-position latency and complete turns, including startup.

To study model capacity, combine `--grow` with `--resume` and increase
`--width`, `--blocks`, or both. New channels start disconnected from the
old outputs. Additional residual blocks initially pass their inputs through.
The source must fit inside the requested shape. A checkpoint with global
context still needs `--context`. Compare checkpoints at equal numbers of
training examples, then compare search at equal visits and at equal time.

With `--territory`, both runtimes add eight planes. These mark adjacent
destinations, squares reached first by queen movement, squares reached first
by king movement, and squares reachable by only one side. Each pair lists
the current player first. The distance maps keep obstacles fixed. Equal
arrivals are neutral. Resuming an eight-plane model initializes the new
input weights to zero. The model file identifies the required feature set.

With `--context`, each residual block pools the mean and scaled maximum of
each channel over all 64 squares. A linear projection predicts a gain and
bias for each channel before the second convolution. Only the interior is
modulated. Resuming a plain network initializes these projections to zero
and preserves its predictions. Use at least one block and keep the flag when
resuming a context model.

The exported formats `CPAZNET3` and `CPAZNET4` correspond to the standard and
territory inputs with context enabled. Both append one input-major projection
and bias per block after the original head. Check local inference and verify
that any deployment tool supports the selected format before packaging it.

The optional `--arrow-weight` enables a training-only head that predicts which
side will shoot into each square. The labels come from later boards in the
same game. Already blocked squares, unused squares and the unobserved last
shot are excluded. The exported model has the same shape with or without
this loss. Validation and checkpoint selection use the policy and value only.

For either game, a positive `--reply-weight` adds a training-only head to
predict the opponent's first policy after the current turn. It sees only
the current position. The future legal mask and policy are supervision,
transformed with the same rotation or reflection. An Ataxx action uses
the next row. An Amazons queen move and its shot both use the opponent's
next queen move. Terminal turns contribute zero reply loss. With
`--full-search-only`, a filtered reply also contributes zero, even when a
later turn has a full search. The reply head is saved in `last.pt` for
continuation and excluded from validation, `best.pt` and `best.bin`.
Compare training time and paired results with the same inputs, seed and
main model settings, omitting `--reply-weight` for the control.

Use `--device cpu` for a CPU run. On CUDA, `--memory-fraction` limits the
PyTorch caching allocator's share of device memory. `--duty-cycle` inserts
rest periods between groups of training batches. Both accept fractions in
(0, 1] and default to 1. Neither setting enforces a hardware power limit.

To run the model locally in PowerShell, set the path for the player process.

```powershell
$previousModel = $env:CRYSTAPLY_NN_MODEL
try {
    $env:CRYSTAPLY_NN_MODEL = (Resolve-Path checkpoints/demo/best.bin).Path
    @('1', '-1 -1 -1 -1 -1 -1') | .\target\release\crystaply-botzone.exe
} finally {
    $env:CRYSTAPLY_NN_MODEL = $previousModel
}
```

PUCT uses both the learned prior and the value prediction. The local
[arena](arena.md) passes environment variables to both children. Use separate
launch environments or a frozen opponent that ignores the model variable.
The [offline builder](botzone.md#build-a-submission) keeps weights separate from source.

The public settings are intended for small demonstrations. The local adapter
accepts optional nonnegative overrides in `CRYSTAPLY_PUCT_EXPLORATION`
and `CRYSTAPLY_PUCT_FPU`. The former scales prior-guided exploration and the
latter reduces the initial value assigned to an unvisited action. Keep
competition settings and trained weights outside version control.

## Botzone user storage

The repository builds the complete submission locally. For example, after
training either game, create the `artifacts/demo` directory and save a
private `runtime.json` inside it. Both games use the same fields.
The small values here are for testing the file format.

```json
{
  "CRYSTAPLY_PUCT_EXPLORATION": 1,
  "CRYSTAPLY_PUCT_FPU": 0,
  "CRYSTAPLY_TIME_MS": 10
}
```

Both PUCT settings must be finite and nonnegative. The time budget must be
a positive integer in milliseconds. Numeric strings are accepted. An optional
`CRYSTAPLY_NN_MODEL` field is ignored. Only `--model` selects the weights.

```sh
python -m botzone.package --game Amazons --persistent --data-version demo-01 --model checkpoints/demo/best.bin --runtime artifacts/demo/runtime.json --out build/demo-01
```

For Ataxx, select `--game Ataxx` and supply its own exported `best.bin`.
Use `--single-run` for a Bot that exits after each turn. Choose a new version
for each release. Use up to 48 ASCII letters, digits, hyphens or underscores,
starting with a letter or digit. Avoid reserved device names.

The example writes `submission.rs`, `build.json`, and a private
`data/amazons/demo-01/` folder containing `model.bin` and `search.cfg`.
Ataxx uses `data/ataxx/`. Run the compiled player from the build directory
so these relative paths resolve. It uses both network heads, ignores local
environment overrides and rejects missing or inconsistent files.

The 24-byte configuration contains the four bytes `CPS1`, two little-endian
f32 values (exploration, first-play reduction), a little-endian u64 budget in
milliseconds, and a little-endian CRC-32 of the model followed by the preceding
20 configuration bytes. This detects accidental corruption. Keep the complete
bundle and runtime file private. The binary configuration is readable.

## Optional deployment

Use [the offline verifier](botzone.md#verify-a-submission) to list the
single Rust source and both storage files for the build above. The examples
here assume the persistent Amazons build in `build/demo-01`. For any other
bundle, use its verified paths, game and process mode throughout.

```sh
python -m botzone.verify build/demo-01
```

If the Botzone Skill is installed in `.agents/skills/botzone/`, its
`storage.py` manages account files and `bot.py` submits the single source.
Only the platform commands need a login. Keep the local bundle and all
receipts private.

### Match storage receipts

For each item in `storage`, pass `local` and `remote` to `storage.py upload`.
The player reads `data/amazons/demo-01/model.bin` while Botzone storage uses
`amazons/demo-01/model.bin`. The verifier supplies both paths. For the example
build above, preview both transfers with these commands.

```sh
python .agents/skills/botzone/scripts/storage.py upload build/demo-01/data/amazons/demo-01/model.bin amazons/demo-01/model.bin
python .agents/skills/botzone/scripts/storage.py upload build/demo-01/data/amazons/demo-01/search.cfg amazons/demo-01/search.cfg
```

All Bots on the account share [user storage](https://www.botzone.org.cn/userfiles).
Use a fresh version directory and keep old files for previous versions.
Check the account, paths and byte counts. After approval, append
`--apply ACCOUNT_ID` to each upload and save each JSON response as a separate
UTF-8 file. In PowerShell, pipe the output to
`Set-Content -Encoding utf8 artifacts/model.json` for the model and use
`artifacts/search.json` for the configuration. Create the parent directory
first. For existing files, `storage.py verify LOCAL REMOTE` produces a
read-only receipt. A preview alone cannot prove that the upload took place.

Replace `ACCOUNT_ID` with the expected 24-character account ID. The following
offline command accepts the two receipts in either order.

```sh
python -m botzone.verify build/demo-01 --account ACCOUNT_ID --receipt artifacts/model.json --receipt artifacts/search.json
```

The verifier compares `account_id`, `remote`, `bytes` and `sha256` with
the expected account and checked bundle. It requires `verified=true`,
`dry_run=false` and `verification=remote_sha256`. For an upload, exactly
one of `uploaded` and `reused` must be true. A read-only verification
makes no claim about who uploaded the file. The verifier accepts legacy
`author_id` receipts, including read-only checks that omit `dry_run`.
If both account fields appear, both must match. Receipts record past checks.
Repeat the remote verification if the files may have changed.

### Submit the source

For a new Bot, use `game`, a chosen name, `language`, `protocol` and `source`
from the verifier output in that order. Append `--persistent` only for a
persistent build. This command previews a closed-source Bot.

```sh
python .agents/skills/botzone/scripts/bot.py create Amazons Demo rs simple build/demo-01/submission.rs --persistent
```

For an existing Bot, preview `bot.py publish BOT_ID SOURCE` and check that
the current language, protocol, process mode and visibility match your intent.
Submit only after approval. Compare the returned source digest with `sha256`
and read back the version and settings with `bot.py info BOT_ID`. If a
submission is uncertain, use the original command with `--reconcile` in
place of `--apply ACCOUNT_ID`. Stop on a mismatch. Ladder entry is a
separate operation.
