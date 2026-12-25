# Training configuration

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

The current Python entry point only validates configuration. Model architecture,
training, and weight export are pending. Keep local datasets in `datasets/`,
checkpoints in `checkpoints/`, and generated artifacts in `artifacts/`.
