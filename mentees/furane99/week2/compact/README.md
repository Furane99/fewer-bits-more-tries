# Compact run outputs

The shared evaluation harness creates two small files for each completed configuration:

- `<run-tag>.jsonl` contains the per-question extracted answers and correctness flags.
- `<run-tag>.meta.json` records the model, quantization settings, GPU, memory use, timing and token counts.

Keep these files in this folder for the Week 2 submission. The larger raw reply files are written to `samples/` and are intentionally excluded from the Git submission. A run should only be represented here after it has completed and the harness has saved its outputs.
