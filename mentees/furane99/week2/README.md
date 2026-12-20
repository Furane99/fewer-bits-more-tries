# Week 2: First Cuts — Hindi arithmetic

## Experiment question

Does quantizing Qwen2.5-1.5B-Instruct change how accurately it solves Hindi grade-school arithmetic problems, and how does that trade-off compare with memory use and generation speed?

## Data

The questions come from the Hindi translation fields in the test split of [AI4Bharat Indic-GSM8K](https://huggingface.co/datasets/ai4bharat/indic-gsm8k). The source test split contains 1,319 examples. I froze 200 examples using random seed 0 and saved the selected questions and reference answers in `problems.jsonl`.

This file is the fixed evaluation set for the comparison. It should not be regenerated or edited between model configurations.

The answer checker compares the final numerical answer with the reference answer. It normalises Devanagari digits to 0–9 and removes common number-formatting differences before exact matching.

## Model and configurations

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Reference: `fp16`
- Quantized runs: `bnb-8bit`, `bnb-4bit`, and `gguf-q4_k_m`
- Hardware: Google Colab NVIDIA T4

All configurations are evaluated on the same 200 questions. The comparison records exact-match accuracy, model weight size, peak GPU memory, wall-clock generation time and generated-token count. Paired differences are examined with McNemar's test.

## Run notes

The eight-question FP16 pilot was inspected before the full comparison to check the replies and answer extraction. The four-configuration run is being carried out in the Week 2 notebook. At the time this setup note was written, the BNB 8-bit run had completed and BNB 4-bit was running; the remaining run and final analysis had not yet been completed.

No full-set accuracy or efficiency result is claimed in this setup note. The final measurements belong in the executed notebook and in the parent `results.csv` file once all configurations have actually completed.

## Files

- `first_cuts.ipynb` — executed Week 2 notebook with outputs and written answers.
- `problems.jsonl` — the frozen 200-question evaluation set.
- `compact/` — compact per-run predictions and metadata produced by the shared harness. Keep the `*.jsonl` and `*.meta.json` files; the larger raw `samples/` files are not part of the submission.
- `../results.csv` — one results row per run/selector, written by the harness.

