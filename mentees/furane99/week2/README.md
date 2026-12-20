# Week 2: First Cuts — Hindi arithmetic

## Experiment

I tested `Qwen/Qwen2.5-1.5B-Instruct` on 200 Hindi word problems sampled with seed 0 from the 1,319-example test split of [AI4Bharat Indic-GSM8K](https://huggingface.co/datasets/ai4bharat/indic-gsm8k). The exact same frozen questions were used for all configurations. Hindi digits and number formatting were normalised before exact-answer checking.

The four configurations were FP16, bitsandbytes 8-bit, bitsandbytes NF4 4-bit, and GGUF Q4_K_M. All runs used greedy decoding on a Google Colab Tesla T4.

## Measured results

| Configuration | Accuracy | Weight size (GB) | Peak GPU memory (GB) | Generation time (s) | Tokens/s |
|---|---:|---:|---:|---:|---:|
| FP16 | 10.0% | 3.087 | 3.630 | 428.5 | 64.82 |
| BNB 8-bit | 12.0% | 1.777 | 2.438 | 1964.2 | 17.84 |
| BNB NF4 4-bit | 8.0% | 1.122 | 1.755 | 733.2 | 90.83 |
| GGUF Q4_K_M | 10.0% | 1.117 | 4.099 | 506.3 | 104.11 |

The FP16 accuracy was 20/200 (10%). BNB 8-bit reached 24/200 (12%), BNB NF4 16/200 (8%), and GGUF Q4_K_M 20/200 (10%). The small accuracy differences were not statistically significant in the paired McNemar tests. GGUF Q4_K_M was 2 percentage points above BNB NF4, but the direct paired test gave p = 0.5413. The harness loaded the GGUF weights through Transformers after dequantizing the checkpoint; therefore, the reported 4.099 GB peak is specific to this loading path and should not be read as the runtime memory of a packed llama.cpp GGUF deployment.

## Interpretation and limitation

The published Qwen2.5-1.5B-Instruct GSM8K score is 73.2%, but this experiment uses Hindi-translated questions and a different prompt and evaluation setup, so the numbers are not directly comparable. The low absolute accuracy is an important result and a limitation of this Hindi task/model setup; it should not be presented as a like-for-like reproduction of the English benchmark.

The inspected GGUF errors included using subtraction instead of division, applying a fraction to the wrong quantity, adding an unnecessary factor, and losing repeated counts in multi-step problems. These are examples from the fixed set, not proof that every 4-bit response fails in the same way.

## Files

- `first_cuts.ipynb`: executed notebook, analysis, paired tests and written answers.
- `problems.jsonl`: frozen 200 Hindi questions and reference answers.
- `compact/`: per-problem predictions and run metadata for all four configurations.
- `../results.csv`: four measured rows written by the evaluation harness.

