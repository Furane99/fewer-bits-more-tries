# Week 1 Pitch: Example Mentee (@example)

*This is a worked example to show the level of detail expected. Write your own; don't copy this topic unless we've agreed it.*

## 1. My question
How far can Qwen2.5-1.5B-Instruct be shrunk before its Bengali maths answers break, and can 16 tries at 3 bits match one try at 16 bits on the same memory budget?

## 2. Model

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Why this one | Fits on a free T4 even at 16 bits; Qwen publishes its own GPTQ, AWQ and GGUF files, and the GGUF ones cover 2 to 8 bits; it gave a sensible Bengali answer in the hello notebook |
| Quantization methods I'll compare | GGUF k-quants (Q8_0 down to Q2_K) and bitsandbytes NF4 in Stage 1; the official AWQ checkpoint joins in Stage 2 |
| Bit-widths | 16, 8, 6, 5, 4, 3, 2 (GGUF covers 8 down to 2) |

## 3. Task and data

| | |
|---|---|
| Task | Grade-school maths word problems written in Bengali |
| Dataset and link | MGSM, Bengali split (250 problems). I'll keep in mind the translation errors reported in arXiv:2511.05162 |
| Licence | CC BY-SA 4.0, as listed on the dataset card; fine for research use with attribution |
| How an answer is checked | Exact match on the final number, after converting Bengali digits (০–৯) to 0–9 |
| My 200 problems | 200 of the 250, drawn with seed 0 and frozen by the Week 2 notebook in `week2/problems.jsonl` |

## 4. Metric
Accuracy: the share of the 200 problems where the last number in the reply equals the reference answer. In Week 4: coverage (pass@k), majority@k and the gap between them.

## 5. Hypothesis
Bengali accuracy will fall off a cliff one bit-width earlier than the same problems in English (around 4 bits instead of 3). Research suggests non-Latin-script languages degrade first under quantization.

## 6. Risks and plan B
- **Accuracy too low even at 16 bits** (below about 15%), which would leave no room to see a cliff. *Plan B:* switch to Qwen2.5-3B-Instruct with 4-bit as the top precision, or use the English MGSM questions as a control.
- **The model answers in English or mixes digits.** *Plan B:* the checker already normalises digits; I'll also log the reply language.

## 7. Compute plan
Kaggle (two T4s, about 30 GPU hours a week).
- **Week 2:** about 1 GPU hour.
- **Week 4:** 3 bit-widths × 200 problems × 64 samples, about 4 GPU hours (to be timed in Week 2).

## 8. What the Week 1 lab taught me
The digits model barely moved until 4 bits, then fell apart at 2. Per-channel scales delayed the collapse because one outlier stopped ruining everyone's grid. I expect the same pattern in the LLM, which is why I'm comparing the k-quants (one scale per small block of weights) with plain rounding at the same bit-width.
