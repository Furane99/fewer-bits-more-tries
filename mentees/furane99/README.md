# Hindi arithmetic and low-bit quantization: @furane99

**Question:** How does reducing the precision of Qwen2.5-1.5B-Instruct affect its accuracy, memory use and generation speed on Hindi arithmetic word problems?

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Task and evaluation:** Hindi grade-school arithmetic using the Hindi translation fields from the AI4Bharat Indic-GSM8K test split. The final numerical answer is checked by exact matching after normalising digits and number formatting.

## Progress

| Week | Status | Main files |
|---|---|---|
| 1 | Complete | [Week 1 experiments](week1/) · [project pitch](week1/pitch.md) |
| 2 | Complete | [Week 2 experiment](week2/) · [results](results.csv) |
| 3 | Not started | Quality Cliff |
| 4 | Not started | More Tries |
| 5 | Not started | Break-Even Point |
| 6 | Not started | Report and demo |

Week 2 compares FP16, BNB 8-bit, BNB NF4 4-bit and GGUF Q4_K_M on the same frozen 200 Hindi questions. The results and their limitations are discussed in the Week 2 notebook.
