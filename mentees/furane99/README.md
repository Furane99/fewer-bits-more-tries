# Hindi arithmetic and low-bit quantization: @furane99

**Question:** How does reducing the precision of Qwen2.5-1.5B-Instruct affect its accuracy, memory use and generation speed on Hindi arithmetic word problems? Are problems that need more calculation steps affected more?

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Task and evaluation:** Hindi grade-school arithmetic using the Hindi translation fields from the AI4Bharat Indic-GSM8K test split. I compare the final numerical answer with the reference answer after normalising digits and number formatting.

## Progress

| Week | Status | Main files |
|---|---|---|
| 1 | Complete | [Week 1 experiments](week1/) · [project pitch](week1/pitch.md) |
| 2 | In progress | [Week 2 experiment files](week2/) |
| 3 | Not started | Quality Cliff |
| 4 | Not started | More Tries |
| 5 | Not started | Break-Even Point |
| 6 | Not started | Report and demo |

The Week 2 comparison uses one frozen set of 200 Hindi questions for every configuration. I will add the measured results and update this page after the runs and analysis finish.
