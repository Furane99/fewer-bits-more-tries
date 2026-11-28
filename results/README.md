# The shared results table

`results.csv` is one table for the whole group. Every experiment adds **one row**. Rows start in Week 2; Week 1 doesn't add any.

| Column | Type | Meaning | Example |
|---|---|---|---|
| `mentee` | text | Your GitHub handle, lowercase | `example` |
| `model` | text | Base model name | `Qwen2.5-1.5B-Instruct` |
| `quant_method` | text | `none`, `gptq`, `awq`, `gguf`, `bnb` or `other` | `gptq` |
| `bits` | number | Bits per weight as advertised (16, 8, 4, …) | `4` |
| `task` | text | Short task ID, lowercase, no spaces | `mgsm_bn` |
| `n_problems` | integer | Size of your fixed evaluation set | `200` |
| `n_samples` | integer | Samples per problem (1 for greedy) | `64` |
| `selector` | text | `greedy`, `majority`, `verifier` or `oracle` | `majority` |
| `accuracy` | 0–1 | Share of problems correct under that selector | `0.42` |
| `weights_gb` | number | Weights in memory | `1.16` |
| `peak_mem_gb` | number | Peak GPU memory during the run | `3.9` |
| `wall_clock_s` | number | Seconds for the whole run | `812` |
| `tokens_generated` | integer | Total new tokens | `2310442` |
| `gpu` | text | GPU name | `T4` |
| `notes` | text | Anything a reader needs, with no commas | `GGUF Q3_K_M via llama.cpp` |

**How to add rows:** append them in your weekly pull request, without changing anyone else's rows. If two people edit the file at the same time, Git will ask you to merge; keep both sets of rows.
