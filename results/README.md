# Results

`results.csv` here is the merged table for the whole group. It stays empty until Week 6, when `python common/merge_results.py` collects every mentee's rows into it. Please don't edit it in your pull requests.

Your own rows go in `mentees/<your-handle>/results.csv`. You never write them by hand: `run()` in the harness adds one row per configuration and selector every time it finishes. Everyone uses the same columns, so the tables can be merged:

| Column | Type | Meaning | Example |
|---|---|---|---|
| `mentee` | text | Your GitHub handle, lowercase | `example` |
| `model` | text | Base model name | `Qwen2.5-1.5B-Instruct` |
| `quant_method` | text | `none`, `bnb`, `gguf`, `rtn`, `awq` or `gptq` | `gguf` |
| `bits` | number | Nominal bits (16, 8, 4, ...). The real bits per weight are in `notes` as `bpw=` | `4` |
| `task` | text | Short task ID, lowercase, no spaces | `mgsm_bn` |
| `n_problems` | integer | Size of your fixed evaluation set | `200` |
| `n_samples` | integer | Samples per problem (1 for greedy) | `64` |
| `selector` | text | `greedy`, `first` (one sample), `majority`, `verifier` or `oracle` (any sample right) | `majority` |
| `accuracy` | 0–1 | Share of problems correct under that selector | `0.42` |
| `weights_gb` | number | Size of the weights (the file size for GGUF, AWQ and GPTQ) | `1.16` |
| `peak_mem_gb` | number | Peak GPU memory during the run (blank with vLLM, which reserves memory up front) | `3.9` |
| `wall_clock_s` | number | Seconds spent generating (loading the model not included) | `812` |
| `tokens_generated` | integer | Total new tokens | `2310442` |
| `gpu` | text | GPU name | `T4` |
| `notes` | text | Settings, written by `run()`; no commas | `quant=gguf-q3_k_m backend=hf T=0.0 bpw=4.80` |
