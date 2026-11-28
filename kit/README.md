# kit/: shared code

| File | What it is | Week |
|---|---|---|
| [`00_hello.ipynb`](00_hello.ipynb) | Load Qwen2.5-1.5B-Instruct at 16, 8 and 4 bits, ask five questions (including Hindi, Bengali and JSON), and measure memory, speed and correctness. **Needs a GPU.** [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/kit/00_hello.ipynb) | 1 |
| *Evaluation harness* | One function, `run(model, quant, task, n_samples, selector)`, that writes rows to `results/results.csv` | Released with Week 2 |

## GPU tips
- **Colab:** Runtime → Change runtime type → T4 GPU.
- **Kaggle:** Settings → Accelerator → GPU T4, and turn **Internet** on.
- Kaggle's GPU quota counts wall-clock time, not GPU use, so an idle notebook burns quota. Stop the session when you're done.
