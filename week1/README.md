# Week 1: Bits You Can See

What does one bit cost? This week you watch the trade-off happen on a network small enough to see every effect: a 3,466-parameter digits classifier that you shrink from 16 bits to 2 and compile into FPGA firmware. Then you load a real 1.5-billion-parameter language model at three precisions, and finish with a one-page pitch for your own project.

Time: about 2 hours of watching and reading, 4 to 5 hours of doing.

## Watch

- Umar Jamil, [Quantization explained with PyTorch](https://www.youtube.com/watch?v=0VdNflU08yA) (about 50 minutes). Builds symmetric and asymmetric quantization from scratch, then post-training quantization and quantization-aware training. Everything in the lab is in here.

## Read

- Maarten Grootendorst, [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization), parts 1 and 2 (about 30 minutes). The best pictures of what a scale and a zero-point do.

If you want more: the official [hls4ml tutorial](https://github.com/fastmachinelearning/hls4ml-tutorial) (part 1) shows the tool the lab uses, on a particle-physics model.

## Do

**1. The lab.** [`bits_you_can_see.ipynb`](bits_you_can_see.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week1/bits_you_can_see.ipynb)

It runs on a CPU in under five minutes of compute (the first cell spends about two minutes installing pinned versions). You train the digits model, shrink it in Python at 16, 8, 6, 5, 4, 3 and 2 bits, compile each version with hls4ml and run it in C simulation, estimate the chip resources with rule4ml, and answer five questions.

A correct run looks roughly like this (numbers vary slightly between machines):

| Section | Expect |
|---|---|
| 2 | test accuracy around 0.97 to 0.98 |
| 4 | at 16 bits the firmware agrees with Keras on about 100% of images; at 2 bits accuracy collapses |
| 5 | estimated LUT use above 100% at 16 and 8 bits (the design does not fit the board), falling as bits drop |
| Stretch S2 | quantization-aware training recovers most of the 2-bit accuracy |

On Kaggle: Create > New Notebook > File > Import Notebook, paste the GitHub link, and turn Internet on. On your own Linux or macOS machine: `pip install -r common/requirements-lab.txt` (hls4ml also needs a C++ compiler). On Windows use WSL or Colab.

**2. Hello, LLM.** [`hello.ipynb`](hello.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week1/hello.ipynb)

Needs a GPU (Colab: Runtime > Change runtime type > T4 GPU). Loads Qwen2.5-1.5B-Instruct at 16, 8 and 4 bits, asks each the same five questions, including Hindi, Bengali and JSON, and measures memory, speed and correctness. About 25 minutes.

**3. Your pitch.** Copy [`common/templates/pitch.md`](../common/templates/pitch.md) into your week 1 folder and fill it in: one page on your model, task, bit-widths, metric and a hypothesis that could turn out wrong. There is a worked example in [`mentees/_example/week1/pitch.md`](../mentees/_example/week1/pitch.md). Pick a task you can grade automatically; the built-in ones are listed in [`common/README.md`](../common/README.md).

## Hand in

In `mentees/<your-handle>/week1/`:

- `bits_you_can_see.ipynb`, with outputs and your answers to the five questions
- `bits_plot.png`, `week1_results.json` and `env.md` (the lab writes them; fill in the "Where I ran it" row of `env.md`)
- `hello_results.csv` and `hello_answers.jsonl` (the hello notebook writes them)
- `pitch.md`

## If something goes wrong

| Problem | Fix |
|---|---|
| `hls4ml needs a C++ compiler` | install `g++`, or run on Colab |
| version conflicts after installing | restart the runtime and run from the top; don't upgrade packages mid-lab |
| `rule4ml estimate skipped` | the rest of the lab still works; your plot just has no chip-resource bars. Mention it in `env.md` |
| `hls_builds/` is large | git ignores it; delete it after the lab |

rule4ml gives estimates, not measurements (its authors report errors of 10 to 30%), so label them "estimated" in your plot.
