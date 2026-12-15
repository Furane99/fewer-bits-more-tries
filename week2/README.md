# Week 2: First Cuts

Does your model survive being shrunk to 4 bits? Four bits is how most people run LLMs on laptops, and whether it is "basically free" depends on the task, the language and the method. This week you find out for yours, on a fixed set of 200 problems you will keep for the rest of the project.

Time: about 2 hours of watching and reading, 30 to 45 minutes of GPU time, 3 to 4 hours of doing.

## Watch

- MIT 6.5940 (Song Han), [Lecture 13: LLM Quantization and Deployment](https://hanlab.mit.edu/courses/2026-fall-65940) (one lecture; the video link is in the schedule). Why LLMs are harder to quantize than small networks: outlier weights and activations, and how GPTQ, AWQ and SmoothQuant deal with them.

## Read

- [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization), parts 3 and 4 (about 30 minutes). Part 3 is GPTQ and GGUF in pictures; part 4 is quantization-aware training, down to BitNet's 1.58-bit weights.
- [`common/README.md`](../common/README.md) (10 minutes). What the harness does, before you trust its numbers.

If you want more: *Quantization Hurts Reasoning?* ([arXiv:2504.04823](https://arxiv.org/abs/2504.04823)) finds 8-bit weights and activations, or 4-bit weights with 16-bit activations, close to lossless on reasoning models, and anything lower risky.

## Do

[`first_cuts.ipynb`](first_cuts.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week2/first_cuts.ipynb) · needs a T4 GPU

1. Freeze your 200 problems. They never change after this.
2. Run the 16-bit model on eight problems and read every reply next to what the grader extracted. Fix grading problems now, not in Week 5.
3. Run four configurations: `fp16`, `bnb-8bit`, `bnb-4bit` and the official `gguf-q4_k_m` file.
4. Compare them on the same problems (McNemar's test), and read where 4 bits went wrong.

Two things catch people out. Instruct models need their chat template; a wrong prompt format wrecks accuracy and looks exactly like quantization damage (the harness applies the template for you). And languages with their own digits (Bengali ৫, Devanagari ५) must be converted before grading, which the harness also does; check it worked in step 2.

## Hand in

In `mentees/<your-handle>/week2/`: `first_cuts.ipynb` with outputs and answers, `problems.jsonl`, and the `compact/` folder. Your `results.csv`, one level up, should now have four rows.

## Going further

Quantize the model yourself with GPTQ, using calibration text in your task's language, and compare it with the official checkpoint.
