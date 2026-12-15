# Fewer Bits, More Tries

Shrinking LLMs, and buying back quality with speed. A six-week guided project for WiDS 6.0, about 7 to 9 hours a week.

The question for all six weeks: **if you shrink a language model until it starts making mistakes, can asking it many times win the quality back, using the same memory and time?**

New chips such as Taalas's HC1 hardwire a whole language model into silicon, which makes tokens very fast and very cheap. The catch is that every weight has to be squeezed into a few bits. Cheap tokens also make a second trick affordable: ask many times and keep the best answer. Whether the second trick can pay for the first is still argued about. In six weeks you will produce your own evidence, on a model that runs on a free GPU and a task you choose.

---

**Week 1: Bits You Can See.** Shrink a tiny digits classifier from 16 bits down to 2, compile it to FPGA firmware with hls4ml, and estimate what each bit costs on a chip. Then load a real 1.5-billion-parameter language model at 16, 8 and 4 bits and ask it five questions. You end the week with a one-page pitch for your own sub-project. No GPU needed for the lab.

- [week1/](week1/)

---

**Week 2: First Cuts.** Freeze the 200 problems you will use for the rest of the project and run your model at four precisions. You learn how LLM quantization methods differ (bitsandbytes, GPTQ, AWQ, GGUF k-quants) and how to tell a real difference from noise.

---

**Week 3: The Quality Cliff.** Sweep from 8 bits down to 2, find where accuracy falls off, and read the failures to see what breaks first. This is the checkpoint week: you finish with a one-page memo and a written prediction for Stage 2.

---

**Week 4: More Tries.** Sample up to 64 answers per problem at three precisions, once, and save them. Coverage, majority voting and verifiers: how many tries until the right answer appears, and can you pick it out?

---

**Week 5: The Break-Even Point.** No GPU this week. Put every configuration on two budgets, memory and time, and find where "fewer bits, more tries" starts to beat "more bits, one try", if it ever does. Then check your prediction.

---

**Week 6: Ship It.** A four-page report, a three-minute demo, and a swap where someone else reproduces one of your figures. All results are merged into one shared table.

---

Each week's folder appears at the start of that week. Weeks 2 and 3 are Stage 1 (how quality falls as bits drop); Weeks 4 and 5 are Stage 2 (whether extra tries win it back). Stage 1 on its own is a complete result, so if Stage 2 goes wrong you still finish with something real.

## Before Week 1

1. Make accounts on GitHub, Hugging Face and Kaggle (verify your phone number on Kaggle to unlock free GPUs). Google Colab is the backup.
2. Fork this repo and read [CONTRIBUTING.md](CONTRIBUTING.md): how your folder is set up and how you hand work in.
3. If language models are new to you, watch 3Blue1Brown's [Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) (8 minutes). If you have an hour, Andrej Karpathy's [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) goes further.

## Free GPUs

Kaggle gives about 30 GPU hours a week, and its quota counts wall-clock time, so stop a notebook as soon as it finishes. For long runs use *Save Version > Save & Run All*, which runs without you watching. Colab's free T4 is usually available but not guaranteed. Only Weeks 2 to 4 need a GPU; Week 4 is the heavy one.

## What is where

```
week1/ ... week6/      one folder per week: what to watch, read and do, and the notebooks
common/                used every week: the evaluation code, templates, the submission check
mentees/<you>/         your work, one subfolder per week, plus your results.csv
results/               everyone's results, merged at the end
```

## Sub-project ideas

These are starting points, not a menu. The built-in tasks cover the first three.

- Maths word problems in Bengali, Telugu or another language (MGSM), where every answer is a number you can check.
- Python functions graded by unit tests (MBPP). Tests are the perfect way to pick the right sample in Stage 2.
- Turning requests into JSON for an agent, checked against a schema.
- The shrinking itself: a bigger model at 4 bits against a smaller one at 16 bits on the same memory, or which layers survive 2 bits.
- A small chess model graded by a real engine.

Have a better idea? Pitch it in Week 1. The only rules: a model that runs on a free GPU, and answers you can check automatically.

## Glossary

| Term | Plain meaning |
|---|---|
| Bit-width | How many bits store each weight (16, 8, 4, ...) |
| Bits per weight | The real average, including scales and any layers kept at higher precision |
| PTQ, QAT | Quantize after training; train while simulating quantization |
| GPTQ, AWQ, GGUF, NF4 | Common ways to quantize LLMs |
| KV cache | The model's memory of the text so far, one per sequence being generated |
| Coverage, pass@k | Did any of k tries get it right? |
| Majority vote | The most common answer among k tries |
| Verifier | Something that checks an answer without knowing it: unit tests, a schema |
| Pareto frontier | The configurations nothing else beats on both quality and cost |
| Quality cliff | The bit-width where accuracy falls off sharply |

Code in this repo is MIT-licensed. Datasets keep their own licences: GSM8K (MIT), MGSM (CC BY-SA 4.0), MBPP (CC BY 4.0).
