# Fewer Bits, More Tries
### Shrinking LLMs and buying back quality with speed · WiDS 6.0 · Guided project · 6 weeks · 7–9 hours/week

> **One question for six weeks:** if you shrink a model until it starts making mistakes, can asking it many times win the quality back, using the same memory and time?

New chips like Taalas's HC1 hardwire a whole language model into silicon and make tokens extremely fast and cheap. The catch is that every weight gets squeezed into a few bits. Cheap tokens also open a second trick: ask many times and keep the best answer. Researchers disagree about whether the second trick can pay for the first. In six weeks you'll produce your own evidence.

---

## The plan on one page

```mermaid
flowchart LR
    W1["Week 1<br/>Bits You Can See"] --> W2["Week 2<br/>First Cuts"]
    W2 --> W3["Week 3<br/>The Quality Cliff<br/>(checkpoint)"]
    W3 --> W4["Week 4<br/>More Tries"]
    W4 --> W5["Week 5<br/>The Break-Even Point"]
    W5 --> W6["Week 6<br/>Ship It"]
```

| Week | The question | What you build | What you hand in | Free GPU time (estimate) |
|---|---|---|---|---|
| 1 | What does one bit cost? | A tiny network compiled to FPGA firmware | Lab notebook, bits plot, pitch | None (CPU is fine) |
| 2 | Does my model survive 4 bits? | Baseline and two shrunk versions on your task | First rows in the shared results table | About 1 hour |
| 3 | Where does it fall off a cliff? | Full bit sweep and error analysis | Quality-cliff chart and a one-page memo | About 2 hours |
| 4 | Can more tries win it back? | 64 samples per problem at three bit-widths | Coverage curves and a selector comparison | About 3–6 hours (heaviest week) |
| 5 | When does "fewer bits, more tries" actually win? | Equal-budget analysis and a pre-registered prediction | Frontier chart and prediction check | None (analysis only) |
| 6 | What did we learn? | Report and demo | Report, 3-minute demo, results pull request | None |

GPU times assume a 1.5B model on a free T4. Your setup may differ, so time your first run.

**Two stages.**
- **Stage 1 (weeks 2–3):** how quality falls as bits drop.
- **Stage 2 (weeks 4–5):** whether extra tries win it back.

Stage 1 on its own is a complete, reportable result. If Stage 2 goes wrong, you still finish with something real.

---

## Before Week 1 (2–3 hours)

- [ ] Create accounts on **GitHub**, **Hugging Face** and **Kaggle**. Verify Kaggle to unlock free GPUs. Also have **Google Colab** as a backup.
- [ ] If LLMs are new to you, watch [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) (1 hour).
- [ ] Fork the project repo and read [`CONTRIBUTING.md`](CONTRIBUTING.md). It covers how to set up your folder and submit each week.
- [ ] Read **How we work**, the next section.

---

## How we work

### Where things go

```
fewer-bits-more-tries/
├── README.md                ← this plan
├── CONTRIBUTING.md          ← how to submit each week
├── kit/                     ← shared code (hello notebook now; evaluation harness from Week 2)
├── labs/                    ← hands-on labs (Week 1: Bits You Can See)
├── templates/               ← pitch.md now; memo.md and report.md arrive later
├── results/results.csv      ← everyone's results, one shared table
├── scripts/                 ← the automatic submission check
└── mentees/
    ├── _example/            ← a worked example of the folder layout
    └── <your-github-handle>/
        ├── README.md        ← your project's front page
        └── week1/ … week6/  ← your weekly deliverables
```

### Weekly deliverables

- **Where:** commit to `mentees/<handle>/weekN/` and open a pull request.
- **When:** by **Sunday 23:59 IST**.
- **GitHub is the home for everything.** Code, CSVs and figures always live there.
- **Write-ups can also be a Notion page or a Google Doc,** as long as you link it from `weekN/README.md` and set sharing to *anyone with the link can view*.
- **Big files don't go on GitHub,** which rejects files over 100 MB. Put raw samples (Week 4) in a free **Kaggle Dataset** or **Hugging Face dataset** and link it.

### The shared results table

Every experiment adds one row to `results/results.csv`, using exactly these columns:

| Column | Example |
|---|---|
| `mentee` | `example` |
| `model` | `Qwen2.5-1.5B-Instruct` |
| `quant_method` | `gptq` / `awq` / `gguf` / `bnb` / `none` |
| `bits` | `4` |
| `task` | `mgsm_bn` |
| `n_problems` | `200` |
| `n_samples` | `64` |
| `selector` | `greedy` / `majority` / `verifier` / `oracle` |
| `accuracy` | `0.42` |
| `weights_gb` | `1.16` |
| `peak_mem_gb` | `3.9` |
| `wall_clock_s` | `812` |
| `tokens_generated` | `2310442` |
| `gpu` | `T4` |
| `notes` | free text |

Because everyone uses the same columns, Week 6 can merge all the projects into one public map.

### Free compute: rules that save you hours

- **Kaggle** gives roughly 30 GPU hours a week, with sessions up to 12 hours. The quota counts wall-clock time, not GPU use, so an idle notebook burns quota. For long runs, use *Save Version → Save & Run All* so the notebook runs headless.
- **Colab's free tier** usually gives a T4, but availability isn't guaranteed. Use it as a backup.
- **Use Qwen2.5 models.** They're openly downloadable, and official AWQ and GPTQ versions exist (for example `Qwen/Qwen2.5-1.5B-Instruct-AWQ` and `Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4`). Community GGUF builds such as `bartowski/Qwen2.5-1.5B-Instruct-GGUF` cover 2- to 8-bit. Llama models are also free but gated, so you must accept their licence first.
- **vLLM runs AWQ, GPTQ and GGUF on the T4** (Turing architecture). The fastest kernels need newer GPUs, so expect it to be slower than on recent hardware.
- **The 200-problem rule:** in Week 2, fix one evaluation set of 200 problems and never change it. Every later comparison then uses the same problems, so you can compare configurations paired, problem by problem.

### Your weekly time

The rough split is about 2 hours learning, 5 hours building and 1 hour writing. Weeks 4 and 6 run heavier.

---

## Week 1 — Bits You Can See

**This week's question:** what does one bit actually cost?

**Why you should care:** every device that runs AI offline, and every chip that hardwires a model, depends on storing numbers in fewer bits. This week you see the trade-off with your own eyes, on a model small enough to watch every effect.

**Fun fact:** a 4-bit number has only 16 possible values. In a 4-bit model, every weight in a group is rounded to one of at most 16 levels.

### Subtopics
1. How computers store numbers: FP32, FP16, BF16, INT8 and INT4.
2. Quantization is rounding to a grid. The **scale** sets the grid spacing, and the **zero-point** sets where zero sits.
3. Symmetric vs asymmetric quantization, and per-tensor vs per-channel vs per-group quantization.
4. Post-training quantization (PTQ) vs quantization-aware training (QAT).
5. What an FPGA is: a chip you can rewire. LUTs, DSPs, flip-flops, latency in clock cycles, and fixed-point numbers.

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Watch | [Umar Jamil — Quantization explained with PyTorch](https://www.youtube.com/watch?v=0VdNflU08yA) | 50 min | Builds symmetric and asymmetric quantization from scratch in PyTorch, then covers PTQ and QAT |
| Read | [Maarten Grootendorst — A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization), Parts 1–2 | 30 min | More than 50 diagrams that make it click |
| Watch (optional) | [MIT 6.5940 EfficientML, Lecture 5: Quantization Part I (Song Han)](https://hanlab.mit.edu/courses/2024-fall-65940) | 75 min | The university-level version, from a pioneer of model compression |
| Play | [hls4ml tutorial notebooks](https://github.com/fastmachinelearning/hls4ml-tutorial): `part1_getting_started` and the quantization part | 90 min | The official tutorial, runnable online through Binder |
| Tool | [rule4ml](https://github.com/IMPETUS-UdeS/rule4ml) (`pip install rule4ml`) | — | Estimates FPGA resources and latency without vendor tools |
| Compare | *Fast inference of deep neural networks in FPGAs for particle physics* (arXiv:1804.06913) | Skim | The paper that started hls4ml for CERN detector triggers, where answers are needed in microseconds |

### Build (about 5 hours)
1. Open [`labs/week1_bits_you_can_see.ipynb`](labs/week1_bits_you_can_see.ipynb). It runs on a CPU in under 5 minutes, so no GPU is needed. It trains a tiny network (3,466 parameters) to recognise handwritten digits.
2. Shrink its weights in Python at **16, 8, 6, 5, 4, 3 and 2 bits**, comparing per-tensor and per-channel scales.
3. Convert each version to FPGA firmware with hls4ml and run **C simulation**. At 16 bits the firmware should match Keras on essentially every image.
4. Use rule4ml to estimate **LUTs, DSPs and latency in cycles** on a PYNQ-Z2 board for each bit-width.
5. Plot accuracy against bits, with chip resources on a second axis, then answer the five questions in the notebook.
6. **LLM hello world** (needs a GPU, about 25 minutes): run [`kit/00_hello.ipynb`](kit/00_hello.ipynb). It loads `Qwen/Qwen2.5-1.5B-Instruct` at 16, 8 and 4 bits, asks each version the same five questions, and measures memory, speed and correctness.

### Deliverables
All of these go in `mentees/<your-handle>/week1/`. An automatic check runs on your pull request.
- [ ] `bits_you_can_see.ipynb`: the lab, run top to bottom, with outputs and your answers to the questions
- [ ] `bits_plot.png`: accuracy and chip resources against bit-width
- [ ] `week1_results.json`: saved by the lab
- [ ] `env.md`: saved by the lab; fill in where you ran it
- [ ] `hello_results.csv` and `hello_answers.jsonl`: saved by the hello notebook
- [ ] `pitch.md`, from [`templates/pitch.md`](templates/pitch.md): one page on your model, task, bit-widths, metric and hypothesis. See the [worked example](mentees/_example/week1/pitch.md).

### Traps
- **Version hell.** Use the pinned versions (the lab's first cell installs them; on a laptop, use `requirements-lab.txt`), and don't upgrade packages mid-lab.
- **rule4ml gives estimates, not measurements.** Its authors report an R² of 0.8 to 0.98 and errors of 10 to 30%. Say "estimated" in your plot labels.

### Stretch
- **Mixed precision:** keep one layer at 8 bits and the rest at 3. Which layer matters most?
- **Quantization-aware training:** train with the rounding switched on and watch 2-bit accuracy come back (the notebook includes a starter).
- Try **HGQ**, which learns a bit-width for each layer, and see how far resources drop at the same accuracy.

---

## Week 2 — First Cuts

**This week's question:** does my model survive being shrunk to 4 bits?

**Why you should care:** 4-bit is the default way people run LLMs on laptops. Whether it's "basically free" depends on the task, the language and the method, and you're about to find out for yours.

**Fun fact:** Qwen2.5-1.5B has 1.54 billion parameters, so at 4 bits it should take about 0.77 GB. The official `Qwen2.5-1.5B-Instruct-GPTQ-Int4` checkpoint is **1.16 GB**. If you solved Question 4 of the Week 1 lab, you already know why. This week you'll see it in your own memory numbers.

### Subtopics
1. Why LLMs are harder to quantize: outlier weights and activations.
2. Weight-only (W4A16) vs weight-and-activation (W8A8) quantization.
3. The four methods you'll meet: **GPTQ**, **AWQ**, **GGUF** k-quants and **bitsandbytes** (NF4).
4. Calibration data: the small sample a method uses to decide how to round.
5. "Bits per weight" in practice: group size and scale overhead.
6. Evaluation basics: greedy decoding, chat templates, exact match, fixed seeds and a fixed problem set.

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Read | [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization), Parts 3–4 | 30 min | GPTQ, GGUF and BitNet, explained visually |
| Watch | [MIT 6.5940 EfficientML, Lecture 13: LLM Quantization and Deployment](https://hanlab.mit.edu/courses/2026-fall-65940) | 75 min | Why LLM quantization is its own field |
| Read | **Quantization Hurts Reasoning?** (arXiv:2504.04823) | 45 min | Finds 8-bit weights and activations (W8A8), or 4-bit weights with 16-bit activations (W4A16), lossless, but lower bits risky, and degradation depends on model size, origin and task difficulty |
| Skim | GPTQ (arXiv:2210.17323) and AWQ (arXiv:2306.00978): abstract, Figure 1, results table | 30 min | Know what the two most common methods do |
| Course (optional) | [DeepLearning.AI — Quantization Fundamentals with Hugging Face](https://www.deeplearning.ai/short-courses/quantization-fundamentals-with-hugging-face/) | 1 hour | Videos were free with a free account when this plan was written; skip the paid PRO assignment |
| Tool | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | — | The standard benchmark runner, and it evaluates GGUF models too |
| Tool | [vLLM quantization docs](https://docs.vllm.ai/en/latest/features/quantization/) | — | Fast batched generation; check its hardware support table |
| Compare | **A Comprehensive Evaluation of Quantized Instruction-Tuned LLMs** (arXiv:2409.11055) | Skim | Reference numbers for GPTQ, AWQ, SmoothQuant and FP8 across 13 benchmarks, useful as a sanity check |

### Build (about 5 hours)
1. Fix your **200-problem evaluation set**. Save the problem IDs to `week2/eval_ids.json`.
2. Run three configurations with greedy decoding: **16-bit**, **8-bit** and **4-bit** (at least one of GPTQ or AWQ).
3. Record accuracy, weights size, peak memory and wall-clock time as rows in `results/results.csv`.
4. Save 10 example outputs per configuration as JSONL, so you can read actual answers, not just scores.
5. Sanity-check your 16-bit accuracy against a published number, if one exists.

### Deliverables
- [ ] `week2/eval_ids.json`: your frozen 200 problems
- [ ] Three or more rows added to `results/results.csv` (pull request)
- [ ] `week2/baseline.md`: one table and three sentences (what you measured, what surprised you, one thing you'll check next week)
- [ ] `week2/examples.jsonl`

### Traps
- **Chat templates.** Instruct models need their chat template. A wrong prompt format can wreck accuracy and look like quantization damage.
- **Indian-language answers.** Bengali and other scripts use their own digits. Normalise them with Python's `unicodedata.digit()` before checking answers, or your model will look worse than it is.

### Chess track
- Quantize Chess Llama (23M parameters) with simple per-group rounding in PyTorch; GPTQ and AWQ tooling is overkill at this size. Its model page lists no licence, so use it for experiments only and don't re-upload the weights.
- Measure the **legal-move rate** on 1,000 positions with `python-chess`.
- Measure the **win rate against Stockfish** at two fixed skill levels over 100 games. Games run on CPU.
- Report win rate, not Elo. Ratings against Stockfish's lowest levels are known to be unreliable.

### Stretch
- Quantize the model yourself with GPTQ using calibration text **in your target language**, and compare against the official checkpoint.

---

## Week 3 — The Quality Cliff *(checkpoint week)*

**This week's question:** where exactly does your model fall off a cliff, and what breaks first?

**Why you should care:** "4-bit is fine" is a rule of thumb, and rules of thumb hide cliffs. Finding where yours is, and why, is the first real result of your project.

**Fun fact:** in one study, automatic metrics showed only a 1.7% drop in Japanese after quantization, but human evaluators judged the drop at 16%. Numbers can lie politely.

### Subtopics
1. The full bit sweep: 16, 8, 6, 5, 4, 3 and 2 bits.
2. **Error taxonomy:** sorting failures by type, such as arithmetic, procedure, language and format errors.
3. **Error bars.** With 200 problems, a 95% confidence interval near 50% accuracy is about ±7 points (standard error = √(p(1−p)/n)).
4. **Paired comparisons.** Same problems, two configurations: use McNemar's test (`statsmodels`), not two separate error bars.
5. Why automatic scores can understate damage, and how a small human check catches it.

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Read | **How Does Quantization Affect Multilingual LLMs?** (arXiv:2407.03211) | 45 min | Finds non-Latin scripts degrade worst, and that automatic metrics badly underestimate the harm |
| Read | **The Uneven Impact of Post-Training Quantization in Machine Translation** (arXiv:2508.20893) | 45 min | 55 languages, four methods: GGUF most consistent even at 2-bit, and calibration language helps only at 2-bit |
| Read | **Quantization Meets Reasoning** (arXiv:2505.11574), Section 4.2 | 20 min | A ready-made error taxonomy: quantization mainly adds method and execution errors |
| Read (Indian-language track) | **MGSM-Rev2** paper (arXiv:2511.05162) | 20 min | Why the original MGSM needed fixing, including Bengali numerals |
| Compare | [**Quantized-Reasoning-Models**](https://github.com/ruikangliu/Quantized-Reasoning-Models) code | Skim | How a published study organises a bit sweep |

### Build (about 5 hours)
1. Run the full bit sweep on your 200 problems with greedy decoding.
2. Plot the **quality cliff**: accuracy against bits, with 95% error bars and a second axis for weights in GB.
3. Pick the first bit-width where accuracy drops significantly (McNemar p < 0.05 against 16-bit).
4. Read **30 failures** at that bit-width that the 16-bit model got right. Label each with an error type.
5. **Language tracks:** ask a native speaker to rate 20 outputs at 16-bit and 20 at the cliff, on a simple scale (correct / partly / wrong).

### Deliverables (this is the checkpoint)
- [ ] `figures/quality_cliff.png`
- [ ] `week3/error_taxonomy.md`: a table of 30 labelled failures, plus a count per error type
- [ ] `week3/stage1_memo.md`, from `templates/memo.md`: **claim, evidence, surprise, limitation**, one page
- [ ] All sweep rows in `results/results.csv`

**Checkpoint rule:** if the memo has a clear claim backed by your chart, you're on track. If not, we simplify your setup in this week's office hour (smaller model, easier task or fewer bit-widths) so Stage 2 is still within reach.

### Chess track
- Plot legal-move rate and win rate against bits.
- Categorise failures: illegal moves, blunders and missed captures.

### Stretch
- **Layer sensitivity:** keep one layer at 16-bit while the rest go to 3-bit. Which single layer saves the most accuracy?

---

## Week 4 — More Tries

**This week's question:** if each answer is cheap, can asking many times win back what shrinking lost?

**Why you should care:** this is the idea behind today's "thinking" models: spend more compute when answering, not just when training. Your shrunk model is the perfect test case.

**Fun fact:** in *Large Language Monkeys*, repeated sampling raised the share of SWE-bench Lite issues solved from 15.9% with one sample to 56% with 250, beating the single-sample state of the art of 43%.

### Subtopics
1. **Repeated sampling and temperature.** At temperature 0, every sample is identical, so use about 0.7–1.0.
2. **Coverage (pass@k):** did *any* of k tries get it right? Use the unbiased estimator from the Codex paper: pass@k = 1 − C(n−c, k) / C(n, k), with n samples and c of them correct.
3. **Majority vote (self-consistency):** the most common answer wins.
4. **Verifiers:** unit tests, exact-match checkers and schema validators, which tell you which sample is right.
5. **The gap between coverage and what a realistic selector picks.** This is where the interesting findings live.
6. **Cost accounting:** tokens, wall-clock time, and memory including the KV cache (the model's working memory for text so far).

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Read | **Large Language Monkeys** (arXiv:2407.21787) | 60 min | The core paper for this week. Coverage keeps climbing with samples, but majority voting and reward models plateau beyond several hundred samples when there's no automatic verifier |
| Play | [`ScalingIntelligence/monkey_business`](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) dataset and [code](https://github.com/ScalingIntelligence/large_language_monkeys) | 30 min | Their actual samples, so you can test your coverage code before running your own |
| Read | **Self-Consistency** (arXiv:2203.11171) | 30 min | The original majority-vote paper |
| Read | **Codex / HumanEval paper** (arXiv:2107.03374), Section 2.1 only | 15 min | Where the pass@k estimator comes from |
| Watch | [Sasha Rush — Speculations on Test-Time Scaling](https://simons.berkeley.edu/events/speculations-test-time-scaling-richard-m-karp-distinguished-lecture) ([slides](https://srush.github.io/awesome-o1/o1-tutorial.pdf)) | 60 min | A clear map of how models can "think longer" |
| Read | [Hugging Face — Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute) | 30 min | Small Llama models catching much bigger ones on maths with more compute |
| Compare | [How NuminaMath won the 1st AIMO Progress Prize](https://huggingface.co/blog/winning-aimo-progress-prize) | 20 min | A real Kaggle win built on self-consistency with code execution |

### Build (about 6 hours)
1. For **three bit-widths** (16-bit, the cliff bit-width, and one below it), generate **64 samples per problem** on your 200 problems. In vLLM, use `SamplingParams(n=64, temperature=0.8)`.
2. Save **every sample**, as raw text plus the extracted answer, to a Kaggle or Hugging Face dataset. You'll never need to regenerate them, because next week is analysis only.
3. Compute for k = 1, 2, 4, 8, 16, 32 and 64:
   - **coverage**, with the unbiased pass@k estimator
   - **majority@k**, by subsampling
   - **verifier@k**, where your task has a checker
4. Plot accuracy against k, one line per bit-width.

### Deliverables
- [ ] `figures/coverage_vs_k.png`
- [ ] `week4/selectors.md`: the coverage vs majority vote vs verifier gap, in one table and one paragraph
- [ ] A link to your samples dataset in `week4/README.md`
- [ ] Rows in `results/results.csv` with tokens and wall-clock time filled in

### Traps
- **Starting at the biggest model.** Generate at the smallest model first, and stop if your quota runs low.
- **Answer extraction.** Most "accuracy" bugs are extraction bugs. Read 20 raw samples before you trust any number.

### Chess track
- Sample k moves per position, drop illegal ones with `python-chess`, then take a majority vote.
- Re-run the Stockfish games with the voted move.

### Stretch
- Add **weighted majority voting**, using a small reward model or the model's own probabilities.

---

## Week 5 — The Break-Even Point

**This week's question:** at the same memory and time, when does "fewer bits, more tries" beat "more bits, one try"? And can you predict it before you measure it?

**Why you should care:** this is the real-world decision. A company putting a model on a phone or a chip has to choose bits vs tries under a fixed budget, and your answer applies directly to that choice.

**Fun fact:** with a well-chosen test-time strategy, one study found a 3B LLM surpassing a 405B one on the MATH-500 benchmark. Another found that sampling more pays off only above a certain model size. Your data gets a vote.

### Subtopics
1. **Two budgets, always reported together:**
   - **Memory:** weights (parameters × bits per weight ÷ 8) plus the KV cache (2 × layers × KV heads × head dimension × sequence length × bytes).
   - **Measured wall-clock time** on your GPU.
2. **Pareto frontiers:** the set of configurations nothing else beats on both quality and cost.
3. **Curve fitting:** *Large Language Monkeys* models coverage as an exponentiated power law, c(k) ≈ exp(a·k^b), with a and b negative.
4. **Pre-registered prediction:** fit on k ≤ 16, predict k = 64, then check.
5. **Testing a published claim** on your own task.

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Read | **Not All Bits Are Equal** (arXiv:2510.10964) | 60 min | The closest study to our question: for small reasoning models, it finds capacity beats extra test-time compute. Does that hold for your task? |
| Read | **Can 1B LLM Surpass 405B LLM?** (arXiv:2502.06703) | 40 min | Compute-optimal test-time scaling depends on the model, the verifier and problem difficulty |
| Read | **Kinetics** (arXiv:2506.05333) | 30 min | Argues that counting only FLOPs overestimates how efficient small models are, so watch your cost model |
| Read (curve-fitters) | **How Do Large Language Monkeys Get Their Power (Laws)?** (arXiv:2502.17578) | 30 min | Why the curves look the way they do |
| Read (optional) | **Scaling LLM Test-Time Compute Optimally** (Snell et al., arXiv:2408.03314) | 45 min | The DeepMind paper that started this line of work |
| Tool | `scipy.optimize.curve_fit` and `matplotlib` | — | All you need |

### Build (about 6 hours, CPU only)
1. **Commit your prediction first.** Fit the curve on k ≤ 16 and write the predicted k = 64 accuracy into `week5/prediction.md`. Commit it *before* computing the real value; the Git timestamp proves you predicted first.
2. Compute the k = 64 result and compare.
3. Build the **equal-budget frontier**: every configuration (bits, k) plotted at its memory and wall-clock cost.
4. Find the **break-even point**: the budget where a lower-bit model with more tries starts beating a higher-bit model with fewer.
5. **Language tracks:** finish the native-speaker check on the configurations you'll report.

### Deliverables
- [ ] `week5/prediction.md`, committed before the result (we check the Git history)
- [ ] `figures/equal_budget_frontier.png`, in two versions: memory budget and wall-clock budget
- [ ] `week5/break_even.md`: your answer to this week's question in three sentences, plus whether *Not All Bits Are Equal* held for your task

### Traps
- **Fitting and testing on the same points.** That isn't a prediction.
- **Ignoring the KV cache.** It grows with every sample you keep in memory, and for long answers it can rival the weights.

### Stretch
- Fit a single surface, accuracy(bits, k), and predict a bit-width you didn't run.

---

## Week 6 — Ship It

**This week's question:** what did you find, and would someone else get the same answer?

**Why you should care:** a result nobody can read or reproduce doesn't exist. This week turns six weeks of work into something you can show in an interview, link from your CV, and add to the combined public map.

### Subtopics
1. Claim-first writing: the first paragraph says what you found.
2. Figures that tell the story, with one message per chart.
3. Limitations and negative results, reported honestly; these make a report credible.
4. Reproducibility: seeds, versions, and one command to regenerate each figure.
5. A 3-minute demo: problem, result, surprise.

### Resources

| Type | Resource | Time | Why this one |
|---|---|---|---|
| Watch | *Simon Peyton Jones — How to Write a Great Research Paper* (Microsoft Research, on YouTube) | 35 min | The classic talk on writing for readers |
| Read | Andrej Karpathy — [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) | 20 min | The mindset behind trustworthy experiments; use it to audit your own |
| Template | `templates/report.md` (or the same structure on Overleaf's free plan) | — | Fixed sections, so reports merge cleanly |
| Compare | The figures in *Large Language Monkeys* and *Not All Bits Are Equal* | 15 min | How strong papers present the same kinds of plots you have |

### Build (about 7 hours)
1. Write the **4-page report**: question, setup, quality cliff, more tries, break-even, limitations.
2. Make sure `mentees/<handle>/README.md` has a one-paragraph summary and your best figure at the top.
3. Record a **3-minute demo**, either a screen recording or three slides with voiceover.
4. Open the **final results pull request** to `results/results.csv`.

### Deliverables
- [ ] `week6/report.md` or `report.pdf` (4 pages)
- [ ] `week6/demo` (video link or slides)
- [ ] Final pull request to the shared results table
- [ ] A reproducibility check: someone else in the group runs one of your figures from scratch

**What happens next:** all results merge into one public report, a map of what breaks first when models shrink and where extra tries stop helping, with every contributor credited.

### How the final report is judged

| Criterion | Weight |
|---|---|
| Correct, well-measured results | 40% |
| Clear claim and figures | 20% |
| Honest limitations and negative results | 20% |
| Reproducibility | 20% |

---

## Sub-project ideas (a starting point, not a menu)

- **Maths in Bengali or Telugu,** using MGSM, where answers are checkable.
- **Code graded by unit tests:** the perfect verifier for Stage 2.
- **JSON and tool calls for agents,** checked by a schema validator.
- **The shrinking itself:** a bigger model at 4 bits vs a smaller one at 16 bits at the same memory, or which layers survive 2 bits.
- **A chess model graded by a real engine** (Chess Llama vs Stockfish).

Have a better idea? Pitch it in Week 1. The only rules are that it uses a model that runs on a free GPU and an answer you can check.

---

## Inspiration shelf: projects to measure yourself against

| Project | What it shows |
|---|---|
| [Large Language Monkeys](https://github.com/ScalingIntelligence/large_language_monkeys) | Repeated sampling as its own scaling law |
| [Hugging Face search-and-learn](https://github.com/huggingface/search-and-learn) | Open recipes for small models that "think longer" |
| [NuminaMath, AIMO Progress Prize 1](https://github.com/project-numina/aimo-progress-prize) | A prize-winning Kaggle solution built on majority voting |
| [DeepMind searchless chess](https://github.com/google-deepmind/searchless_chess) | A 270M transformer reaching a grandmaster-level blitz rating against humans, with no search |
| [Chess Llama](https://huggingface.co/lazy-guy12/chess-llama) | A 23M model, trained in 18 hours on one GPU, that beats Stockfish's easiest setting |
| Tiny Recursive Model (Samsung SAIL Montréal) | A 7M-parameter model that improves its answer by revising itself, and scored ahead of much larger LLMs on ARC-AGI puzzles |
| [hls4ml](https://github.com/fastmachinelearning/hls4ml) | Neural networks compiled to firmware for CERN's particle detectors |
| Taalas HC1 | The industrial version of our question: a language model hardwired into a chip |

---

## Glossary

| Term | Plain meaning |
|---|---|
| **Bit-width** | How many bits store each weight (16, 8, 4, …) |
| **Bits per weight (bpw)** | The real average, including scale overhead |
| **PTQ / QAT** | Quantize after training / train while simulating quantization |
| **GPTQ, AWQ, GGUF, NF4** | Popular ways to quantize LLMs |
| **W4A16** | 4-bit weights, 16-bit activations |
| **Calibration set** | Sample text a method uses to decide how to round |
| **KV cache** | The model's working memory for the text so far |
| **Coverage / pass@k** | Did any of k tries get it right? |
| **Majority@k** | The most common answer among k tries |
| **Verifier** | Something that checks an answer (unit tests, exact match) |
| **Pareto frontier** | The configurations nothing beats on both quality and cost |
| **Quality cliff** | The bit-width where accuracy falls off sharply |
