# Week 4: More Tries

If each answer is cheap, can asking many times win back what shrinking lost? This is the idea behind today's "thinking" models, spending more compute when answering rather than when training, and your shrunk model is a clean test case. You sample up to 64 answers per problem at three precisions, once, and save them for next week.

Time: about 2 hours of watching and reading, 2 to 3 hours of GPU time (the heaviest week), 2 hours of doing.

## Watch

- Sasha Rush, [Speculations on Test-Time Scaling](https://simons.berkeley.edu/events/speculations-test-time-scaling-richard-m-karp-distinguished-lecture) (the recording is on the page). If you are short of time, watch the opening part, where he sets out what "test-time scaling" means and the main ways to do it.

## Read

- *Large Language Monkeys* ([arXiv:2407.21787](https://arxiv.org/abs/2407.21787)), about an hour. The paper this week is built on: coverage keeps climbing as you add samples, but majority voting levels off when there is no automatic checker.
- The Codex paper ([arXiv:2107.03374](https://arxiv.org/abs/2107.03374)), section 2.1 only (15 minutes). Where the pass@k formula in the harness comes from, and why the obvious estimate is biased.

If you want more: *Self-Consistency* ([arXiv:2203.11171](https://arxiv.org/abs/2203.11171)), the original majority-vote paper.

## Do

[`more_tries.ipynb`](more_tries.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week4/more_tries.ipynb) · needs a T4 GPU

1. Choose three configurations: 16-bit, your cliff, and one step below it.
2. Install vLLM (it needs one runtime restart) and run a timing test on 20 problems before spending your quota.
3. Sample every configuration at temperature 0.7 and save the results. Runs are saved one by one, so a crash costs you only the run in progress.
4. Plot coverage, majority vote and, if your task has one, the verifier, against k.
5. Look at problems where the right answer was in the pile but the vote picked a wrong one.

If vLLM will not install on your runtime, set `BACKEND = "hf"` and `N_SAMPLES = 16`. Slower and fewer samples, but every later step still works.

Generate the smallest model first, and stop early if your quota runs low: two configurations with 32 samples each still answer the question.

## Hand in

In `mentees/<your-handle>/week4/`: `more_tries.ipynb` with outputs and answers, `coverage.png`, and the `compact/` folder. Optionally, a link to your full samples (a Kaggle Dataset or Drive) in a `README.md`.
