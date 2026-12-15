# Week 5: The Break-Even Point

At the same memory, and at the same time, when does "fewer bits, more tries" beat "more bits, one try"? This is the decision anyone putting a model on a phone or a chip has to make, and this week you answer it for your task, then check it against what you predicted in Week 3.

No GPU this week: everything is computed from the files you saved.

Time: about 1.5 hours of reading, 4 to 5 hours of analysis and writing.

## Read

- *Not All Bits Are Equal* ([arXiv:2510.10964](https://arxiv.org/abs/2510.10964)), about an hour. The study closest to our question. It asks how to spend a fixed memory budget on a reasoning model, and finds that small models (below roughly 4B effective parameters at 8 bits) do better spending it on the weights, while bigger ones do better spending it on longer generations. It spends test-time memory on longer answers; you spend it on more samples. Does the same split show up?

If you want more: *Can 1B LLM Surpass 405B LLM?* ([arXiv:2502.06703](https://arxiv.org/abs/2502.06703)) on when small models with clever sampling catch big ones, and *Kinetics* ([arXiv:2506.05333](https://arxiv.org/abs/2506.05333)) on why counting only arithmetic, and not memory traffic, makes small models look cheaper at test time than they are.

## Do

[`break_even.ipynb`](break_even.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week5/break_even.ipynb) · CPU is fine

1. Redraw last week's curves with error bars.
2. Fit the power law from *Large Language Monkeys* on k up to 16, predict the largest k, and compare. Then read your Week 3 prediction against what happened.
3. Put every (configuration, k, selector) on two budgets: GPU memory (weights plus the KV cache of k parallel replies) and seconds per problem. Draw the frontier for each.
4. Find the break-even point: the smallest k at which a lower-bit configuration beats one try of the 16-bit model, and what it costs.
5. Write `findings.md`: half a page.

Remember that a fit is only a prediction if the points you test were not used to make it. And do not leave out the KV cache: with 64 replies in parallel it can rival the weights.

## Hand in

In `mentees/<your-handle>/week5/`: `break_even.ipynb` with outputs and answers, `curves.png`, `frontier_memory.png`, `frontier_time.png` and `findings.md`.

## Going further

Fit one surface, accuracy as a function of bits and k, and use it to predict a configuration you did not run.
