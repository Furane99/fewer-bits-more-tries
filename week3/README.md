# Week 3: The Quality Cliff

"Four bits is fine" is a rule of thumb, and rules of thumb hide cliffs. This week you fill in the curve from 8 bits down to 2, find where your model falls off, and read the failures to see what breaks first. It is the checkpoint week: by Sunday you should have one clear claim backed by one plot, and a written prediction for Stage 2.

Time: about 1.5 hours of watching and reading, 30 minutes of GPU time, 4 to 5 hours of doing and writing.

## Watch

- StatQuest, [Bootstrapping Main Ideas](https://www.youtube.com/watch?v=Xz0x-8-cgaQ) (about 10 minutes). Every error bar in this project comes from this idea. With 200 problems, an accuracy near 50% is only known to about ±7 points.

## Read

- *How Does Quantization Affect Multilingual LLMs?* ([arXiv:2407.03211](https://arxiv.org/abs/2407.03211)), about 45 minutes. Non-Latin scripts degrade most, and automatic scores understate the damage that human readers see.

If you want more: *Quantization Meets Reasoning* ([arXiv:2505.11574](https://arxiv.org/abs/2505.11574)) finds that quantization mostly adds method and execution errors rather than conceptual ones, a useful lens for your labels. On a non-English MGSM track, *Mind the Gap... or Not?* ([arXiv:2511.05162](https://arxiv.org/abs/2511.05162)) shows that much of the gap between languages comes from translation errors and answer extraction, not the model.

## Do

[`quality_cliff.ipynb`](quality_cliff.ipynb) · [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/week3/quality_cliff.ipynb) · GPU for the first half only

1. Run the rest of the sweep: the k-quant files at 8, 6, 5, 3 and 2 bits, plus plain rounding at 4 and 3 bits (the Week 1 method) to see what a better method buys.
2. Plot accuracy against real bits per weight, with error bars, and find the first configuration that is significantly worse than 16-bit.
3. Read 30 failures at the cliff and label each one (arithmetic, method, reading, language, format, stopped, other).
4. See how much memory 64 parallel replies will need next week.
5. Write `memo.md` (one page: claim, evidence, what breaks first, surprise, limitation), then `prediction.md`: your guesses for Week 4, in numbers. Commit the prediction before you start Week 4.

If your memo has a clear claim backed by the plot, you are on track. If not, bring it to office hour and we will simplify the setup (a smaller model, an easier task, fewer bit-widths) so that Stage 2 stays within reach.

## Hand in

In `mentees/<your-handle>/week3/`: `quality_cliff.ipynb` with outputs and answers, `cliff.png`, `failures.csv` with all 30 rows labelled, `memo.md`, `prediction.md`, and the `compact/` folder.

## Going further

Layer sensitivity: keep one layer at 16 bits while the rest go to 3 (`rtn_quantize_` in `common/harness/models.py` is a good starting point). Which single layer saves the most accuracy?
