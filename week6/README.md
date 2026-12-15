# Week 6: Ship It

What did you find, and would someone else get the same answer? A result nobody can read or reproduce might as well not exist. This week turns five weeks of work into a short report, a three-minute demo and a reproducibility check, and your rows join everyone else's in one shared table.

Time: about 1 hour of watching and reading, 6 hours of writing and checking.

## Watch

- Simon Peyton Jones, [How to Write a Great Research Paper](https://www.youtube.com/watch?v=VK51E3gHENc) (Microsoft Research, about 35 minutes). Write for the reader, say your idea on the first page, and put the details where they help.

If you want more: Andrej Karpathy's [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (20 minutes) is about training, but its habit of distrusting your own numbers is exactly what to apply to your report.

## Do

1. **The report.** Copy [`common/templates/report.md`](../common/templates/report.md) into your week 6 folder. About four pages: summary, setup, the cliff, more tries, the break-even point, limitations, how to reproduce. Lead with what you found, in numbers. Negative results and honest limitations make a report more credible, not less.
2. **Your front page.** Put a one-paragraph summary and your best figure at the top of `mentees/<your-handle>/README.md`.
3. **The demo.** A three-minute screen recording, or three slides with a voice-over: the question, the result, the surprise. Copy [`common/templates/demo.md`](../common/templates/demo.md) and put the link in it.
4. **The swap.** You will be paired with another mentee. Run one of their figure notebooks from scratch and note in your `demo.md` whether you got the same numbers.

Every figure in the report should be produced by a notebook in your folder, and `env.md` from Week 1 should still describe your setup (update it if anything changed).

## Hand in

In `mentees/<your-handle>/week6/`: `report.md` (or a short `report.md` linking a PDF) and `demo.md`. Your `results.csv` should hold every run you report.

## How the report is read

| | |
|---|---|
| Correct, well-measured results | 40% |
| A clear claim and clear figures | 20% |
| Honest limitations and negative results | 20% |
| Reproducibility | 20% |

After this week all results are merged into one report: a map of what breaks first when models shrink, and where extra tries stop helping, with every contributor credited.
