# Labs

| Week | Lab | Runs on | Time | Open |
|---|---|---|---|---|
| 1 | **Bits You Can See:** shrink a tiny digits model from 16 to 2 bits, compile it to FPGA firmware with hls4ml, and estimate what it costs on a chip | CPU (no GPU needed) | about 3 hours, of which under 5 minutes is compute | [Open in Colab](https://colab.research.google.com/github/Tommy-Sheth/fewer-bits-more-tries/blob/main/labs/week1_bits_you_can_see.ipynb) |

## Running the Week 1 lab

- **Colab:** use the link above. The default CPU runtime is fine. The first cell installs pinned versions (about 2 minutes).
- **Kaggle:** Create → New Notebook → File → Import Notebook, then paste the GitHub link. Turn **Internet** on in Settings so the install cell works.
- **Laptop (Linux or macOS):**
  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements-lab.txt
  jupyter lab labs/week1_bits_you_can_see.ipynb
  ```
  hls4ml needs a C++ compiler: `g++` on Linux, or Xcode command-line tools on macOS. On Windows, use WSL or Colab.

## What a correct run looks like

| Check | Expected |
|---|---|
| Section 2 | Test accuracy around 0.97–0.98 |
| Section 4 | At 16 bits, the firmware agrees with Keras on about 100% of images; accuracy collapses at 2 bits |
| Section 5 | The estimated LUT share is above 100% at 16 and 8 bits (the design doesn't fit the board), and falls as bits drop |
| Stretch S2 | Quantization-aware training recovers most of the 2-bit accuracy |

The exact numbers vary slightly between machines. If yours are wildly different, post the cell output in the group channel.

## Troubleshooting

| Problem | Fix |
|---|---|
| `AssertionError: hls4ml needs a C++ compiler` | Install `g++` (Linux: `sudo apt install g++`), or run on Colab |
| A version conflict after installing | Runtime → Restart session, then run from the top. Don't upgrade packages mid-lab |
| `rule4ml estimate skipped` | The rest of the lab still works. Your plot just won't have the grey chip-use bars. Mention it in `env.md` |
| The `hls_builds/` folder is large | It's git-ignored, so you can delete it after the lab |
