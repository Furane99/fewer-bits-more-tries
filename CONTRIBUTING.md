# How to submit your work

Every week works the same way: run the notebooks inside your fork, commit the outputs to your own folder, and open a pull request. An automatic check tells you within a minute if anything is missing.

## One-time setup (10 minutes)

1. **Fork** this repo on GitHub (top-right **Fork** button).
2. **Clone your fork:**
   ```bash
   git clone https://github.com/<your-handle>/fewer-bits-more-tries.git
   cd fewer-bits-more-tries
   ```
3. **Create your folder** by copying the example:
   ```bash
   mkdir -p mentees/<your-handle>/week1
   cp mentees/_example/README.md mentees/<your-handle>/README.md
   ```
   Use your GitHub username exactly, in lowercase, as the folder name.
4. In both notebooks, set `HANDLE = "<your-handle>"` in the first code cell. When you run a notebook from inside the repo, it saves its outputs straight into `mentees/<your-handle>/week1/`.

### Running on Colab or Kaggle instead of your laptop
- **Colab:** File → Open notebook → GitHub tab → paste your fork's URL.
- **Kaggle:** Create → New Notebook → File → Import Notebook.

Outputs then land in a `week1_outputs/` folder on the cloud machine. Download them, then also download the notebook itself (File → Download → .ipynb, with outputs). Move all of it into `mentees/<your-handle>/week1/` on your computer before committing.

## Every week

```bash
git checkout -b week1-<your-handle>          # one branch per week
# ... run the notebooks, write your files ...
git add mentees/<your-handle>/week1
git commit -m "Week 1: <your-handle>"
git push -u origin week1-<your-handle>
```

Then open a pull request from your branch to the main repo:
- **Title:** `[Week 1] <your-handle>`
- **Deadline:** Sunday 23:59 IST.

The pull request template has a checklist, so tick it honestly.

## The rules that keep 15 projects mergeable

- **Only touch your own folder,** `mentees/<your-handle>/`, and, from Week 2, the shared `results/results.csv`.
- **Commit notebooks with their outputs.** We review your results, not just your code.
- **Never commit model weights, `hls_builds/` folders or anything over 50 MB.** The `.gitignore` already blocks the common cases. Put big files (like Week 4's samples) in a free Kaggle Dataset or Hugging Face dataset, and link it.
- **Write-ups may live in Notion or Google Docs** if you prefer. Put the link in `weekN/README.md` and set sharing to *anyone with the link can view*. Code, CSVs and figures always stay on GitHub.

## If the automatic check fails

Click **Details** next to the failed check on your pull request. It lists exactly which file is missing or unfinished. Fix it, commit, and push again; the check reruns by itself.

You can also run the check yourself before pushing:
```bash
python scripts/check_submission.py mentees/<your-handle>
```

## Getting help

- **Questions:** ask in the group channel. If you're stuck for more than 30 minutes, ask.
- **Office hour:** once a week. Bring your error message and the cell that caused it.
