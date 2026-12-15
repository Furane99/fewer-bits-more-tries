# How to hand in your work

Every week is the same: run the notebooks, put the outputs in your own folder, push to your fork, and open a pull request. An automatic check tells you within a minute if something is missing.

## Once, at the start (10 minutes)

1. Fork this repo (the **Fork** button, top right).
2. Clone your fork and make your folder. Use your GitHub username, in lowercase, as the folder name.
   ```bash
   git clone https://github.com/<your-handle>/fewer-bits-more-tries.git
   cd fewer-bits-more-tries
   mkdir -p mentees/<your-handle>/week1
   cp mentees/_example/README.md mentees/<your-handle>/README.md
   ```
3. In the first code cell of every notebook, set `HANDLE = "<your-handle>"`.

Work on the `main` branch of your fork. From Week 2 on, the notebooks read your earlier weeks straight from it, so push each week's work there.

## Each week

**Getting the new week.** On your fork's GitHub page, click **Sync fork**, then `git pull`.

**Running the notebooks.** Two ways:

- *On Colab or Kaggle* (needed for the GPU weeks). Open the notebook from the link in the week's README. It downloads the repo by itself and saves your outputs inside that copy. The last cell zips your week's folder: download it, unzip it into `mentees/<your-handle>/` on your computer, and also save the notebook itself with its outputs (File > Download > .ipynb) into the same week folder.
- *On your own machine*, inside your clone. Outputs go straight into `mentees/<your-handle>/weekN/`. Copy the finished notebook there too.

**Handing in.**
```bash
git add mentees/<your-handle>
git commit -m "Week 2"
git push
```
Then on GitHub open a pull request from your fork's `main` to this repo's `main`, titled `[Week 2] <your-handle>`. The deadline is **Sunday 23:59 IST**. The pull request template has a short checklist.

## Rules that keep fifteen projects mergeable

- Change only `mentees/<your-handle>/`. The check fails if a pull request touches anything else.
- Commit notebooks with their outputs: we review results, not just code.
- Commit the `compact/` folders that the notebooks write; they are small. `samples/` is large and git ignores it on purpose.
- Never commit model weights, `hls_builds/`, or any file over 50 MB.
- Write-ups can live in Notion or Google Docs if you prefer. Put the link in that week's folder in a `README.md`, shared as *anyone with the link can view*. Code, CSVs and figures stay on GitHub.

## If the check fails

Click **Details** next to the failed check on your pull request. It lists what is missing or unfinished. Fix it, commit, push; the check runs again by itself. You can run the same check before pushing:

```bash
python common/check_submission.py mentees/<your-handle>
```

## Getting help

Ask in the group channel; if you have been stuck for 30 minutes, that is the time to ask. Bring the error message and the cell that caused it to the weekly office hour.
