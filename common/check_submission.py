#!/usr/bin/env python3
"""Check a mentee's weekly submission folder.

Usage:
    python common/check_submission.py mentees/<handle>          # check one folder locally
    python common/check_submission.py --changed changed.txt     # CI: check folders touched by a PR

Only the Python standard library is used, so it runs anywhere.
To add a week, add an entry to REQUIRED below.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 50 * 1024 * 1024

REQUIRED = {
    "week1": {
        "files": ["bits_you_can_see.ipynb", "bits_plot.png", "week1_results.json", "env.md",
                  "hello_results.csv", "hello_answers.jsonl", "pitch.md"],
        "notebooks_with_outputs": ["bits_you_can_see.ipynb"],
        "answered_notebooks": ["bits_you_can_see.ipynb"],
        "filled_markdown": ["pitch.md"],
        "csv_rows": {"hello_results.csv": (["version", "weights_gb", "peak_gb", "tokens_per_s", "correct_of_5"], 3)},
        "json_keys": {"week1_results.json": ["bits", "float_accuracy", "firmware_accuracy"]},
    },
    "week2": {
        "files": ["problems.jsonl", "first_cuts.ipynb"],
        "notebooks_with_outputs": ["first_cuts.ipynb"],
        "answered_notebooks": ["first_cuts.ipynb"],
        "min_runs": 4,
        "min_lines": {"problems.jsonl": 50},
    },
    "week3": {
        "files": ["quality_cliff.ipynb", "cliff.png", "failures.csv", "memo.md", "prediction.md"],
        "notebooks_with_outputs": ["quality_cliff.ipynb"],
        "answered_notebooks": ["quality_cliff.ipynb"],
        "filled_markdown": ["memo.md", "prediction.md"],
        "csv_rows": {"failures.csv": (["id", "config", "error_type"], 30)},
        "csv_filled": {"failures.csv": ["error_type"]},
    },
    "week4": {
        "files": ["more_tries.ipynb", "coverage.png"],
        "notebooks_with_outputs": ["more_tries.ipynb"],
        "answered_notebooks": ["more_tries.ipynb"],
        "min_runs": 3,
    },
    "week5": {
        "files": ["break_even.ipynb", "curves.png", "frontier_memory.png", "frontier_time.png", "findings.md"],
        "notebooks_with_outputs": ["break_even.ipynb"],
        "answered_notebooks": ["break_even.ipynb"],
        "filled_markdown": ["findings.md"],
    },
    "week6": {
        "files": ["report.md", "demo.md"],
        "filled_markdown": ["report.md", "demo.md"],
    },
}

RESULTS_HEADER = ["mentee", "model", "quant_method", "bits", "task", "n_problems", "n_samples", "selector",
                  "accuracy", "weights_gb", "peak_mem_gb", "wall_clock_s", "tokens_generated", "gpu", "notes"]


def load_notebook(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return e


def check_week(week_dir, spec):
    problems, warnings = [], []
    for name in spec["files"]:
        p = week_dir / name
        if not p.exists():
            problems.append(f"missing file: {name}")
        elif p.stat().st_size == 0:
            problems.append(f"empty file: {name}")

    for name in spec.get("notebooks_with_outputs", []):
        p = week_dir / name
        if not p.exists():
            continue
        nb = load_notebook(p)
        if isinstance(nb, Exception):
            problems.append(f"{name} is not a valid notebook ({nb})")
            continue
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        if not any(c.get("outputs") for c in code_cells):
            problems.append(f"{name} has no outputs. Run it, then save it with outputs before committing")
        errors = [o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
        if errors:
            warnings.append(f"{name} contains {len(errors)} error output(s). Fine if you explain them")

    for name in spec.get("answered_notebooks", []):
        p = week_dir / name
        nb = load_notebook(p) if p.exists() else None
        if not nb or isinstance(nb, Exception):
            continue
        for c in nb.get("cells", []):
            src = "".join(c.get("source", []))
            if c.get("cell_type") == "markdown" and src.strip().startswith("**Your answers**"):
                empty = [ln for ln in src.splitlines() if re.fullmatch(r"\s*\d+\.\s*", ln)]
                if empty:
                    problems.append(f"{name}: {len(empty)} question(s) in 'Your answers' are still blank")

    for name in spec.get("filled_markdown", []):
        p = week_dir / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        hints = [ln for ln in text.splitlines() if ln.lstrip().startswith(">")]
        if hints:
            problems.append(f"{name}: {len(hints)} template hint line(s) starting with '>' are still there")
        if re.search(r"<your[ -](name|handle)>", text):
            problems.append(f"{name}: replace <your name> / <your-handle> in the title")
        sections = re.split(r"^## ", text, flags=re.M)[1:]
        blank = [s.splitlines()[0] for s in sections if not "".join(s.splitlines()[1:]).strip()]
        if blank:
            problems.append(f"{name}: empty section(s): {', '.join(blank)}")

    for name, (cols, min_rows) in spec.get("csv_rows", {}).items():
        p = week_dir / name
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        missing = [c for c in cols if rows and c not in rows[0]]
        if missing:
            problems.append(f"{name}: missing column(s) {missing}")
        if len(rows) < min_rows:
            problems.append(f"{name}: expected at least {min_rows} rows, found {len(rows)}")

    for name, cols in spec.get("csv_filled", {}).items():
        p = week_dir / name
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for col in cols:
            empty = sum(1 for r in rows if not (r.get(col) or "").strip())
            if empty:
                problems.append(f"{name}: {empty} row(s) have an empty '{col}'")

    for name, keys in spec.get("json_keys", {}).items():
        p = week_dir / name
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            missing = [k for k in keys if k not in data]
            if missing:
                problems.append(f"{name}: missing key(s) {missing}")
        except Exception as e:
            problems.append(f"{name} is not valid JSON ({e})")

    for name, n_min in spec.get("min_lines", {}).items():
        p = week_dir / name
        if p.exists():
            n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
            if n < n_min:
                problems.append(f"{name}: only {n} problems (expected 200, at least {n_min})")

    if "min_runs" in spec:
        runs = list((week_dir / "compact").glob("*.meta.json"))
        if len(runs) < spec["min_runs"]:
            problems.append(f"compact/: expected at least {spec['min_runs']} runs saved by run(), "
                            f"found {len(runs)}. Commit the compact/ folder (not samples/)")
    return problems, warnings


def check_mentee(folder):
    problems, warnings = [], []
    if not (folder / "README.md").exists():
        warnings.append("no README.md front page yet (copy mentees/_example/README.md)")
    for f in folder.rglob("*"):
        if f.is_file() and f.stat().st_size > MAX_BYTES:
            problems.append(f"{f.relative_to(folder)} is over 50 MB. Host it on Kaggle or Hugging Face and link it")
    weeks = sorted(d for d in folder.iterdir() if d.is_dir() and d.name in REQUIRED)
    if any(w.name != "week1" for w in weeks):
        rpath = folder / "results.csv"
        if not rpath.exists():
            problems.append("results.csv is missing. run() writes it when you pass results_csv")
        else:
            problems += check_results_csv(rpath)
    if not weeks:
        warnings.append("no week folders found yet")
    for week_dir in weeks:
        p, w = check_week(week_dir, REQUIRED[week_dir.name])
        problems += [f"{week_dir.name}: {x}" for x in p]
        warnings += [f"{week_dir.name}: {x}" for x in w]
    return problems, warnings


def check_results_csv(path):
    problems = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if header != RESULTS_HEADER:
            problems.append("results.csv header was changed. Restore it exactly")
            return problems
        acc = RESULTS_HEADER.index("accuracy")
        for i, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(RESULTS_HEADER):
                problems.append(f"results.csv line {i}: {len(row)} fields, expected {len(RESULTS_HEADER)} "
                                f"(no commas inside values)")
                continue
            try:
                if not 0 <= float(row[acc]) <= 1:
                    raise ValueError
            except ValueError:
                problems.append(f"results.csv line {i}: accuracy must be a number from 0 to 1")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="*", help="mentee folders to check")
    ap.add_argument("--changed", help="file listing changed paths (one per line), as produced by git diff")
    ap.add_argument("--root", help="repo root (default: the folder above common/)")
    args = ap.parse_args()
    global ROOT
    if args.root:
        ROOT = Path(args.root).resolve()

    folders, failed = [Path(f) for f in args.folders], False
    if args.changed:
        changed = [ln.strip() for ln in Path(args.changed).read_text().splitlines() if ln.strip()]
        handles = sorted({p.split("/")[1] for p in changed if p.startswith("mentees/") and p.count("/") >= 2})
        folders += [ROOT / "mentees" / h for h in handles if not h.startswith("_")]
        outside = [p for p in changed if not p.startswith("mentees/") or p.startswith("mentees/_")]
        if outside:
            failed = True
            print("FIX: a submission should only change your own folder, mentees/<your-handle>/.")
            print("     These files are outside it. Undo the changes (git checkout main -- <file>):",
                  *outside, sep="\n       ")
        if len(handles) > 1:
            failed = True
            print("FIX: this pull request changes more than one mentee folder:", ", ".join(handles))

    for folder in folders:
        folder = folder if folder.is_absolute() else (Path.cwd() / folder)
        print(f"\n== {folder.name} ==")
        if not folder.exists():
            print("  (folder deleted in this PR, skipping)")
            continue
        problems, warnings = check_mentee(folder)
        for w in warnings:
            print("  note:", w)
        for p in problems:
            print("  FIX: ", p)
        if problems:
            failed = True
        else:
            print("  all required files look good")

    if not folders and not args.changed:
        print("Nothing to check.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
