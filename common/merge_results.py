#!/usr/bin/env python3
"""Merge every mentee's results.csv into results/results.csv (the mentor runs this in Week 6).

    python common/merge_results.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))
from harness.results import COLUMNS  # noqa: E402

rows, skipped = [], []
for path in sorted((ROOT / "mentees").glob("*/results.csv")):
    handle = path.parent.name
    if handle.startswith("_"):
        continue
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            skipped.append(handle)
            continue
        for row in reader:
            row["mentee"] = handle
            rows.append(row)

out = ROOT / "results" / "results.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows from {len({r['mentee'] for r in rows})} mentees -> {out}")
if skipped:
    print("Skipped (header changed):", ", ".join(skipped))
