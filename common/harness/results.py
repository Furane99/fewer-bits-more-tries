"""Your results table: one row per (configuration, selector). Same columns for everyone, so that
all projects can be merged at the end. Rows go in mentees/<handle>/results.csv."""
import csv
from pathlib import Path

COLUMNS = ["mentee", "model", "quant_method", "bits", "task", "n_problems", "n_samples", "selector",
           "accuracy", "weights_gb", "peak_mem_gb", "wall_clock_s", "tokens_generated", "gpu", "notes"]


def append(path, rows):
    """Add rows (dicts with the columns above) to a CSV, creating it with a header if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for row in rows:
            extra = set(row) - set(COLUMNS)
            if extra:
                raise ValueError(f"unknown column(s) {sorted(extra)}")
            clean = {k: ("" if row.get(k) is None else str(row.get(k)).replace(",", ";")) for k in COLUMNS}
            w.writerow(clean)
    return path


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
