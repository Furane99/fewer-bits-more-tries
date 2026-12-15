"""Scoring many samples per problem, error bars, curve fitting and the cost frontier.

Most functions take `records`: one dict per problem, as saved by run() in the compact file:

    {"id": "mgsm_bn-017", "keys": ["12", "12", "15", ...],   # extracted answer of each sample
     "correct": [1, 1, 0, ...], "verified": [1, 1, 0, ...] or None, "tokens": [210, 188, ...],
     "prompt_tokens": 143}
"""
import json
import math
import random
from collections import Counter
from pathlib import Path


def load_compact(path):
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------- pass@k

def pass_at_k(n, c, k):
    """Chance that at least one of k samples (drawn without replacement from n, of which c are
    correct) is correct. The unbiased estimator from the Codex paper (arXiv:2107.03374)."""
    if k > n:
        raise ValueError(f"k={k} is larger than the number of samples n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def coverage(records, k):
    """Average pass@k over problems: how often *some* sample out of k is right."""
    return sum(pass_at_k(len(r["correct"]), sum(r["correct"]), k) for r in records) / len(records)


# ---------------------------------------------------------------- selectors

def _majority(keys, correct, rng):
    votes = Counter(k for k in keys if k is not None)
    if not votes:
        return 0
    top = max(votes.values())
    winners = [k for k, v in votes.items() if v == top]
    pick = rng.choice(sorted(winners))
    return correct[keys.index(pick)]


def _verified(keys, correct, verified, rng):
    good = [i for i, v in enumerate(verified) if v]
    i = rng.choice(good) if good else rng.randrange(len(keys))
    return correct[i]


def selector_accuracy(records, k, selector="majority", draws=100, seed=0):
    """Accuracy when you draw k samples per problem and let `selector` pick one answer.

    selector: "first"     any single sample (this is pass@1)
              "majority"  the most common extracted answer (ties broken at random)
              "verifier"  a sample that passes the task's own checker, if there is one
              "oracle"    right if any sample is right (same as coverage)
    Averaged over `draws` random subsets of size k, so curves are smooth."""
    if selector == "oracle":
        return coverage(records, k)
    rng = random.Random(seed)
    total = 0.0
    for r in records:
        n = len(r["correct"])
        hits = 0
        for _ in range(draws if k < n else 1):
            idx = rng.sample(range(n), k)
            keys = [r["keys"][i] for i in idx]
            corr = [r["correct"][i] for i in idx]
            if selector == "first":
                hits += corr[0]
            elif selector == "majority":
                hits += _majority(keys, corr, rng)
            elif selector == "verifier":
                if r.get("verified") is None:
                    raise ValueError("this task has no verifier")
                hits += _verified(keys, corr, [r["verified"][i] for i in idx], rng)
            else:
                raise ValueError(f"unknown selector '{selector}'")
        total += hits / (draws if k < n else 1)
    return total / len(records)


def per_problem(records, selector="greedy"):
    """One 0/1 per problem: the first sample (greedy runs), or the selector over all samples."""
    if selector in ("greedy", "first"):
        return [r["correct"][0] for r in records]
    k = len(records[0]["correct"])
    return [round(selector_accuracy([r], k, selector, draws=1)) for r in records]


# ---------------------------------------------------------------- error bars and tests

def bootstrap_ci(values, level=0.95, draws=2000, seed=0):
    """Confidence interval for a mean by resampling problems with replacement."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(draws))
    lo = means[int((1 - level) / 2 * draws)]
    hi = means[int((1 + level) / 2 * draws) - 1]
    return lo, hi


def mcnemar(a, b):
    """Exact McNemar test for two configurations graded on the same problems.
    a, b: lists of 0/1. Returns (only_a_right, only_b_right, p_value)."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    m = only_a + only_b
    if m == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2 ** m
    return only_a, only_b, min(1.0, 2 * tail)


# ---------------------------------------------------------------- curve fitting

def fit_power_law(ks, values):
    """Fit coverage(k) = exp(a * k**b), the form used in Large Language Monkeys.

    Taking logs twice makes it a straight line: log(-log c) = log(-a) + b log k.
    Points with c equal to 0 or 1 carry no information in this form and are skipped.
    Returns (a, b) and a function predict(k)."""
    import numpy as np
    pts = [(k, v) for k, v in zip(ks, values) if 0 < v < 1]
    if len(pts) < 2:
        raise ValueError("need at least two points strictly between 0 and 1")
    x = np.log([k for k, _ in pts])
    y = np.log([-math.log(v) for _, v in pts])
    b, log_neg_a = np.polyfit(x, y, 1)
    a = -math.exp(log_neg_a)
    return a, b, (lambda k: math.exp(a * k ** b))


# ---------------------------------------------------------------- cost frontier

def pareto_front(points, cost="cost", quality="accuracy"):
    """Points nothing else beats: no other point is at least as cheap and strictly better,
    or strictly cheaper and at least as good. Returns them sorted by cost."""
    front = []
    for p in points:
        dominated = any((q[cost] <= p[cost] and q[quality] > p[quality]) or
                        (q[cost] < p[cost] and q[quality] >= p[quality]) for q in points)
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: p[cost])
