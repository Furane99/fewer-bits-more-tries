"""run(): generate, grade, save, and add rows to your results table, in one call.

    from harness import run, tasks
    problems = tasks.load_frozen("mentees/<you>/week2/problems.jsonl")
    r = run("qwen2.5-1.5b", "gguf-q4_k_m", "mgsm_bn", problems,
            out_dir="mentees/<you>/week2", results_csv="mentees/<you>/results.csv", mentee="<you>")

Files written to out_dir (each run gets a tag such as mgsm_bn_gguf-q4_k_m_n1):
    compact/<tag>.jsonl        one line per problem: extracted answers, correct/verified flags,
                               tokens (and the reply text, for greedy runs). Small enough to
                               commit. Weeks 3 to 5 are computed from these.
    compact/<tag>.meta.json    settings, memory, time and token counts for the run
    samples/<tag>.jsonl.gz     the full text of every reply. Can be large: git ignores this folder.
                               Keep a copy on Drive or Kaggle if you want to re-read replies later.
"""
import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import metrics, models, results, tasks


def _key(answer):
    """Long answers (code, JSON) are stored as a short hash: equal answers still match for voting."""
    if answer is None or len(answer) <= 120:
        return answer
    return hashlib.sha1(answer.encode("utf-8")).hexdigest()[:12]


def _grade(task, problem, replies):
    texts = [r["text"] for r in replies]
    return {
        "id": problem["id"],
        "keys": [_key(task.extract(problem, t)) for t in texts],
        "correct": [int(task.check(problem, t)) for t in texts],
        "verified": [int(bool(task.verify(problem, t))) for t in texts] if task.has_verifier else None,
        "tokens": [r["n_tokens"] for r in replies],
        "prompt_tokens": replies[0].get("n_prompt") if replies else None,
    }


def run(model, quant, task, problems, n_samples=1, temperature=None, top_p=0.95, max_new_tokens=512,
        backend="hf", llm=None, out_dir=".", results_csv=None, mentee="", notes="", seed=0, batch_size=8):
    """Generate n_samples replies per problem, grade them and save everything.

    temperature: 0 means greedy (the default when n_samples is 1); 0.7 is the default otherwise.
    llm: pass a model from models.load() to reuse it across runs; otherwise it is loaded here
         and freed at the end.
    """
    import torch
    task_obj = tasks.get(task)
    if temperature is None:
        temperature = 0.0 if n_samples == 1 else 0.7
    if n_samples > 1 and temperature == 0:
        raise ValueError("with temperature 0 every sample is identical; use temperature > 0")

    own = llm is None
    m = llm or models.load(model, quant, backend)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    replies = m.generate([task_obj.messages(p) for p in problems], n=n_samples, temperature=temperature,
                         top_p=top_p, max_new_tokens=max_new_tokens, seed=seed, batch_size=batch_size)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if (cuda and m.backend == "hf") else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda pr: _grade(task_obj, *pr), zip(problems, replies)))
    if n_samples == 1:          # greedy runs are small enough to keep the reply text in git
        for rec, reps in zip(records, replies):
            rec["text"] = [reps[0]["text"]]

    tokens = sum(sum(r["tokens"]) for r in records)
    method, bits = models.parse_quant(quant)
    bpw = (m.weights_gb * 8e9 / m.n_params) if (m.weights_gb and m.n_params) else None
    tag = tag_of(task_obj, quant, n_samples)
    meta = {"model": models.short_name(model), "quant": quant, "quant_method": method, "bits": bits,
            "bits_per_weight": round(bpw, 2) if bpw else None, "backend": m.backend, "task": task_obj.name,
            "n_problems": len(problems), "n_samples": n_samples, "temperature": temperature, "top_p": top_p,
            "max_new_tokens": max_new_tokens, "seed": seed, "weights_gb": round(m.weights_gb, 3) if m.weights_gb else None,
            "peak_mem_gb": round(peak, 3) if peak else None, "wall_clock_s": round(wall, 1),
            "load_s": round(m.load_s, 1), "tokens_generated": tokens, "gpu": models.gpu_name(),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] or 0 for r in records) / len(records), 1),
            "avg_answer_tokens": round(tokens / (len(records) * n_samples), 1)}

    out = Path(out_dir)
    (out / "compact").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    with (out / "compact" / f"{tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "compact" / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    with gzip.open(out / "samples" / f"{tag}.jsonl.gz", "wt", encoding="utf-8") as f:
        for p, reps in zip(problems, replies):
            f.write(json.dumps({"id": p["id"], "replies": [r["text"] for r in reps]}, ensure_ascii=False) + "\n")

    if n_samples == 1:
        scores = {"greedy" if temperature == 0 else "first": metrics.selector_accuracy(records, 1, "first")}
    else:
        scores = {"first": sum(sum(r["correct"]) / n_samples for r in records) / len(records),
                  "majority": metrics.selector_accuracy(records, n_samples, "majority", draws=1),
                  "oracle": metrics.coverage(records, n_samples)}
        if task_obj.has_verifier:
            scores["verifier"] = metrics.selector_accuracy(records, n_samples, "verifier", draws=1)

    rows = []
    for selector, acc in scores.items():
        note = f"quant={quant} backend={m.backend} T={temperature}"
        if bpw:
            note += f" bpw={bpw:.2f}"
        rows.append({"mentee": mentee, "model": meta["model"], "quant_method": method, "bits": bits,
                     "task": task_obj.name, "n_problems": len(problems), "n_samples": n_samples,
                     "selector": selector, "accuracy": round(acc, 4), "weights_gb": meta["weights_gb"],
                     "peak_mem_gb": meta["peak_mem_gb"], "wall_clock_s": meta["wall_clock_s"],
                     "tokens_generated": tokens, "gpu": meta["gpu"],
                     "notes": (note + (" " + notes if notes else "")).strip()})
    if results_csv:
        results.append(results_csv, rows)

    if own:
        m.unload()
    summary = "  ".join(f"{k}={v:.3f}" for k, v in scores.items())
    print(f"{tag}: {summary}  ({wall:.0f} s, {tokens} tokens"
          + (f", weights {meta['weights_gb']:.2f} GB" if meta["weights_gb"] else "") + ")")
    return {"tag": tag, "meta": meta, "records": records, "scores": scores, "rows": rows,
            "replies": [[r["text"] for r in reps] for reps in replies]}


def tag_of(task, quant, n_samples=1):
    return f"{tasks.get(task).name}_{quant}_n{n_samples}"


def already_done(out_dir, task, quant, n_samples=1):
    """True if this run was saved before, so a notebook can skip it after a restart."""
    return Path(out_dir, "compact", tag_of(task, quant, n_samples) + ".meta.json").exists()


def load_runs(folder):
    """Every run saved in folder/compact, as a list of {"tag", "meta", "records"}."""
    runs = []
    for meta_path in sorted(Path(folder, "compact").glob("*.meta.json")):
        tag = meta_path.name[:-len(".meta.json")]
        runs.append({"tag": tag, "folder": str(folder), "meta": json.loads(meta_path.read_text(encoding="utf-8")),
                     "records": metrics.load_compact(meta_path.with_name(tag + ".jsonl"))})
    return runs


def load_replies(folder, tag):
    """Reply texts of one run as {problem id: [replies]}: from samples/ if you still have it,
    otherwise from the compact file (greedy runs keep their text there)."""
    full = Path(folder, "samples", f"{tag}.jsonl.gz")
    if full.exists():
        with gzip.open(full, "rt", encoding="utf-8") as f:
            return {d["id"]: d["replies"] for d in map(json.loads, f)}
    recs = metrics.load_compact(Path(folder, "compact", f"{tag}.jsonl"))
    if "text" not in recs[0]:
        raise FileNotFoundError(f"no reply text for {tag}: samples/{tag}.jsonl.gz is not here")
    return {r["id"]: r["text"] for r in recs}
