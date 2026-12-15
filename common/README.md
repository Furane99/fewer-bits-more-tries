# common/

Everything here is used in more than one week. Week folders (`week1/` to `week6/`) hold the notebooks and reading for that week only.

```
common/
├── harness/              the evaluation code every notebook from Week 2 on uses
├── templates/            pitch, env, memo, prediction, findings, report, demo
├── check_submission.py   the automatic check that runs on your pull request
├── merge_results.py      merges everyone's results.csv in Week 6
└── requirements-*.txt    pinned package versions for running on your own machine
```

## The harness

One call generates replies, grades them, saves them and adds rows to your results table:

```python
import sys; sys.path.insert(0, "common")        # from the repo root
from harness import run, tasks

problems = tasks.load_problems("mgsm_bn", n=200, seed=0)
r = run("qwen2.5-1.5b", "gguf-q4_k_m", "mgsm_bn", problems,
        out_dir="mentees/<you>/week2", results_csv="mentees/<you>/results.csv", mentee="<you>")
```

The notebooks do all of this for you. Read the files when you want to know what a number means; each one starts with a short explanation.

| File | What is in it |
|---|---|
| `tasks.py` | The built-in tasks (`gsm8k`, `mgsm_<lang>`, `mbpp`, `json_booking`), the prompts, and how answers are extracted and checked. Add your own task here. |
| `models.py` | Loading a model at a given precision (`fp16`, `bnb-8bit`, `bnb-4bit`, `gguf-q8_0` to `gguf-q2_k`, `rtn-<bits>`, and with vLLM also `awq`, `gptq-int4`, `gptq-int8`). |
| `run.py` | `run()` and `load_runs()`. |
| `metrics.py` | pass@k, majority vote and verifier accuracy, bootstrap error bars, McNemar's test, the power-law fit and the Pareto frontier. |
| `memory.py` | Weights plus KV cache, from the model's shape. |
| `plots.py` | The cliff, curve and frontier plots. |
| `results.py` | The results table columns. |

### Two backends

`backend="hf"` (Hugging Face transformers) runs everything and is what Weeks 2 and 3 use. It is slow when you want many samples per problem.

`backend="vllm"` is several times faster for Week 4's 64 samples per problem and runs the official AWQ and GPTQ checkpoints. If vLLM will not install on your runtime, Week 4 works with `hf` and fewer samples.

### Adding your own task

Subclass `Task` in your own notebook, then register it:

```python
from harness import tasks

class Capitals(tasks.Task):
    name = "capitals"
    def load_all(self):
        return [{"id": "cap-0", "question": "Capital of Kenya?", "answer": "nairobi"}, ...]
    def messages(self, p):
        return [{"role": "user", "content": p["question"] + " Answer with one word."}]
    def extract(self, p, reply):
        return reply.strip().split()[0].strip(".").lower() if reply.strip() else None

tasks.register(Capitals())
```

`check()` compares `extract()` with `answer` unless you override it. Override `verify()` and set `has_verifier = True` if your task has a check that does not need the answer key (unit tests you can see, a JSON schema, legal chess moves).

## Running the check yourself

```bash
python common/check_submission.py mentees/<your-handle>
```
