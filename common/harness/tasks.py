"""Tasks: where the problems come from, how the model is asked, and how a reply is graded.

Every task gives you four things:

    messages(problem)        the chat messages sent to the model
    extract(problem, reply)  the final answer pulled out of a reply, as a string (or None)
    check(problem, reply)    True if the reply is correct
    verify(problem, reply)   what a realistic checker could tell you without the answer key
                             (True / False), or None if the task has no such checker

Built-in tasks:
    gsm8k          grade-school maths, English (OpenAI, MIT licence)
    mgsm_<lang>    the same kind of problems in 10 more languages, e.g. mgsm_bn, mgsm_te
                   (Google Research, CC BY-SA 4.0)
    mbpp           short Python functions graded by unit tests (Google Research, CC BY 4.0)
    json_booking   turn a restaurant booking into JSON with four fields (generated here)

To add your own task, subclass Task and call register(). See json_booking at the bottom.
"""
import json
import random
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".cache" / "fewer-bits"

URLS = {
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "mgsm": "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{lang}.tsv",
    "mbpp": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json",
}
MGSM_LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]


def _download(url, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------- numbers

def to_ascii_digits(text):
    """Turn Bengali, Telugu, Devanagari, Thai, full-width... digits into 0-9."""
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def canonical_number(s):
    """'1,000.50' -> '1000.5', '18.00' -> '18'. Returns None if s has no number."""
    if s is None:
        return None
    s = to_ascii_digits(str(s))
    s = re.sub("(?<=\\d)[,\u066c\u2009\u202f](?=\\d{3}\\b)", "", s)
    m = NUMBER.findall(s)
    if not m:
        return None
    x = float(m[-1])
    if x == int(x):
        return str(int(x))
    return f"{x:.6f}".rstrip("0").rstrip(".")


ANSWER_LINE = re.compile(r"answer\s*[:：]\s*(.*)", re.IGNORECASE)


def last_number_answer(reply):
    """Prefer the text after the last 'Answer:', otherwise the last number in the reply."""
    if reply is None:
        return None
    hits = ANSWER_LINE.findall(reply)
    for hit in reversed(hits):
        n = canonical_number(hit.replace("$", ""))
        if n is not None:
            return n
    return canonical_number(reply.replace("$", ""))


# ---------------------------------------------------------------- base class

class Task:
    name = "task"
    has_verifier = False

    def load_all(self):
        """Return every problem as a list of dicts with at least 'id' and 'answer'."""
        raise NotImplementedError

    def messages(self, problem):
        raise NotImplementedError

    def extract(self, problem, reply):
        raise NotImplementedError

    def check(self, problem, reply):
        got = self.extract(problem, reply)
        return got is not None and got == problem["answer"]

    def verify(self, problem, reply):
        return None


# ---------------------------------------------------------------- maths

MATH_PROMPT = ("Solve this problem. Work it out briefly, then write the final answer on the last line "
               "in the form: Answer: <number>\n\n{question}")


class GSM8K(Task):
    name = "gsm8k"

    def load_all(self):
        rows = [json.loads(ln) for ln in _download(URLS["gsm8k"], "gsm8k_test.jsonl").splitlines() if ln.strip()]
        return [{"id": f"gsm8k-{i:04d}", "question": r["question"],
                 "answer": canonical_number(r["answer"].split("####")[-1])} for i, r in enumerate(rows)]

    def messages(self, problem):
        return [{"role": "user", "content": MATH_PROMPT.format(question=problem["question"])}]

    def extract(self, problem, reply):
        return last_number_answer(reply)


class MGSM(Task):
    def __init__(self, lang):
        if lang not in MGSM_LANGS:
            raise ValueError(f"MGSM has no '{lang}'. Choose from {MGSM_LANGS}")
        self.lang = lang
        self.name = f"mgsm_{lang}"

    def load_all(self):
        text = _download(URLS["mgsm"].format(lang=self.lang), f"mgsm_{self.lang}.tsv")
        problems = []
        for i, line in enumerate(ln for ln in text.splitlines() if ln.strip()):
            question, answer = line.rsplit("\t", 1)
            problems.append({"id": f"{self.name}-{i:03d}", "question": question.strip(),
                             "answer": canonical_number(answer)})
        return problems

    def messages(self, problem):
        return [{"role": "user", "content": MATH_PROMPT.format(question=problem["question"])}]

    def extract(self, problem, reply):
        return last_number_answer(reply)


# ---------------------------------------------------------------- code

CODE_PROMPT = ("{task}\nYour function must pass this test:\n{test}\n\n"
               "Reply with only the Python code, inside one ```python block.")

CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(reply):
    if reply is None:
        return None
    blocks = CODE_BLOCK.findall(reply)
    if blocks:
        return max(blocks, key=len).strip()
    return reply.strip() or None


def run_python(code, timeout=10):
    """Run code in a separate Python process with a time and memory limit. True if it exits cleanly.

    This executes model-written code. Run it on Colab or Kaggle, not on a machine with
    anything you care about."""
    def limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
            resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "solution.py"
        script.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, capture_output=True,
                               timeout=timeout, preexec_fn=limits if sys.platform != "win32" else None)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


class MBPP(Task):
    name = "mbpp"
    has_verifier = True

    def load_all(self):
        rows = json.loads(_download(URLS["mbpp"], "sanitized-mbpp.json"))
        rows = [r for r in rows if 11 <= r["task_id"] <= 510]      # the official test split
        return [{"id": f"mbpp-{r['task_id']}", "question": r["prompt"], "tests": r["test_list"],
                 "imports": r["test_imports"], "answer": None} for r in rows]

    def messages(self, problem):
        return [{"role": "user", "content": CODE_PROMPT.format(task=problem["question"],
                                                               test=problem["tests"][0])}]

    def extract(self, problem, reply):
        return extract_code(reply)

    def check(self, problem, reply):
        code = self.extract(problem, reply)
        if not code:
            return False
        return run_python("\n".join(problem["imports"] + [code, ""] + problem["tests"]))

    def verify(self, problem, reply):
        """Only the test shown in the prompt: what you would have without the hidden tests."""
        code = self.extract(problem, reply)
        if not code:
            return False
        return run_python("\n".join(problem["imports"] + [code, "", problem["tests"][0]]))


# ---------------------------------------------------------------- JSON

NAMES = ["Asha", "Rohan", "Meera", "Kabir", "Ishaan", "Priya", "Arjun", "Sneha", "Farhan", "Lakshmi",
         "Neil", "Tara", "Vikram", "Ananya", "Zoya", "Dev", "Nisha", "Rahul", "Kavya", "Omar"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve"]
TEMPLATES = [
    "Hi, could you book a table for {party} on {day} at {time}? The name is {name}.",
    "{name} here. We are {party} people and would like to come in on {day}, around {time}.",
    "Table for {party}, {day}, {time}, under {name} please.",
    "Please reserve a table at {time} this {day}. There will be {party} of us. Name: {name}.",
    "Can I get a booking for {day}? {party} guests, {time}. It's for {name}.",
    "I'd like to book for {name}: {party} people, {time} on {day}.",
]
JSON_PROMPT = ("Turn this booking request into JSON with exactly these keys: "
               "\"name\" (string), \"party_size\" (integer), \"day\" (weekday, e.g. \"Friday\"), "
               "\"time\" (24-hour \"HH:MM\"). Reply with the JSON only.\n\nRequest: {text}")


def _say_time(h, m, rng):
    h12 = h % 12 or 12
    ampm = "am" if h < 12 else "pm"
    choices = [f"{h:02d}:{m:02d}", f"{h12}:{m:02d} {ampm}"]
    if m == 0:
        part = "morning" if h < 12 else "afternoon" if h < 17 else "evening"
        choices += [f"{h12} {ampm}", f"{h12} o'clock in the {part}"]
    if m == 30:
        choices.append(f"half past {h12} {ampm}")
    if m == 45:
        choices.append(f"quarter to {(h12 % 12) + 1} {ampm if h != 11 else 'pm'}")
    return rng.choice(choices)


class JSONBooking(Task):
    name = "json_booking"
    has_verifier = True
    KEYS = {"name", "party_size", "day", "time"}

    def load_all(self, n=1000):
        rng = random.Random(1234)
        problems = []
        for i in range(n):
            h, m = rng.choice(range(11, 23)), rng.choice([0, 0, 15, 30, 45])
            party = rng.randint(1, 12)
            answer = {"name": rng.choice(NAMES), "party_size": party, "day": rng.choice(DAYS),
                      "time": f"{h:02d}:{m:02d}"}
            spoken_party = NUMBER_WORDS[party - 1] if rng.random() < 0.5 else str(party)
            text = rng.choice(TEMPLATES).format(party=spoken_party, day=answer["day"],
                                                time=_say_time(h, m, rng), name=answer["name"])
            text = re.sub(r"(^|[.?!] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
            problems.append({"id": f"json-{i:04d}", "question": text,
                             "answer": json.dumps(answer, sort_keys=True)})
        return problems

    def messages(self, problem):
        return [{"role": "user", "content": JSON_PROMPT.format(text=problem["question"])}]

    @staticmethod
    def _parse(reply):
        if reply is None:
            return None
        start = reply.find("{")
        while start != -1:
            depth = 0
            for j in range(start, len(reply)):
                depth += {"{": 1, "}": -1}.get(reply[j], 0)
                if depth == 0:
                    try:
                        obj = json.loads(reply[start:j + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
            start = reply.find("{", start + 1)
        return None

    def extract(self, problem, reply):
        obj = self._parse(reply)
        if obj is None or set(obj) != self.KEYS:
            return None
        try:
            hh, mm = str(obj["time"]).strip().split(":")
            norm = {"name": str(obj["name"]).strip().title(), "party_size": int(obj["party_size"]),
                    "day": str(obj["day"]).strip().title(), "time": f"{int(hh):02d}:{int(mm):02d}"}
        except (ValueError, TypeError):
            return None
        return json.dumps(norm, sort_keys=True)

    def verify(self, problem, reply):
        """A schema check: right keys, right types, a real weekday and a valid time."""
        got = self.extract(problem, reply)
        if got is None:
            return False
        obj = json.loads(got)
        h, m = map(int, obj["time"].split(":"))
        return obj["day"] in DAYS and 1 <= obj["party_size"] <= 50 and 0 <= h < 24 and 0 <= m < 60


# ---------------------------------------------------------------- registry

TASKS = {"gsm8k": GSM8K(), "mbpp": MBPP(), "json_booking": JSONBooking()}
TASKS.update({f"mgsm_{lang}": MGSM(lang) for lang in MGSM_LANGS})


def register(task):
    TASKS[task.name] = task


def get(name):
    if isinstance(name, Task):
        return name
    if name not in TASKS:
        raise KeyError(f"Unknown task '{name}'. Known: {sorted(TASKS)}")
    return TASKS[name]


def load_problems(task, n=200, seed=0):
    """A fixed random subset of n problems. Same task, n and seed always give the same set."""
    task = get(task)
    problems = task.load_all()
    if n is None or n >= len(problems):
        return problems
    picked = sorted(random.Random(seed).sample(range(len(problems)), n))
    return [problems[i] for i in picked]


def freeze(problems, path):
    """Save your evaluation set. Commit this file and never change it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return path


def load_frozen(path):
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
