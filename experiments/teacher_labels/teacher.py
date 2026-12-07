"""Step-level judgements from a teacher LLM behind an OpenAI-compatible endpoint.

The teacher is shown a question and its numbered solution steps and asked for
the index of the first incorrect step, the protocol ProcessBench uses. Step
labels follow from that index: steps before it are "+", the step itself and
every later step are "-", and a solution with no error is all "+". This matches
how Math-Shepherd's Monte Carlo labels behave after an error.

Only the standard library is used, so the scripts run in the training
environment without extra packages.
"""

import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter

SYSTEM_PROMPT = (
    "You are a careful grader of step-by-step math solutions. "
    "You check every step for arithmetic, algebra, logic and whether it follows "
    "from the question and the earlier steps."
)

USER_TEMPLATE = """Question:
{question}

Solution steps:
{steps}

Find the first step that contains an error (a wrong calculation, a wrong
equation, a step that does not follow, or a misreading of the question).
A step that is correct but merely unnecessary is not an error.

Answer with a single JSON object and nothing after it:
{{"first_error": <step number, or -1 if every step is correct>}}"""

JSON_RE = re.compile(r"\{[^{}]*\"first_error\"\s*:\s*(-?\d+)[^{}]*\}")
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def build_messages(question, steps):
    numbered = "\n".join("Step {0}: {1}".format(i + 1, strip_step_prefix(s))
                         for i, s in enumerate(steps))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question.strip(), steps=numbered)},
    ]


def strip_step_prefix(step):
    """Drop a leading 'Step k:' so the prompt numbers every step exactly once."""
    return re.sub(r"^\s*Step\s*\d+\s*:\s*", "", step).strip()


def parse_first_error(text, n_steps):
    """First-error index (0-based, -1 = no error) from a reply, or None if unusable.

    The model numbers steps from 1; the last JSON object in the visible answer wins.
    """
    if text is None:
        return None
    visible = THINK_RE.sub("", text)
    matches = JSON_RE.findall(visible)
    if not matches:
        return None
    value = int(matches[-1])
    if value == -1:
        return -1
    if 1 <= value <= n_steps:
        return value - 1
    return None


def labels_from_first_error(first_error, n_steps):
    if first_error == -1:
        return [1] * n_steps
    return [1] * first_error + [0] * (n_steps - first_error)


def first_error_from_labels(labels):
    for i, label in enumerate(labels):
        if label == 0:
            return i
    return -1


def majority(values):
    """Most common non-None value and how many votes it got; ties go to the earliest."""
    votes = [v for v in values if v is not None]
    if not votes:
        return None, 0
    counts = Counter(votes)
    best = max(counts.values())
    for v in votes:
        if counts[v] == best:
            return v, best


class TeacherClient:
    def __init__(self, base_url, model=None, timeout=600, max_tokens=4096,
                 no_think=False, retries=3):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.no_think = no_think
        self.retries = retries
        self.model = model or self.first_model()

    def _request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def first_model(self):
        models = self._request("/models").get("data", [])
        if not models:
            raise RuntimeError("no model listed at {0}/models".format(self.base_url))
        return models[0]["id"]

    def complete(self, messages, temperature=0.0, seed=None):
        """Returns (visible text, reasoning text or '', usage dict)."""
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": self.max_tokens}
        if seed is not None:
            payload["seed"] = seed
        if self.no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        last_error = None
        for attempt in range(self.retries):
            try:
                body = self._request("/chat/completions", payload)
                message = body["choices"][0]["message"]
                content = message.get("content") or ""
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                return content, reasoning, body.get("usage") or {}
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError,
                    json.JSONDecodeError) as error:
                last_error = error
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("teacher request failed after {0} tries: {1}".format(
            self.retries, last_error))

    def judge(self, question, steps, votes=1, temperature=0.6):
        """Majority first-error over `votes` replies (the first one greedy)."""
        messages = build_messages(question, steps)
        replies, usage_total = [], Counter()
        for k in range(votes):
            temp = 0.0 if k == 0 else temperature
            content, reasoning, usage = self.complete(messages, temperature=temp,
                                                      seed=None if k == 0 else k)
            parsed = parse_first_error(content, len(steps))
            if parsed is None and reasoning:
                parsed = parse_first_error(reasoning, len(steps))
            replies.append({"first_error": parsed, "raw": content[-400:]})
            usage_total.update({key: v for key, v in usage.items() if isinstance(v, int)})
        winner, count = majority([r["first_error"] for r in replies])
        return {"first_error": winner, "agree": count, "votes": votes,
                "replies": replies, "usage": dict(usage_total)}
