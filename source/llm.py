"""LLM calls through Groq, with retries, a second model, checks on the answer, and a log of every call."""
import json
import re
import time

import requests

from config import secret

URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # the second is used when the first one fails
TRIES = 2
DAILY_LIMIT = 80  # Groq's free plan allows about 100 requests a day

SYSTEM = ("You write for a public weather service in Lahore, Pakistan. Use only the facts you are given. "
          "Never write a number that is not in the facts, and do not add facts of your own. Do not recommend medicines. "
          "Plain, calm English. Answer with one JSON object and nothing else.")


def invented_numbers(text, facts):
    """Numbers in the text that are not in the facts (rounding is fine). This catches made-up values."""
    number = r"\d+(?:\.\d+)?"
    known = [float(n) for n in re.findall(number, facts)] + [24]
    text = re.sub(r"K?N95|PM ?2\.5|PM ?10|FFP2", "", text)
    return [n for n in re.findall(number, text) if not any(abs(float(n) - k) <= 0.5 for k in known)]


class Writer:
    """Asks the LLM and keeps the call log. `used_today` is how many calls were already made in the last 24 hours."""

    def __init__(self, used_today=0):
        self.used_today = used_today
        self.log = []

    def ask(self, agent, task, facts, fields):
        """Return ({field: text}, model name), or (None, None) if every attempt failed."""
        facts = json.dumps(facts, ensure_ascii=False)
        prompt = f"{task}\n\nJSON fields: {', '.join(fields)}\n\nFacts:\n{facts}"
        for model in MODELS:
            for _ in range(TRIES):
                answer, status, problem, wait = self._call(agent, model, prompt, facts, fields)
                if status == "ok":
                    return answer, model
                if status == "skipped":
                    return None, None
                time.sleep(wait)
        return None, None

    def _call(self, agent, model, prompt, facts, fields):
        started, response, status, problem, answer, wait = time.time(), "", "failed", "", None, 0
        if not secret("GROQ_API_KEY"):
            status, problem = "skipped", "GROQ_API_KEY is missing"
        elif self.used_today >= DAILY_LIMIT:
            status, problem = "skipped", "daily limit reached"
        else:
            self.used_today += 1
            try:
                reply = requests.post(URL, timeout=40, headers={"Authorization": "Bearer " + secret("GROQ_API_KEY")}, json={
                    "model": model, "temperature": 0.3, "max_completion_tokens": 1500, "reasoning_effort": "low",
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
                if reply.ok:
                    response = reply.json()["choices"][0]["message"]["content"] or ""
                    answer, problem = self._check(response, facts, fields)
                    status = "rejected" if problem else "ok"
                else:
                    problem, response = f"HTTP {reply.status_code}", reply.text[:500]
                    if reply.status_code == 429:  # too many requests: wait as long as Groq asks, within reason
                        try:
                            wait = min(float(reply.headers.get("retry-after", 5)), 20)
                        except ValueError:
                            wait = 5
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
                problem = type(error).__name__
        self.log.append({"call": f"{agent} {len(self.log) + 1}", "agent": agent, "model": model, "prompt": prompt,
                         "response": response, "latency_seconds": round(time.time() - started, 2), "status": status,
                         "problem": problem})
        return answer, status, problem, wait

    @staticmethod
    def _check(response, facts, fields):
        """The answer must be JSON with every field, a sensible length, and no invented numbers."""
        try:
            answer = json.loads(response)
        except ValueError:
            return None, "not valid JSON"
        if not isinstance(answer, dict):
            return None, "not a JSON object"
        texts = {f: answer.get(f) for f in fields}
        if not all(isinstance(t, str) and 5 <= len(t.strip()) <= 2500 for t in texts.values()):
            return None, "a field is missing, empty or too long"
        wrong = invented_numbers(" ".join(texts.values()), facts)
        if wrong:
            return None, f"numbers that are not in the forecast: {', '.join(wrong[:5])}"
        return {f: t.strip() for f, t in texts.items()}, ""
