"""A small client for Ollama, the program that runs the model on this machine (https://ollama.com).
No photo leaves the computer."""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass

import requests

# Temperature 0: the most likely answer, almost always the same. num_ctx leaves room for five pictures;
# beyond it Ollama silently drops the oldest messages, which here would be the examples.
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192}


@dataclass
class Reply:
    text: str = ""
    seconds: float = 0.0
    tokens: int = 0                      # length of the question, pictures included
    cut: bool = False                    # the answer was too long and was stopped


class Ollama:
    def __init__(self) -> None:
        host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/") or "127.0.0.1:11434"
        host = host if "://" in host else f"http://{host}"
        self.url = host.replace("//0.0.0.0", "//127.0.0.1")
        if self.url.count(":") < 2:
            self.url += ":11434"
        self.http = requests.Session()
        self.http.trust_env = False      # a system proxy must not catch localhost
        self.best: dict[str, float] = {}          # {model: the most of it that the graphics card has held}
        self.rest = 2                    # seconds that a graphics card needs to free its memory

    def _call(self, path: str, body: dict | None = None) -> requests.Response:
        try:
            r = self.http.request("POST" if body else "GET", self.url + path, json=body,
                                  stream=bool(body), timeout=(5, 600))
        except requests.RequestException as e:
            raise SystemExit("Ollama does not answer. Install it from https://ollama.com, or start it "
                             "with: ollama serve") from e
        if r.status_code >= 400:
            try:
                why = r.json().get("error", r.text)
            except ValueError:
                why = r.text
            raise SystemExit(f"Ollama says: {why}")
        return r

    def installed(self) -> dict[str, str]:
        """{model: fingerprint}"""
        found = self._call("/api/tags").json().get("models") or []
        return {m["name"].removesuffix(":latest"): m.get("digest", "")[:12] for m in found}

    def digest(self, model: str) -> str:
        found = self.installed()
        if model.removesuffix(":latest") not in found:
            raise SystemExit(f"This model is not installed yet. Run: ollama pull {model}")
        return found[model.removesuffix(":latest")]

    def loaded(self) -> dict[str, float]:
        """{model in memory: the share of it that is on the graphics card}"""
        found = self._call("/api/ps").json().get("models") or []
        return {m["name"].removesuffix(":latest"): m.get("size_vram", 0) / m["size"] if m.get("size") else 1
                for m in found}

    def load(self, model: str, alone: bool = False) -> None:
        """Put a model in memory, if it is not there yet. alone: take the others out first. When memory is short,
        Ollama leaves a part of the model on the processor, which is much slower. Then it gets a second try, with the
        whole graphics card."""
        name = model.removesuffix(":latest")
        if alone and set(self.loaded()) - {name}:
            self.unload()
        for second in (False, True):
            self._call("/api/generate", {"model": model, "keep_alive": "30m", "options": OPTIONS}).close()
            share = self.loaded().get(name, 1)
            if second or share >= self.best.get(name, 1):
                break
            self.unload()
        if share < 1 and name not in self.best:
            print(f"{model}: {share:.0%} on the graphics card, the rest on the processor", flush=True)
        self.best[name] = max(share, self.best.get(name, 0))

    def unload(self) -> None:
        """Take every model out of memory, to leave the graphics card to something else."""
        loaded = self.loaded()
        for name in loaded:
            self._call("/api/generate", {"model": name, "keep_alive": 0}).close()
        stop = time.perf_counter() + 10
        while self.loaded() and time.perf_counter() < stop:
            time.sleep(.1)
        time.sleep(self.rest if loaded else 0)

    def ask(self, model: str, question: str, pictures: list[bytes], solved=(), listen=None) -> Reply:
        """One question about one or several pictures (JPEG). solved = [(question, picture, right answer), ...],
        told first, as earlier turns of the conversation. listen(text so far) is called while the model writes."""
        def turn(text, jpegs):
            return {"role": "user", "content": text, "images": [base64.b64encode(x).decode() for x in jpegs]}

        messages = []
        for q, picture, answer in solved:
            messages += [turn(q, [picture]), {"role": "assistant", "content": answer}]
        body = {"model": model, "stream": True, "think": False, "keep_alive": "30m",
                "options": {**OPTIONS, "num_predict": 900}, "messages": messages + [turn(question, pictures)]}
        reply, start = Reply(), time.perf_counter()
        try:
            for line in self._call("/api/chat", body).iter_lines():
                part = json.loads(line) if line else {}
                if "error" in part:
                    raise SystemExit(f"Ollama says: {part['error']}")
                reply.text += (part.get("message") or {}).get("content") or ""
                if listen:
                    listen(reply.text)
                if part.get("done"):
                    reply.tokens = part.get("prompt_eval_count") or 0
                    reply.cut = part.get("done_reason") == "length"
        except requests.RequestException as e:
            raise SystemExit("Ollama stopped in the middle of an answer.") from e
        reply.seconds = time.perf_counter() - start
        return reply
