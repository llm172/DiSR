"""Batched zero-shot inference via a chat-completions gateway."""

import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from random import Random
from statistics import fmean
from time import sleep

import httpx

from data import LETTERS, Example
from prompt_optimizer import format_input

PROPOSER = "PaLM 2-L-IT"
SCORER = "PaLM 2-L"
EVALUATORS = {
    "commonsense": (
        "LLaMA-2-7B",
        "LLaMA-2-13B",
        "LLaMA-3-8B",
        "Vicuna-7B",
        "Vicuna-13B",
        "GPT-3.5-Turbo",
        "GPT-4",
    ),
    "medicine": (
        "MedAlpaca-7B",
        "MedAlpaca-13B",
        "Medicine-LLM-7B",
        "Medicine-LLM-13B",
        "ChatDoctor-13B",
        "PMC-LLaMA-13B",
    ),
    "law": (
        "LawGPT-7B",
        "Law-LLM-7B",
        "Law-LLM-13B",
        "DISC-LawLLM-13B",
        "Lawyer-LLaMA-13B",
        "ChatLaw-13B",
    ),
    "finance": (
        "FinMA-7B-full",
        "CFGPT-7B-full",
        "Finance-LLM-7B",
        "Finance-LLM-13B",
        "Tongyi-Finance-14B-Chat",
        "FinGPT-13B-v2",
    ),
}


def connect() -> httpx.Client:
    url = os.getenv("DISR_BASE_URL")
    if not url:
        raise ValueError("Set DISR_BASE_URL to the model gateway's API base URL")
    endpoint = httpx.URL(url)
    if endpoint.scheme != "https" and not (
        endpoint.scheme == "http" and endpoint.host in {"127.0.0.1", "localhost", "::1"}
    ):
        raise ValueError("Use HTTPS for a remote model gateway")
    if not endpoint.host or endpoint.userinfo or endpoint.query or endpoint.fragment:
        raise ValueError("Supply a base URL without credentials, query or fragment")
    key = os.getenv("DISR_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(base_url=endpoint, headers=headers, timeout=180)


class Models:
    def __init__(self, client: httpx.Client, pool: ThreadPoolExecutor, seed: int):
        self.client = client
        self.pool = pool
        self.random = Random(seed)

    def _chat(self, model: str, text: str, **params) -> list[dict]:
        request = {"model": model, "messages": [{"role": "user", "content": text}], **params}
        for attempt in range(4):
            try:
                response = self.client.post("chat/completions", json=request)
            except httpx.RequestError as exc:
                raise ValueError(f"{model} request failed ({type(exc).__name__})") from exc
            if response.is_success:
                break
            if attempt == 3 or response.status_code not in (429, 502, 503, 504):
                raise ValueError(f"{model} request failed (HTTP {response.status_code})")
            delay = response.headers.get("Retry-After", "")
            sleep(int(delay) if delay.isdecimal() else 2**attempt)
        try:
            choices = sorted(response.json()["choices"], key=lambda item: item["index"])
            if [c["index"] for c in choices] != list(range(params.get("n", 1))):
                raise ValueError("unexpected completion indices")
            if not all(isinstance(c["message"]["content"], str) for c in choices):
                raise ValueError("missing completion text")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{model} returned malformed completions") from exc
        return choices

    def propose(self, meta_prompt: str, *, n: int, temperature: float, top_p: float) -> list[str]:
        choices = self._chat(
            PROPOSER,
            meta_prompt,
            n=n,
            temperature=temperature,
            top_p=top_p,
            seed=self.random.randrange(2**31),
        )
        return [choice["message"]["content"] for choice in choices]

    def predict(
        self, model: str, prompt: str, rows: Sequence[Example], *, confidence: bool
    ) -> list[tuple[str, float | None]]:
        def answer(row: Example) -> tuple[str, float | None]:
            text = format_input(prompt, row) + "\nAnswer:"
            (choice,) = self._chat(model, text, temperature=0, max_tokens=1, logprobs=confidence)
            letter = choice["message"]["content"].strip()
            if len(letter) != 1 or letter not in LETTERS:
                raise ValueError(f"{model} must return a single A-D token")
            if not confidence:
                return letter, None
            try:
                (token,) = choice["logprobs"]["content"]
                logp = token["logprob"]
                if (
                    token["token"].strip() != letter
                    or type(logp) not in (int, float)
                    or not -9999 < logp <= 0
                ):
                    raise ValueError("invalid token probability")
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(
                    f"{model} must return one valid answer token log probability"
                ) from exc
            return letter, math.exp(logp)

        return list(self.pool.map(answer, rows))

    def score(self, instruction: str, questions: Sequence[Example]) -> float:
        outputs = self.predict(SCORER, instruction, questions, confidence=False)
        return fmean(
            label == row.answer for (label, _), row in zip(outputs, questions, strict=True)
        )
