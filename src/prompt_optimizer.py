"""DiSR scaffold discovery, residual learning and the matched OPRO control."""

from collections.abc import Callable, Mapping, Sequence
from statistics import fmean
from typing import Protocol

from data import Example, LETTERS


ITERATIONS = 100
CANDIDATES = 8
HISTORY = 10
TEMPERATURE = 0.7
TOP_P = 0.95


class Proposer(Protocol):
    def __call__(
        self, meta_prompt: str, *, n: int, temperature: float, top_p: float
    ) -> Sequence[str]: ...


def manual_prompt(domain: str) -> str:
    """Shared initialization P0 from section 4.1."""
    return (
        f"The following are multiple-choice questions about professional {domain}. "
        "Please choose the correct answer from 'A', 'B', 'C', or 'D'."
    )


def format_input(prompt: str, example: Example) -> str:
    options = " ".join(f"{k}: {v}" for k, v in zip(LETTERS, example.choices))
    return f"A: {prompt}\nQ: {example.question} {options}"


def _meta_prompt(
    history: dict[str, float], examples: Sequence[Example], scaffold: str | None
) -> str:
    """Figures 2 and 6–7. Keep the best distinct instructions, best last."""
    top = sorted(history, key=history.get, reverse=True)[:HISTORY]
    pairs = "\n\n".join(
        f"Prompt{i}:\n{prompt}\nScore: {history[prompt] * 100:.0f}"
        for i, prompt in enumerate(reversed(top), 1)
    )
    schema = "\n\n".join(
        f"Input:\n{format_input('<INS>', row)}\nOutput: {row.answer}" for row in examples
    )
    constraint = ""
    if scaffold is not None:
        constraint = (
            f"Instructional scaffold:\n{scaffold}\n"
            "Preserve this scaffold. Make only small, task-specific edits to it. "
            "Return the complete edited instruction.\n\n"
        )
    return (
        f"{pairs}\n\n"
        "The subsequent examples illustrate the application of your instruction: "
        "replace <INS> in each input with your instruction, then read the input "
        "and generate an output. An output is deemed correct if it matches the "
        "provided output; otherwise, it is considered incorrect.\n\n"
        f"{schema}\n\n{constraint}"
        "First, briefly analyze the provided instructions and their scores. What "
        "makes higher-scoring prompts more effective? Based on this analysis, "
        "propose a new, improved instruction that aims to achieve the highest "
        "possible score. Enclose only the new instruction within square brackets."
    )


def _instruction(response: str) -> str:
    # A proposed instruction may itself contain bracketed answer labels.
    text = response.rstrip().removesuffix(".").rstrip()
    if text.endswith("]"):
        depth = 0
        for i in range(len(text) - 1, -1, -1):
            if text[i] == "]":
                depth += 1
            elif text[i] == "[":
                depth -= 1
                if depth == 0:
                    prompt = text[i + 1 : -1].strip()
                    if prompt:
                        return prompt
                    break
    raise ValueError("expected a final nonempty [instruction] from the proposer")


def optimize(
    domain: str,
    tasks: Mapping[str, Sequence[Example]],
    propose: Proposer,
    accuracy: Callable[[str, Sequence[Example]], float],
    *,
    scaffold: str | None = None,
) -> str:
    """Run one full stage. A single task without a scaffold gives OPRO."""
    if not tasks or not all(tasks.values()):
        raise ValueError("optimization requires nonempty task data")
    if scaffold is not None and (not scaffold.strip() or len(tasks) != 1):
        raise ValueError("residual learning requires a scaffold and exactly one target")

    def objective(prompt: str) -> float:
        # Equation 6 gives every task equal weight regardless of sample count.
        scores = [accuracy(prompt, examples) for examples in tasks.values()]
        if not all(0 <= score <= 1 for score in scores):
            raise ValueError("task accuracy must be a fraction in [0, 1]")
        return fmean(scores)

    # Rescore the original scaffold on each target with a new, local history.
    initial = scaffold if scaffold is not None else manual_prompt(domain)
    history = {initial: objective(initial)}
    for step in range(ITERATIONS):
        examples = [rows[step % len(rows)] for rows in tasks.values()]
        responses = propose(
            _meta_prompt(history, examples, scaffold),
            n=CANDIDATES,
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )
        if isinstance(responses, str) or len(responses) != CANDIDATES:
            raise ValueError(f"expected {CANDIDATES} proposal responses per step")
        candidates = [_instruction(response) for response in responses]
        for prompt in candidates:
            score = objective(prompt)
            if prompt not in history or score > history[prompt]:
                history[prompt] = score
    return max(history, key=history.get)
