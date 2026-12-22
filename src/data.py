"""Local, labelled four-choice datasets for the main DiSR evaluation."""

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    question: str
    choices: tuple[str, str, str, str]
    answer: str
    subtask: str | None = None


# A.1. (split, full size, sample size). Keep all rows unless sampling is specified.
TARGETS = {
    "commonsense": {
        "logiqa": ("test", 651, None),
        "openbookqa": ("test", 500, None),
        "cosmosqa": ("validation", 2985, 1000),
    },
    "medicine": {"medmcqa": ("test", 6150, 1000)},
    "law": {
        "jec-qa-kd": ("test", 479, None),
        "jec-qa-ca": ("test", 533, None),
    },
    "finance": {
        "advanced_financial_accounting": ("validation", 21, None),
        "financial_markets": ("validation", 39, None),
        "corporate_finance": ("validation", 36, None),
    },
}
LETTERS = "ABCD"


def _indexed(label):
    if isinstance(label, bool) or str(label) not in {"0", "1", "2", "3"}:
        raise ValueError("expected a labelled, zero-indexed answer in 0..3")
    return LETTERS[int(label)]


def _decode(row):
    """Read the common JSONL format or a published dataset record."""
    q = row["question"]
    if isinstance(q, dict):  # OpenBookQA Main
        options = {opt["label"]: opt["text"] for opt in q["choices"]}
        if len(q["choices"]) != 4:
            raise ValueError("expected four choices")
        return q["stem"], [options[c] for c in LETTERS], row["answerKey"]
    if "answer0" in row:  # CosmosQA
        return (
            row["context"] + "\n" + q,
            [row[f"answer{i}"] for i in range(4)],
            _indexed(row["label"]),
        )
    if "opa" in row:  # MedMCQA with authorized zero-based test labels
        if row["cop"] in (-1, "-1", None):
            raise ValueError("missing MedMCQA test labels (cop=-1); need zero-indexed gold answers")
        return q, [row[f"op{c}"] for c in "abcd"], _indexed(row["cop"])
    if "options" in row:  # AGIEval v1_1
        (label,) = row["label"]
        options = row["options"]
        if len(options) != 4 or any(not s.startswith(f"({c})") for s, c in zip(options, LETTERS)):
            raise ValueError("expected AGIEval options (A) through (D)")
        return q, [s[3:] for s in options], label
    if "A" in row:  # FinEval
        return q, [row[c] for c in LETTERS], row["answer"]
    return q, row["choices"], row["answer"]


def _logiqa(block):
    answer, context, question, *options = block.splitlines()
    # The English release includes A,C,B,D rows and some missing prefixes.
    by_letter = {}
    for letter, text in zip(LETTERS, options, strict=True):
        match = re.match(r"^([A-D])[.? ](.*)$", text)
        if match:
            letter, text = match.groups()
        by_letter[letter] = text
    return context + "\n" + question, [by_letter[c] for c in LETTERS], answer.upper()


def _read(path: Path) -> list[Example]:
    examples = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".txt":
            rows = re.split(r"\r?\n\s*\r?\n", f.read().strip())
        elif path.suffix == ".csv":
            rows = csv.DictReader(f)
        else:
            rows = f
        for i, row in enumerate(rows, 1):
            try:
                subtask = None
                if path.suffix == ".txt":
                    q, choices, answer = _logiqa(row)
                else:
                    record = json.loads(row) if isinstance(row, str) else row
                    q, choices, answer = _decode(record)
                    subtask = record.get("subtask")
                    if subtask is not None:
                        if not isinstance(subtask, str) or not subtask.strip():
                            raise ValueError("expected a nonempty subtask name")
                        subtask = subtask.strip()
                if not isinstance(choices, list) or len(choices) != 4:
                    raise ValueError("expected four choices")
                if any(not isinstance(s, str) or not s.strip() for s in (q, *choices)):
                    raise ValueError("question and choices must be nonempty text")
                if answer not in tuple(LETTERS):
                    raise ValueError("expected exactly one label A, B, C or D")
                examples.append(
                    Example(q.strip(), tuple(s.strip() for s in choices), answer, subtask)
                )
            except (TypeError, KeyError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}, row {i}: {exc}") from exc
    if not examples:
        raise ValueError(f"empty dataset: {path}")
    return examples


def _load(directory: Path, task: str) -> list[Example]:
    files = [p for p in directory.glob(task + ".*") if p.suffix in {".jsonl", ".csv", ".txt"}]
    if len(files) != 1:
        raise ValueError(f"expected exactly one file for {task} in {directory}")
    return _read(files[0])


def target_groups(task: str, rows: list[Example]) -> dict[str, list[Example]]:
    """Keep the benchmark as the reporting unit, with one prompt per target subtask."""
    groups = defaultdict(list)
    for row in rows:
        key = task if row.subtask is None else f"{task}/{row.subtask}"
        groups[key].append(row)
    if task in groups and len(groups) > 1:
        raise ValueError(f"{task}: missing subtask labels on some questions")
    return dict(groups)


def _check_disjoint(sources, adapt, test):
    # Ignore label and choice order so relabelling cannot hide split leakage.
    def norm(s):
        return " ".join(s.casefold().split())

    seen = {}
    for split, tasks in (("source", sources), ("adapt", adapt), ("evaluation", test)):
        for task, examples in tasks.items():
            name = f"{split}/{task}"
            for x in examples:
                key = norm(x.question), tuple(sorted(map(norm, x.choices)))
                prior = seen.setdefault(key, name)
                if prior != name:
                    raise ValueError(f"overlapping examples in {prior} and {name}")


def load_domain(root: Path, domain: str, seed: int):
    """Return separate source, adaptation and final evaluation tasks."""
    directory = Path(root) / domain
    specs = TARGETS[domain]
    names = sorted(p.stem for p in (directory / "source").glob("*.jsonl"))
    source_names = {n.casefold() for n in names}
    if len(source_names) < 2 or source_names.intersection(specs):
        raise ValueError(f"{domain}: supply at least two source tasks distinct from all targets")
    sources = {name: _read(directory / "source" / f"{name}.jsonl") for name in names}
    for name, rows in sources.items():
        if any(row.subtask and row.subtask.casefold() != name.casefold() for row in rows):
            raise ValueError(f"{name}: each source file must contain one matching subtask")
    adapt = {}
    test = {}
    for name, (split, total, _) in specs.items():
        groups = target_groups(name, _load(directory / "adapt", name))
        examples = _load(directory / split, name)
        if len(examples) != total:
            raise ValueError(f"expected all {total} rows for {name} {split}, found {len(examples)}")
        if groups.keys() != target_groups(name, examples).keys():
            raise ValueError(f"{name}: adaptation and evaluation subtasks must match")
        if any(row.subtask and row.subtask.casefold() in source_names for row in examples):
            raise ValueError(f"{name}: source and target subtasks must be distinct")
        adapt.update(groups)
        test[name] = examples
    _check_disjoint(sources, adapt, test)
    # Rotate through randomized training examples in the same order for OPRO and DiSR.
    rng = random.Random(f"{domain}/training/{seed}")
    for rows in (*sources.values(), *adapt.values()):
        rng.shuffle(rows)
    for name, (_, _, sample) in specs.items():
        if sample:
            test[name] = random.Random(seed).sample(test[name], sample)
    return sources, adapt, test
