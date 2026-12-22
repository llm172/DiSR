"""Run the DiSR main comparisons for a single domain."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, stdev

from data import TARGETS, load_domain, target_groups
from metrics import evaluate
from models import EVALUATORS, Models, connect
from prompt_optimizer import manual_prompt, optimize


def learn(domain, sources, adapt, models):
    """Share exactly one scaffold across target tasks and evaluation models."""
    propose, score = models.propose, models.score
    scaffold = optimize(domain, sources, propose, score)
    prompts = {}
    for task, rows in adapt.items():
        target = {task: rows}
        prompts[task] = {
            "Manual": manual_prompt(domain),
            "OPRO": optimize(domain, target, propose, score),
            "DiSR": optimize(domain, target, propose, score, scaffold=scaffold),
        }
    return scaffold, prompts


def benchmark(domain, prompts, test, models, evaluators):
    """Score the same held-out questions across methods within a trial."""
    calibrate = domain == "commonsense"
    datasets = {task: target_groups(task, rows) for task, rows in test.items()}
    for model in evaluators:
        for method in ("Manual", "OPRO", "DiSR"):
            pooled = []
            for task, groups in datasets.items():
                hits, probabilities = [], []
                for target, rows in groups.items():
                    outputs = models.predict(
                        model, prompts[target][method], rows, confidence=calibrate
                    )
                    for (label, probability), row in zip(outputs, rows, strict=True):
                        hits.append(label == row.answer)
                        if calibrate:
                            probabilities.append(probability)
                if calibrate:
                    yield model, method, task, evaluate(hits, probabilities)
                else:
                    pooled.extend(hits)
            if not calibrate:
                yield model, method, domain, evaluate(pooled)


def summarize(trials):
    """Compute each metric per trial before averaging. Keep undefined AUROCs null."""
    groups = defaultdict(list)
    for trial in trials:
        for model, method, task, scores in trial:
            groups[model, method, task].append(scores)
    rows = []
    for (model, method, task), group in groups.items():
        if len(group) != len(trials):
            raise ValueError("inconsistent trial coverage")
        row = {"model": model, "method": method, "task": task}
        for name in group[0]:
            values = [scores[name] for scores in group]
            row[name] = None if None in values else {"mean": fmean(values), "sd": stdev(values)}
        rows.append(row)
    return rows


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=TARGETS)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="data root with source, adapt and test or validation splits under each domain",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results"), help="prompt and score directory"
    )
    parser.add_argument("--seeds", type=int, nargs=3, default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", help="subset of the domain's evaluation models")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-data", action="store_true", help="check splits without inference")
    args = parser.parse_args()
    domain = args.domain
    evaluators = args.models or EVALUATORS[domain]
    if len(set(args.seeds)) != 3 or args.workers < 1:
        parser.error("use three different seeds and a positive worker count")
    if len(set(evaluators)) != len(evaluators) or set(evaluators) - set(EVALUATORS[domain]):
        parser.error(f"choose distinct models from {EVALUATORS[domain]}")

    if args.check_data:
        for seed in args.seeds:
            sources, adapt, test = load_domain(args.data, domain, seed)
            print(
                f"{domain} seed={seed} source={len(sources)} adapt={len(adapt)}",
                {task: len(rows) for task, rows in test.items()},
            )
        return

    out = args.out / domain
    if (out / "summary.json").exists():
        parser.error(f"{out} already contains a summary. Use --out to select a new directory.")
    trials = []
    with connect() as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in args.seeds:
            sources, adapt, test = load_domain(args.data, domain, seed)
            models = Models(client, pool, seed)
            print(f"{domain} seed={seed} optimizing prompts", flush=True)
            scaffold, prompts = learn(domain, sources, adapt, models)
            out.mkdir(parents=True, exist_ok=True)
            save(out / f"prompts-{seed}.json", {"scaffold": scaffold, "prompts": prompts})
            print(f"{domain} seed={seed} evaluating {len(evaluators)} models", flush=True)
            trial = list(benchmark(domain, prompts, test, models, evaluators))
            save(out / f"scores-{seed}.json", trial)
            trials.append(trial)
    save(out / "summary.json", {"seeds": args.seeds, "results": summarize(trials)})
    print(out / "summary.json")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
