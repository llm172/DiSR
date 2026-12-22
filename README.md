# DiSR

**Decomposing Prompts into Reusable Scaffolds and Task-Specific Residuals**

This repository runs the zero-shot comparisons in Table 1 and Figure 3. Each trial learns one scaffold per domain and shares the resulting prompts across evaluation models.

- **Manual** uses the domain instruction from Section 4.1.
- **OPRO** starts with that instruction and optimizes it directly on each target's adaptation set.
- **DiSR** first maximizes the unweighted mean accuracy across source tasks. Each target then gets a fresh search initialized by scoring the scaffold on its adaptation set. The proposer sees the fixed scaffold at every step and makes small task-specific edits.

Each search runs for 100 steps. PaLM 2-L-IT proposes eight candidates per step at temperature 0.7 and top-p 0.95. PaLM 2-L scores each candidate by accuracy. The meta-prompt shows up to ten of the best distinct instructions in ascending score order. It displays whole percentages while selection uses full precision.

Each step shows the proposer one example per task in a seeded, shuffled order. OPRO and DiSR use the same target examples at each step. Zero-shot evaluation uses only the selected instruction and the current question with its four options.

## Setup

Use Python 3.10 or later in a virtual environment. Run commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Set `DISR_BASE_URL` in the environment to the API base of a chat-completions gateway, including the API version if required. Set `DISR_API_KEY` through the environment if the gateway requires bearer authentication. Use HTTPS for remote calls.

The gateway must route the model names in [src/models.py](src/models.py) to their corresponding models. It must accept a single user message at `POST chat/completions` and return indexed choices with text in `message.content`.

- The proposer accepts `n=8`, `temperature`, `top_p` and `seed`. Each response ends with the proposed instruction in square brackets.
- The scorer and evaluators use greedy decoding with one answer token, A through D. For commonsense evaluation, `logprobs.content` must contain the emitted token and its natural log probability from the model distribution before greedy selection.

## Data

Place UTF-8 files under `data/<domain>/`. Each domain needs three disjoint sets of labelled questions.

| Relative path | Contents |
| --- | --- |
| `source/<source_task>.jsonl` | One file for each of at least two related source tasks with names distinct from the targets |
| `adapt/<target>.jsonl` | One optimization set per target, shared by OPRO and DiSR |
| `test/<target>.*` or `validation/<target>.*` | Complete evaluation split from the table below |

All tasks accept one JSON object per line. Include any passage in the question. Keep choices in A–D order.

```json
{"question":"Which number is even?","choices":["1","2","3","5"],"answer":"B"}
```

For a benchmark with several target subtasks, include a `"subtask"` field on every adaptation and evaluation record. Use the same set of names in both splits. For example, `"subtask":"diagnosis"` in MedMCQA selects the prompt for `medmcqa/diagnosis`. Each subtask gets its own OPRO and DiSR searches. The runner pools predictions within each benchmark before computing metrics. Omitting the field treats the whole file as one task.

Use one source file per source subtask. Its filename stem identifies the subtask and must match the `subtask` field if present. Keep source subtasks separate from all targets in the domain.

The loader also reads the native files below. Rename each file as shown. A normalized JSONL file can replace a native file with the same stem. Supply only one file per task and split.

| Domain | Benchmark | File under the domain directory | Questions per trial |
| --- | --- | --- | ---: |
| commonsense | [LogiQA](https://github.com/lgw863/LogiQA-dataset), English | `test/logiqa.txt` | 651 |
| commonsense | [OpenBookQA](https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip), Main | `test/openbookqa.jsonl` | 500 |
| commonsense | [CosmosQA](https://github.com/wilburOne/cosmosqa), valid.csv | `validation/cosmosqa.csv` | 1,000 of 2,985 |
| medicine | [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) | `test/medmcqa.jsonl` | 1,000 of 6,150 |
| law | [AGIEval v1_1](https://github.com/ruixiangcui/AGIEval/tree/main/data/v1_1) | `test/jec-qa-kd.jsonl`, `test/jec-qa-ca.jsonl` | 479 + 533 |
| finance | [FinEval](https://huggingface.co/datasets/SUFE-AIFLM-Lab/FinEval), val | `validation/advanced_financial_accounting.csv`, `validation/financial_markets.csv`, `validation/corporate_finance.csv` | 21 + 39 + 36 |

MedMCQA records need a gold answer for every question. In the native JSONL schema, `cop` is zero-based (0–3). The loader rejects hidden labels such as `-1`. It checks split sizes and overlap before sampling without replacement. All methods and evaluators share the same sample within a trial.

## Run

Check the local files without making inference requests.

```sh
python src/main.py --domain commonsense --data data --check-data
```

Run the four domains independently with the configured gateway.

```sh
python src/main.py --domain commonsense --data data
python src/main.py --domain medicine --data data
python src/main.py --domain law --data data
python src/main.py --domain finance --data data
```

Each run uses all evaluators for its domain and three seeds (default `--seeds 0 1 2`). Use `--models GPT-4` for a single commonsense evaluator, `--workers` to control parallel question requests, and `--out` to choose a separate output directory.

## Results

Under `results/<domain>/`, each trial writes `prompts-<seed>.json` and `scores-<seed>.json`. The final `summary.json` reports the mean and sample standard deviation across trials, on a 0–1 scale.

- **Table 1** reports per-dataset accuracy, expected calibration error (15 equal-width bins) and AUROC. Confidence is the probability of the chosen answer token. AUROC ranks correct answers above incorrect ones and is null when only one class occurs.
- **Figure 3** reports accuracy pooled over the questions in each professional domain.
