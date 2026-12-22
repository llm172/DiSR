# DiSR

*Decomposing Prompts into Reusable Scaffolds and Task-Specific Residuals*

DiSR learns a shared instruction from source tasks and refines it for each target. The main experiments compare DiSR with manual prompts and OPRO.

## Setup

In a Python 3.10+ virtual environment, run `python -m pip install -r requirements.txt` from the repository root.

Set `DISR_BASE_URL` to a trusted Chat Completions API base URL. Use HTTPS for remote services. If authentication is required, set `DISR_API_KEY` in the environment. The gateway receives prompts, questions and labeled training examples.

The gateway must serve PaLM 2-L-IT, PaLM 2-L and the selected [evaluation models](src/models.py). Commonsense evaluation requires answer-token log probabilities.

## Data

For `commonsense`, prepare disjoint splits under `data/commonsense/`. See [TARGETS](src/data.py) for task names, evaluation splits and required sizes.

- `source/` holds one JSONL file per source task. Use at least two tasks distinct from the targets.
- `adapt/` holds one file per target, such as `logiqa.jsonl`.
- `test/` and `validation/` hold the full labeled evaluation splits for the corresponding targets.

Each standard JSONL record contains `question`, `choices` (four strings) and `answer` (A–D). If using `subtask`, match its values across adaptation and evaluation. MedMCQA requires gold test labels.

## Run

The first command checks the data offline. The second runs the experiment through the gateway.

```sh
python src/main.py --domain commonsense --check-data
python src/main.py --domain commonsense
```

Other domains are `medicine`, `law` and `finance`. Each run writes prompts, scores and a three-seed summary under `results/`. Use `--out` for a new output directory. Keep keys, datasets and results out of version control.
