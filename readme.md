# Code for SIT770 Task 2.3HD.

- `run_experiment.py` reproduces every number in the paper (Table 1, Table 2,
  Figure 1) by **re-analysing the Task 2.2 completions offline** — no API calls.
- `generate_data.py` is the Task 2.2 pipeline that produced the data
  (paraphrase, sample, evaluate). It needs API keys and is included for
  provenance; you do not need it to reproduce the paper.

## Files

| File | Purpose |
|------|---------|
| `run_experiment.py` | Scores completions, runs the voting/routing analysis, prints all tables, saves `cost_accuracy.pdf`. |
| `generate_data.py`  | Task 2.2 data generation: paraphrase docstrings, sample completions from gpt-4o-mini and deepseek-v3, evaluate. Needs API keys. |
| `completions.json`  | `{model: {task_id: {variant: [completion, ...]}}}` from Task 2.2. |
| `metrics.json`      | Task 2.2 logged metrics; used as a reproduction sanity check. |
| `paraphrases.json`  | The five docstring paraphrases per problem. |

## usage

```bash
pip install matplotlib
python run_experiment.py
```

## Regenerate the data (optional)

```bash
pip install openai datasets tqdm
export OPENAI_API_KEY=...
export DEEPSEEK_API_KEY=...
python generate_data.py paraphrase
python generate_data.py sample
python generate_data.py evaluate
```

## Notes

- `completions.json` also contains a third model (`deepseek-v4-flash`)
  but not used in this task.
- API keys are read from environment variables.
