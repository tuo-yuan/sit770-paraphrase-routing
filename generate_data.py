"""
HumanEval paraphrase robustness experiment - data generation (Task 2.2).

Three stages:
  paraphrase  - generate four docstring variants per problem
  sample      - sample completions from gpt-4o-mini and deepseek-v3
  evaluate    - run the unit tests, compute metrics, print the Table 1 rows

    python generate_data.py paraphrase
    python generate_data.py sample
    python generate_data.py evaluate

Set OPENAI_API_KEY and DEEPSEEK_API_KEY in the environment before the sample
stage (keys are read from env vars, never stored in the repo). The evaluate
stage runs model output as Python in a subprocess, so run it in a container
if you don't trust the models.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

RESULTS = Path("./results")
PARAPHRASES_FILE = RESULTS / "paraphrases.json"
COMPLETIONS_FILE = RESULTS / "completions.json"
METRICS_FILE = RESULTS / "metrics.json"

MODELS = {
    "gpt-4o-mini": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "in_price": 0.15,    # USD per 1M tokens
        "out_price": 0.60,
        "batch_samples": True,
    },
    "deepseek-v3": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",   # DeepSeek-V3 is served under the deepseek-chat name
        "in_price": 0.27,           # verify against current DeepSeek pricing
        "out_price": 1.10,
        "batch_samples": False,     # DeepSeek API only allows n=1, so we fan out
    },
}

# the paraphraser is also one of the evaluated models, so there is a possible
# self-paraphrase bias on gpt-4o-mini; this is acknowledged in the paper.
PARAPHRASER = "gpt-4o-mini"

N = 10              # samples per (problem, paraphrase)
TEMPERATURE = 0.2
TOP_P = 0.95
MAX_TOKENS = 512
EXEC_TIMEOUT = 10   # seconds; a couple of HumanEval tests are slow

VARIANTS = {
    "v0_original": None,
    "v1_verbose": "Make the docstring more verbose with redundant restatement and filler phrasing. Keep all original info. Don't add new constraints or examples.",
    "v2_terse": "Make the docstring minimal and terse. Remove redundancy and filler. Keep essential spec (including any examples).",
    "v3_decomposed": "Rewrite the docstring as a numbered list of sub-steps describing what the function should do. Same spec, just decomposed.",
    "v4_no_examples": "Remove all input-output examples and any '>>>' doctest blocks. Keep the prose description as-is, don't paraphrase it.",
}

PARAPHRASER_SYSTEM = (
    "You are paraphrasing Python function docstrings for an experiment on LLM robustness. "
    "The paraphrase MUST specify the EXACT SAME function: same inputs, outputs, edge cases. "
    "Do not change the function name or signature. "
    "Output ONLY the new docstring contents (the text that goes between the triple quotes). "
    "No surrounding quotes, no preamble, no commentary."
)

SAMPLE_SYSTEM = "Complete the Python function. Return ONLY the function body. No markdown, no explanation."


def make_client(model_name):
    config = MODELS[model_name]
    return OpenAI(api_key=os.getenv(config["key_env"]), base_url=config["base_url"])


def load_humaneval():
    from datasets import load_dataset
    return list(load_dataset("openai_humaneval", split="test"))


def split_prompt(prompt):
    # split a HumanEval prompt into (signature lines, docstring text)
    match = re.search(r'"""(.*?)"""', prompt, flags=re.DOTALL)
    if match is None:
        match = re.search(r"'''(.*?)'''", prompt, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"no docstring found in prompt:\n{prompt}")
    docstring = match.group(1)
    signature = prompt[: match.start()].rstrip() + "\n"
    return signature, docstring


def rebuild_prompt(signature, new_docstring):
    body = textwrap.indent(new_docstring.strip("\n"), "    ")
    return f'{signature}    """\n{body}\n    """\n'


# ---------- stage 1: paraphrase generation ----------

def paraphrase_once(client, model_id, instruction, original_docstring, signature):
    user_message = (
        f"Variant instruction: {instruction}\n\n"
        f"Original docstring:\n```\n{original_docstring.strip()}\n```\n\n"
        f"Function signature (do NOT change):\n```\n{signature.strip()}\n```\n\n"
        "Output only the new docstring text."
    )
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": PARAPHRASER_SYSTEM},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                max_tokens=600,
            )
            return response.choices[0].message.content.strip()
        except Exception as error:
            if attempt == 2:
                raise
            print(f"  paraphraser retry {attempt + 1}: {error}")
            time.sleep(5 * (attempt + 1))


def stage_paraphrase():
    client = make_client(PARAPHRASER)
    model_id = MODELS[PARAPHRASER]["model"]
    problems = load_humaneval()
    paraphrases = {}

    for problem in tqdm(problems, desc="paraphrasing"):
        signature, original = split_prompt(problem["prompt"])
        variants = {"v0_original": rebuild_prompt(signature, original)}
        for name, instruction in VARIANTS.items():
            if name == "v0_original":
                continue
            new_docstring = paraphrase_once(client, model_id, instruction, original, signature)
            variants[name] = rebuild_prompt(signature, new_docstring)
        paraphrases[problem["task_id"]] = variants

    RESULTS.mkdir(exist_ok=True)
    PARAPHRASES_FILE.write_text(json.dumps(paraphrases, indent=2))
    print(f"wrote {PARAPHRASES_FILE}")


# ---------- stage 2: sample completions ----------

def api_call(client, model_id, prompt, n_samples):
    # one chat.completions.create with retry; returns (texts, in_tokens, out_tokens)
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": SAMPLE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                n=n_samples,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_TOKENS,
            )
            texts = [choice.message.content or "" for choice in response.choices]
            return texts, response.usage.prompt_tokens, response.usage.completion_tokens
        except Exception as error:
            if attempt == 2:
                raise
            print(f"  api retry {attempt + 1}: {error}")
            time.sleep(5 * (attempt + 1))


def call_model(client, model_id, prompt, n_samples, batch_samples):
    # batched n=N if the API supports it, otherwise N parallel n=1 calls
    if batch_samples:
        return api_call(client, model_id, prompt, n_samples)

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda _: api_call(client, model_id, prompt, 1), range(n_samples)))
    texts = [text for result in results for text in result[0]]
    in_tokens = sum(result[1] for result in results)
    out_tokens = sum(result[2] for result in results)
    return texts, in_tokens, out_tokens


def stage_sample():
    if not PARAPHRASES_FILE.exists():
        sys.exit("run the paraphrase stage first")

    paraphrases = json.loads(PARAPHRASES_FILE.read_text())
    completions = json.loads(COMPLETIONS_FILE.read_text()) if COMPLETIONS_FILE.exists() else {}

    in_tokens_total = 0
    out_tokens_total = 0
    cost = 0.0
    calls_since_save = 0

    for model_name, config in MODELS.items():
        completions.setdefault(model_name, {})
        client = make_client(model_name)
        pairs = [(task_id, variant) for task_id in paraphrases for variant in paraphrases[task_id]]
        bar = tqdm(pairs, desc=f"sample {model_name}")

        for task_id, variant in bar:
            completions[model_name].setdefault(task_id, {})
            if variant in completions[model_name][task_id]:
                continue  # resume a previous interrupted run

            texts, in_tokens, out_tokens = call_model(
                client, config["model"], paraphrases[task_id][variant], N,
                batch_samples=config["batch_samples"])
            cost += (in_tokens * config["in_price"] + out_tokens * config["out_price"]) / 1_000_000
            in_tokens_total += in_tokens
            out_tokens_total += out_tokens
            completions[model_name][task_id][variant] = texts
            bar.set_postfix(cost=f"${cost:.2f}")

            calls_since_save += 1
            if calls_since_save >= 50:
                COMPLETIONS_FILE.write_text(json.dumps(completions))
                calls_since_save = 0

    COMPLETIONS_FILE.write_text(json.dumps(completions))
    print(f"\ntokens in={in_tokens_total} out={out_tokens_total}")
    print(f"total cost: ${cost:.2f}")


# ---------- stage 3: execute completions, compute metrics ----------

def execute(prompt, completion, test_code, entry_point):
    # run prompt + completion + test in a subprocess; True if all asserts pass
    completion = re.sub(r"```(?:python)?\n?", "", completion)
    completion = re.sub(r"\n?```", "", completion).rstrip()

    # two completion styles: a bare function body, or a full def. for a full
    # def we drop the prompt's stub and use the completion directly, otherwise
    # indenting it would nest a function inside the empty stub.
    has_own_def = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", completion, re.MULTILINE)
    if has_own_def:
        imports = re.split(r"^def\s+", prompt, maxsplit=1, flags=re.MULTILINE)[0]
        program = imports + completion + "\n\n" + test_code + "\n\n" + f"check({entry_point})\n"
    else:
        lines = completion.split("\n")
        first_nonblank = next((line for line in lines if line.strip()), "")
        if first_nonblank and not first_nonblank[0].isspace():
            completion = "\n".join("    " + line if line.strip() else line for line in lines)
        program = prompt + completion + "\n\n" + test_code + "\n\n" + f"check({entry_point})\n"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write(program)
        path = handle.name
    try:
        result = subprocess.run([sys.executable, path], capture_output=True, timeout=EXEC_TIMEOUT)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def stage_evaluate():
    if not COMPLETIONS_FILE.exists():
        sys.exit("run the sample stage first")

    completions = json.loads(COMPLETIONS_FILE.read_text())
    problems = {problem["task_id"]: problem for problem in load_humaneval()}

    pass1 = {}
    for model_name, by_task in completions.items():
        pass1[model_name] = {}
        for task_id, by_variant in tqdm(by_task.items(), desc=f"eval {model_name}"):
            pass1[model_name][task_id] = {}
            for variant, samples in by_variant.items():
                problem = problems[task_id]
                # tests use the original signature, which we never change, so the
                # original prompt is the right harness for every variant
                n_pass = sum(execute(problem["prompt"], s, problem["test"], problem["entry_point"])
                             for s in samples)
                pass1[model_name][task_id][variant] = n_pass / len(samples)

    metrics = {}
    for model_name, by_task in pass1.items():
        per_variant = {}
        for variant in VARIANTS:
            scores = [by_task[t][variant] for t in by_task if variant in by_task[t]]
            per_variant[variant] = statistics.mean(scores) if scores else float("nan")

        all_scores = [score for variant_scores in by_task.values() for score in variant_scores.values()]
        mean_pass1 = statistics.mean(all_scores)

        # spread across paraphrases per problem, averaged over problems: isolates
        # the paraphrase effect from problem difficulty
        per_problem_std = [statistics.pstdev(list(d.values())) for d in by_task.values() if len(d) >= 2]
        avg_std = statistics.mean(per_problem_std)

        # consistency: fraction of problems where all five paraphrases agree on
        # solved/not, using pass@1 >= 0.5 as the threshold
        agree = sum(1 for d in by_task.values() if len({score >= 0.5 for score in d.values()}) == 1)
        consistency = agree / len(by_task)

        metrics[model_name] = {
            "per_variant_pass1": per_variant,
            "mean_pass1": mean_pass1,
            "per_problem_std_avg": avg_std,
            "consistency_rate": consistency,
        }

    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    print_table(metrics)


def print_table(metrics):
    gpt = metrics.get("gpt-4o-mini", {})
    deepseek = metrics.get("deepseek-v3", {})
    gpt_variants = gpt.get("per_variant_pass1", {})
    deepseek_variants = deepseek.get("per_variant_pass1", {})
    labels = {
        "v0_original": "v0 original",
        "v1_verbose": "v1 verbose",
        "v2_terse": "v2 terse",
        "v3_decomposed": "v3 decomposed",
        "v4_no_examples": "v4 no-examples",
    }

    print("\n% --- paste into the diagnostic table ---")
    print("\\begin{tabular}{lrr}")
    print("\\toprule")
    print("Variant & GPT-4o-mini & DeepSeek-V3 \\\\")
    print("\\midrule")
    for key, label in labels.items():
        print(f"{label:<16} & {gpt_variants.get(key, float('nan')):.2f} "
              f"& {deepseek_variants.get(key, float('nan')):.2f} \\\\")
    print("\\midrule")
    print(f"Mean pass@1 & {gpt.get('mean_pass1', 0):.2f} & {deepseek.get('mean_pass1', 0):.2f} \\\\")
    print(f"Per-problem std (avg) & {gpt.get('per_problem_std_avg', 0):.2f} "
          f"& {deepseek.get('per_problem_std_avg', 0):.2f} \\\\")
    print(f"Consistency rate & {gpt.get('consistency_rate', 0):.2f} "
          f"& {deepseek.get('consistency_rate', 0):.2f} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["paraphrase", "sample", "evaluate"])
    stage = parser.parse_args().stage
    if stage == "paraphrase":
        stage_paraphrase()
    elif stage == "sample":
        stage_sample()
    else:
        stage_evaluate()
