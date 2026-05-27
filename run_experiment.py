"""
(Task 2.3).

Offline re-analysis of the completions collected - no new API
calls. Reproduces the diagnostic recap (Table 1), the policy comparison
(Table 2) and the routing sweep (Figure 1), and checks the recomputed pass@1
against the Task 2.2 metrics.

Usage:
    python run_experiment.py

Needs completions.json and metrics.json in the same folder, plus matplotlib.
The HumanEval test suites are downloaded once from GitHub.
"""

import ast
import gzip
import json
import os
import pickle
import re
import statistics
import subprocess
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

COMPLETIONS_FILE = "completions.json"
METRICS_FILE = "metrics.json"
HUMANEVAL_FILE = "HumanEval.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"

MODELS = ["gpt-4o-mini", "deepseek-v3"]
VARIANTS = ["v0_original", "v1_verbose", "v2_terse", "v3_decomposed", "v4_no_examples"]
SAMPLES_PER_CELL = 10
EXEC_TIMEOUT = 8


# turn a stored completion into a runnable program

def strip_markdown_fences(code):
    if "```" not in code:
        return code
    fenced = re.search(r"```(?:python|py)?\s*\n?(.*?)```", code, re.DOTALL)
    return fenced.group(1) if fenced else code.replace("```python", "").replace("```", "")


def defines_function(code, entry_point):
    return re.search(r"(?m)^\s*def\s+" + re.escape(entry_point) + r"\b", code) is not None


def function_body_is_real(source, entry_point):
    # True only if the entry-point function actually contains statements (not
    # just a docstring or pass). Used to reject reconstructions where the
    # completion accidentally landed outside the function.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == entry_point]
    if not functions:
        return False
    body = functions[-1].body
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    return len(body) > 0 and not all(isinstance(statement, ast.Pass) for statement in body)


def trim_until_parses(source, max_lines_removed=25):
    lines = source.split("\n")
    for removed in range(max_lines_removed):
        candidate = "\n".join(lines[: len(lines) - removed]) if removed else source
        if not candidate.strip():
            break
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return None


def reconstruct_solution(prompt, completion, entry_point):
    # The two models store completions differently: gpt-4o-mini as an indented
    # body, deepseek-v3 often as a full function, fenced code, or a body whose
    # first line lost its indentation. Try a few reconstructions and keep the
    # first one whose entry-point body actually holds code.
    code = strip_markdown_fences(completion)
    candidates = []

    if defines_function(code, entry_point):
        imports = prompt.split("def " + entry_point)[0]
        for full_program in (imports + "\n" + code, code):
            trimmed = trim_until_parses(full_program)
            if trimmed:
                candidates.append(trimmed)

    indent_every_line = "\n".join(
        ("    " + line if line.strip() else line) for line in code.split("\n"))
    indent_flush_lines_only = "\n".join(
        ("    " + line if (line.strip() and not line[:1].isspace()) else line)
        for line in code.split("\n"))
    candidates += [prompt + code, prompt + indent_every_line, prompt + indent_flush_lines_only]

    for candidate in candidates:
        if function_body_is_real(candidate, entry_point):
            return candidate
    for candidate in candidates:
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return None


def build_runnable_program(prompt, completion, entry_point, test_code):
    solution = reconstruct_solution(prompt, completion, entry_point)
    if solution is None:
        return "raise SystemExit(1)\n"
    return solution + "\n" + test_code + f"\ncheck({entry_point})\n"


# canonical form used for clustering 

class DocstringRemover(ast.NodeTransformer):
    def drop_leading_docstring(self, node):
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        return self.drop_leading_docstring(node)

    def visit_Module(self, node):
        self.generic_visit(node)
        return self.drop_leading_docstring(node)


def canonical_form(prompt, completion, entry_point, unique_id):
    # Normalise away docstrings and formatting so two completions that differ
    # only in whitespace or comments cluster together. Unparseable completions
    # get a unique id so they stand alone.
    solution = reconstruct_solution(prompt, completion, entry_point)
    if solution is None:
        return f"<unparseable {unique_id}>"
    try:
        tree = DocstringRemover().visit(ast.parse(solution))
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except SyntaxError:
        return f"<unparseable {unique_id}>"


# ---------- score every completion against the held-out tests ----------

def load_humaneval():
    if not os.path.exists(HUMANEVAL_FILE):
        raw = gzip.decompress(urllib.request.urlopen(HUMANEVAL_URL).read()).decode()
        open(HUMANEVAL_FILE, "w").write(raw)
    return {json.loads(line)["task_id"]: json.loads(line) for line in open(HUMANEVAL_FILE)}


def run_program(program):
    try:
        finished = subprocess.run(["python3", "-c", program],
                                  timeout=EXEC_TIMEOUT, capture_output=True)
        return finished.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def score_and_canonicalise(model, problems, completions):
    passed_cache = f"passed_{model}.pkl"
    canonical_cache = f"canonical_{model}.pkl"
    if os.path.exists(passed_cache) and os.path.exists(canonical_cache):
        return pickle.load(open(passed_cache, "rb")), pickle.load(open(canonical_cache, "rb"))

    keys, programs = [], []
    for task_id, by_variant in completions[model].items():
        problem = problems[task_id]
        for variant in VARIANTS:
            for sample_index, completion in enumerate(by_variant[variant]):
                keys.append((task_id, variant, sample_index))
                programs.append(build_runnable_program(
                    problem["prompt"], completion, problem["entry_point"], problem["test"]))

    print(f"  running {len(programs)} completions for {model} ...")
    with ThreadPoolExecutor(max_workers=24) as pool:
        passed = dict(zip(keys, pool.map(run_program, programs)))

    canonical = {}
    for task_id, variant, sample_index in keys:
        problem = problems[task_id]
        completion = completions[model][task_id][variant][sample_index]
        canonical[(task_id, variant, sample_index)] = canonical_form(
            problem["prompt"], completion, problem["entry_point"],
            f"{task_id}-{variant}-{sample_index}")

    pickle.dump(passed, open(passed_cache, "wb"))
    pickle.dump(canonical, open(canonical_cache, "wb"))
    return passed, canonical

def majority_vote(pool, canonical, passed):
    # Cluster the pool by canonical source, return the pass/fail of the largest
    # cluster's representative. Ties go to the cluster appearing first in the
    # pool, and the representative is that cluster's earliest member.
    clusters = defaultdict(list)
    for key in pool:
        clusters[canonical[key]].append(key)
    winning_cluster = max(clusters.values(),
                          key=lambda members: (len(members), -pool.index(members[0])))
    representative = min(winning_cluster, key=lambda key: pool.index(key))
    return passed[representative]


def agreement_fraction(pool, canonical):
    cluster_sizes = Counter(canonical[key] for key in pool)
    return max(cluster_sizes.values()) / len(pool)


def same_prompt_pool(task_id, budget):
    return [(task_id, "v0_original", sample_index) for sample_index in range(budget)]


def paraphrase_pool(task_id, budget):
    pool = []
    while len(pool) < budget:
        variant = VARIANTS[len(pool) % len(VARIANTS)]
        sample_index = len(pool) // len(VARIANTS)
        pool.append((task_id, variant, sample_index))
    return pool[:budget]


def full_pool(task_id):
    return [(task_id, variant, sample_index)
            for variant in VARIANTS for sample_index in range(SAMPLES_PER_CELL)]

def main():
    problems = load_humaneval()
    completions = json.load(open(COMPLETIONS_FILE))
    logged_metrics = json.load(open(METRICS_FILE)) if os.path.exists(METRICS_FILE) else {}

    results_by_model = {}
    for model in MODELS:
        passed, canonical = score_and_canonicalise(model, problems, completions)
        task_ids = list(completions[model].keys())

        print(f"\n=== {model}: reproduction check vs Task 2.2 metrics ===")
        for variant in VARIANTS:
            recomputed = statistics.mean(
                sum(passed[(task_id, variant, i)] for i in range(SAMPLES_PER_CELL)) / SAMPLES_PER_CELL
                for task_id in task_ids)
            logged = logged_metrics.get(model, {}).get("per_variant_pass1", {}).get(variant)
            note = f"  (logged {logged:.4f})" if logged else ""
            print(f"  {variant:<16} {recomputed:.4f}{note}")

        single_sample = statistics.mean(passed[(task_id, "v0_original", 0)] for task_id in task_ids)
        same_prompt_vote = statistics.mean(
            majority_vote(same_prompt_pool(task_id, 10), canonical, passed) for task_id in task_ids)
        paraphrase_vote = statistics.mean(
            majority_vote(paraphrase_pool(task_id, 10), canonical, passed) for task_id in task_ids)
        pool_of_fifty = statistics.mean(
            majority_vote(full_pool(task_id), canonical, passed) for task_id in task_ids)
        oracle_pass_any = statistics.mean(
            any(passed[(task_id, variant, i)] for variant in VARIANTS for i in range(SAMPLES_PER_CELL))
            for task_id in task_ids)

        diversity_same_prompt = statistics.mean(
            len({canonical[(task_id, "v0_original", i)] for i in range(SAMPLES_PER_CELL)})
            for task_id in task_ids)
        diversity_paraphrase = statistics.mean(
            len({canonical[(task_id, variant, 0)] for variant in VARIANTS})
            for task_id in task_ids)

        routing_curve = []
        for threshold in [0.0, 0.34, 0.67, 1.0, 1.01]:
            accuracies, costs = [], []
            for task_id in task_ids:
                probe = same_prompt_pool(task_id, 3)
                if agreement_fraction(probe, canonical) >= threshold:
                    accuracies.append(majority_vote(probe, canonical, passed))
                    costs.append(3)
                else:
                    accuracies.append(majority_vote(paraphrase_pool(task_id, 10), canonical, passed))
                    costs.append(10)
            routing_curve.append((threshold, statistics.mean(accuracies), statistics.mean(costs)))

        results_by_model[model] = {
            "single": single_sample,
            "same_prompt": same_prompt_vote,
            "paraphrase": paraphrase_vote,
            "pool50": pool_of_fifty,
            "oracle": oracle_pass_any,
            "diversity_same_prompt": diversity_same_prompt,
            "diversity_paraphrase": diversity_paraphrase,
            "routing": routing_curve,
        }

        print(f"\n  single={single_sample:.3f}  same-prompt vote@10={same_prompt_vote:.3f}  "
              f"paraphrase vote@10={paraphrase_vote:.3f}  pool@50={pool_of_fifty:.3f}  "
              f"oracle={oracle_pass_any:.3f}")
        print(f"  diversity: same-prompt={diversity_same_prompt:.2f}  "
              f"paraphrase={diversity_paraphrase:.2f}")
        print("  routing (threshold, accuracy, avg cost):")
        for threshold, accuracy, cost in routing_curve:
            print(f"    tau={threshold:.2f}  acc={accuracy:.3f}  cost={cost:.1f}")

    save_figure(results_by_model)


def save_figure(results_by_model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
   

    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    for axis, model in zip(axes, MODELS):
        result = results_by_model[model]
        frontier = sorted({(cost, accuracy) for _, accuracy, cost in result["routing"]})
        axis.plot([cost for cost, _ in frontier], [accuracy for _, accuracy in frontier],
                  "o-", label="confidence router")
        axis.scatter([1], [result["single"]], marker="s", label="single sample")
        axis.scatter([10], [result["paraphrase"]], marker="^", label="always paraphrase vote")
        axis.scatter([10], [result["same_prompt"]], marker="D", label="always same-prompt vote")
        axis.axhline(result["oracle"], linestyle=":", linewidth=1)
        axis.set_title(model)
        axis.set_xlabel("avg samples per problem (API cost)")
        axis.set_xlim(0, 11)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("HumanEval pass rate")
    axes[0].legend(fontsize=7, loc="lower right")
    figure.tight_layout()
    figure.savefig("cost_accuracy.pdf", bbox_inches="tight")
    print("\nsaved cost_accuracy.pdf")


if __name__ == "__main__":
    main()
