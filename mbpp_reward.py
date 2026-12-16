"""Option 1 (MBPP) — prompt building, code extraction and the unit-test reward.

Reward (as given in the lab, unchanged):
    reward = (# unit tests passed) / (# unit tests)
The generated code runs in a separate Python subprocess with a time limit.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # Hub kernels need triton (not on Windows)

import torch

TIME_LIMIT_S = 5.0

SYSTEM = (
    "You are an expert Python programmer. Write a correct, self-contained Python "
    "function for the task. Reply with a single ```python code block and nothing else."
)


def make_prompt(task: str, first_test: str) -> list[dict]:
    """The first test is shown so the model knows the function name and signature."""
    user = f"{task.strip()}\n\nYour code should pass this test:\n{first_test.strip()}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", re.DOTALL)


def extract_code(text: str) -> str:
    blocks = _FENCE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip()


_RUNNER = r'''
import sys
src = open(sys.argv[1], encoding="utf-8").read()
setup = open(sys.argv[2], encoding="utf-8").read()
tests = open(sys.argv[3], encoding="utf-8").read().split("\n<<<TEST>>>\n")
env = {"__name__": "__candidate__"}
try:
    exec(setup, env)
    exec(src, env)
except BaseException:
    sys.exit(0)
for t in tests:
    try:
        exec(t, env)
        print("PASS", flush=True)
    except BaseException:
        print("FAIL", flush=True)
'''


def run_tests(code: str, tests: list[str], setup: str = "") -> float:
    """Fraction of `tests` passed by `code`, executed in a subprocess with a time limit."""
    if not tests:
        return 0.0
    with tempfile.TemporaryDirectory() as d:
        paths = {}
        for name, content in (
            ("runner.py", _RUNNER),
            ("cand.py", code),
            ("setup.py", setup or ""),
            ("tests.txt", "\n<<<TEST>>>\n".join(tests)),
        ):
            paths[name] = os.path.join(d, name)
            with open(paths[name], "w", encoding="utf-8") as f:
                f.write(content)
        cmd = [sys.executable, "-I", paths["runner.py"], paths["cand.py"], paths["setup.py"], paths["tests.txt"]]
        try:
            proc = subprocess.run(
                cmd, cwd=d, capture_output=True, text=True, timeout=TIME_LIMIT_S,
                stdin=subprocess.DEVNULL,
            )
            out = proc.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    passed = sum(1 for line in out.splitlines() if line.strip() == "PASS")
    return passed / len(tests)


_POOL = ThreadPoolExecutor(max_workers=8)


def _text(c) -> str:
    return c[0]["content"] if isinstance(c, list) else c


def unit_test_reward(completions, test_list, test_setup_code, **kwargs) -> list[float]:
    """GRPO reward function: fraction of unit tests passed for each completion."""
    jobs = [
        _POOL.submit(run_tests, extract_code(_text(c)), list(tests), setup or "")
        for c, tests, setup in zip(completions, test_list, test_setup_code)
    ]
    return [j.result() for j in jobs]


@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size=16, max_new_tokens=256):
    """Greedy generation for evaluation and the web app."""
    tokenizer.padding_side = "left"
    model.eval()
    results = []
    for i in range(0, len(prompts), batch_size):
        texts = [
            tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts[i : i + batch_size]
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        results += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return results
