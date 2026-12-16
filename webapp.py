"""Gradio web app: describe a function in English, the RL-trained model writes it.

    python webapp.py            -> http://127.0.0.1:7860

Optionally paste `assert` tests: they are executed in a sandboxed subprocess
(same reward function as training) and the pass rate is shown.
"""
import os

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mbpp_reward import extract_code, generate, make_prompt, run_tests

CHECKPOINT = os.getenv("CHECKPOINT") or (
    "mbpp-coder-grpo" if os.path.isdir("mbpp-coder-grpo") else "<hf-user>/qwen2.5-coder-0.5b-mbpp-grpo"
)

_device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT, dtype=torch.float16 if _device == "cuda" else torch.float32
).to(_device)


def solve(description: str, tests: str):
    test_lines = [t.strip() for t in tests.splitlines() if t.strip()]
    hint = test_lines[0] if test_lines else "(no test given)"
    raw = generate(model, tokenizer, [make_prompt(description, hint)], batch_size=1)[0]
    code = extract_code(raw)
    if not test_lines:
        return code, "No tests provided — nothing was executed."
    frac = run_tests(code, test_lines)
    passed = round(frac * len(test_lines))
    badge = "✅" if frac == 1 else ("⚠️" if frac > 0 else "❌")
    return code, f"{badge} {passed}/{len(test_lines)} tests passed (reward = {frac:.2f})"


with gr.Blocks(title="RL Code Writer") as demo:
    gr.Markdown(
        "# 🐍 RL Code Writer\n"
        f"Qwen2.5-Coder-0.5B fine-tuned with **GRPO** on MBPP (reward = fraction of unit tests passed). "
        f"Checkpoint: `{CHECKPOINT}`"
    )
    with gr.Row():
        with gr.Column():
            desc = gr.Textbox(label="What should the function do?", lines=3,
                              placeholder="Write a function to find the largest number in a list.")
            tests = gr.Textbox(label="Unit tests (optional, one assert per line)", lines=4,
                               placeholder="assert max_num([3, 9, 2]) == 9")
            btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            out_code = gr.Code(label="Generated code", language="python")
            out_tests = gr.Markdown()
    gr.Examples(
        examples=[
            ["Write a function to find the largest number in a list.",
             "assert max_num([3, 9, 2]) == 9\nassert max_num([-1, -5]) == -1"],
            ["Write a python function to check whether a string is a palindrome.",
             "assert is_palindrome('racecar') == True\nassert is_palindrome('abc') == False"],
            ["Write a function to compute the n-th Fibonacci number.",
             "assert fibonacci(10) == 55\nassert fibonacci(1) == 1"],
        ],
        inputs=[desc, tests],
    )
    btn.click(solve, [desc, tests], [out_code, out_tests])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo"))
