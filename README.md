# 🐍 RL Code Writer: GRPO on MBPP

> LAB 04 · *Reinforcement Learning for LLMs: Train, Build, Deploy and Share*. **Option 1: Programming**

You describe a function in English; a 0.5B code model, fine-tuned with **reinforcement learning from unit-test feedback**, writes it.

![web app](docs/webapp.jpg)

---

## 1 · Task, data, reward

- **Task**: natural-language description → Python function (e.g. *"Write a function that returns the largest number in a list."*).
- **Dataset**: [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (`full` config), with its **official splits**:

  | split | problems | used for |
  |---|---|---|
  | train | 374 | GRPO training |
  | validation | 90 | choosing hyperparameters |
  | test | 500 | final evaluation, **once** |

- **Prompt**: the task text + the **first** unit test (so the model knows the expected function name/signature).
- **Reward (unchanged from the lab)**: `tests passed / total tests`. The generated code is run in a separate
  `python -I` subprocess with a **5 s** time limit; crashes, syntax errors and timeouts get 0 for the affected tests
  (see `mbpp_reward.py`).
- **Model**: [`Qwen/Qwen2.5-Coder-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) + LoRA (r = 16, all linear layers),
  trained with TRL's `GRPOTrainer` on a single **RTX 2060 (6 GB)**.

## 2 · Experiment log

Each run changes **one** field of the current best setup; it is kept only if the validation mean reward improves.
Fixed for every run: 20 GRPO steps × 4 prompts, 4 completions per prompt, max 256 new tokens, seed 0.

| run | from | change | lr | G | temp | β | val mean reward | val pass@1 | time | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| base | – | no RL | – | – | – | – | 0.419 | 0.378 | – | – |
| E0 | – | reference | 5e-5 | 4 | 0.9 | 0 | **0.456** | **0.400** | 9.9 min | keep ✔ |
| E1 | E0 | lr 5e-5 → 1e-4 | 1e-4 | 4 | 0.9 | 0 | 0.441 | 0.378 | 9.5 min | discard ✘ |

![reward curves](runs/reward_curves.png)

## 3 · Before / after (test set, 500 problems, evaluated once)

| metric | before RL | after RL | Δ |
|---|---|---|---|
| mean reward (fraction of tests passed) | 0.421 | **0.441** | +0.021 |
| pass@1 (all tests pass) | 0.340 | **0.350** | +0.010 |

The gain is real but small. Only 80 prompts (≈ 1/5 of an epoch) were used per run, because of the 6 GB GPU time budget.
The reward curves keep rising at the end of training, so longer runs are the obvious next step.

## 4 · Five test examples (successes and failures)

<details><summary><b>✅ #284</b>: check whether all items of a list are equal to a given string (reward 1.00 → 1.00)</summary>

```python
def check_element(lst, element):
    # Check if all elements in the list are equal to the given element
    return all(x == element for x in lst)
```
</details>

<details><summary><b>✅ #327</b>: check if a triangle is isosceles (reward 1.00 → 1.00)</summary>

```python
def check_isosceles(a, b, c):
    # Check if any two sides are equal
    if a == b or b == c or a == c:
        return True
    else:
        return False
```
</details>

<details><summary><b>✅ #37</b>: sort a mixed list of integers and strings (reward <b>0.00 → 1.00</b>: fixed by RL)</summary>

```python
def sort_mixed_list(mixed_list):
    # Sort the list first by converting all elements to strings and then to integers
    sorted_list = sorted(mixed_list, key=lambda x: (str(x), x))
    return sorted_list
```
</details>

<details><summary><b>❌ #314</b>: max sum with no two adjacent numbers in a 2 × n grid (reward 0.00 → 0.00)</summary>

```python
def max_sum_rectangular_grid(grid, n):
    max_sum = 0
    for i in range(n):
        current_sum = 0
        for j in range(i + 1, n):
            current_sum += grid[i][j]
            max_sum = max(max_sum, current_sum)
    return max_sum
```
Failure: the model does not recognise the dynamic-programming structure of the problem.
</details>

<details><summary><b>⚠️ #340</b>: sum of the three lowest <i>positive</i> numbers (reward 0.67 → 0.67)</summary>

```python
def sum_three_smallest_nums(numbers):
    sorted_numbers = sorted(numbers)
    total_sum = 0
    for num in sorted_numbers[:3]:
        total_sum += num
    return total_sum
```
Partial failure: it forgets to filter out non-positive numbers, so 2 of 3 tests pass.
</details>

## 5 · Demo

- 🎬 Demo video (1 min): [docs/demo.mp4](docs/demo.mp4): three tasks typed in the app, code generated, unit tests run (2/2 passed each)
- 🤗 Model: https://huggingface.co/codev9/qwen2.5-coder-0.5b-mbpp-grpo

## 6 · How to run

```bash
git clone https://github.com/C0D3V9/mbpp-grpo-codegen.git && cd mbpp-grpo-codegen
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt  # GPU: install the CUDA build of torch first
```

**Web app**: loads `mbpp-coder-grpo/` if present, otherwise the Hub checkpoint:

```bash
set CHECKPOINT=codev9/qwen2.5-coder-0.5b-mbpp-grpo   # Linux/macOS: export CHECKPOINT=...
python webapp.py                                        # -> http://127.0.0.1:7860
```

Type a description and, optionally, a few `assert` tests. The app shows the code and how many tests pass.

**Training**: run `rl_mbpp_codegen.ipynb` top to bottom (local GPU, Colab or Kaggle). Each experiment is executed by
`grpo_run.py` in a fresh process. The notebook exports the best model to `mbpp-coder-grpo/`.

**Upload to the Hub**:

```bash
hf auth login
python upload_model.py --repo qwen2.5-coder-0.5b-mbpp-grpo
```

## Repository layout

```
rl_mbpp_codegen.ipynb   executed notebook (splits, baseline, experiments, curves, before/after, examples)
make_notebook.py        generates the notebook
grpo_run.py             one GRPO run (TRL + PEFT LoRA)
mbpp_reward.py          prompt, code extraction, sandboxed unit-test reward, generation
webapp.py               Gradio web app
upload_model.py         push the exported model to the Hugging Face Hub
runs/                   experiment_log.csv, reward_history.csv, reward_curves.png, test_before_after.csv, examples.json
```

Everything runs locally with open-source libraries (TRL, PEFT, Transformers, Gradio). No paid API is used.
