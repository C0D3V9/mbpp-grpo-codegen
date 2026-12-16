"""Generates rl_mbpp_codegen.ipynb. Execute it afterwards with nbconvert / Jupyter."""
import nbformat as nbf

cells = []


def M(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def P(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))


M("""
# LAB 04 · Option 1 — Programming: teaching a small LLM to write Python with RL

| | |
|---|---|
| **Task** | Natural-language description → Python function |
| **Dataset** | MBPP (*Mostly Basic Python Problems*), official splits |
| **Policy model** | `Qwen/Qwen2.5-Coder-0.5B-Instruct` + LoRA |
| **RL algorithm** | GRPO (Group Relative Policy Optimization) — `trl` |
| **Reward** | fraction of unit tests passed (code executed in a subprocess, 5 s time limit) — *unchanged* |

Model selection is done on the **validation** split only. The **test** split is used exactly once at the end.
""")

P("""
import dataclasses, gc, json, os, random, subprocess, sys, time
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from mbpp_reward import make_prompt, extract_code, run_tests, unit_test_reward, generate

SEED = 0
MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
WORKDIR = "runs"
os.makedirs(WORKDIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(f"CUDA device: {torch.cuda.get_device_name(0)}  ({torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB)")
""")

M("## Step 1 · Dataset and splits")
P("""
mbpp = load_dataset("google-research-datasets/mbpp", "full")
# MBPP ships with official splits; we use train for RL, validation for hyper-parameter search, test once.
train_set, val_set, test_set = mbpp["train"], mbpp["validation"], mbpp["test"]
print(pd.DataFrame({"split": ["train", "validation", "test"],
                    "problems": [len(train_set), len(val_set), len(test_set)]}).to_string(index=False))
ex = train_set[0]
print("\\nExample problem:", ex["text"])
print("Tests:", *ex["test_list"], sep="\\n  ")
""")

P("""
def add_prompt(row):
    return {"prompt": make_prompt(row["text"], row["test_list"][0])}

rl_train = train_set.map(add_prompt)
print(rl_train[0]["prompt"][1]["content"])

# sanity check of the reward with the reference solution (should be 1.0) and a wrong one (0.0)
print("reference solution reward:", run_tests(ex["code"], ex["test_list"], ex["test_setup_code"]))
print("wrong solution reward    :", run_tests("x = 1", ex["test_list"]))
print("infinite loop reward     :", run_tests("while True: pass", ex["test_list"]))
""")

M("## Step 2 · Evaluation = mean reward over a split (and strict pass@1)")
P("""
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def policy(adapter_path=None):
    net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")
    return PeftModel.from_pretrained(net, adapter_path).merge_and_unload() if adapter_path else net

def score(net, split):
    prompts = [make_prompt(r["text"], r["test_list"][0]) for r in split]
    raw = generate(net, tok, prompts)
    rewards = unit_test_reward(raw, split["test_list"], split["test_setup_code"])
    return {"mean_reward": float(np.mean(rewards)),
            "pass@1": float(np.mean([r == 1.0 for r in rewards]))}, raw, rewards

def flush():
    gc.collect(); torch.cuda.empty_cache()
""")

P("""
net = policy()
before_val, _, _ = score(net, val_set)
del net; flush()
print("Base model — validation:", before_val)
""")

M("""
## Step 3 · Hyper-parameter search, one change at a time

`Setup` holds every knob. Run **E0** is the reference. Each next run copies the *current best* setup and
modifies **a single field**. A change is kept only if it raises the validation mean reward.
""")
P("""
@dataclass(frozen=True)
class Setup:
    lr: float = 5e-5
    group_size: int = 4          # completions sampled per prompt (GRPO "G")
    temperature: float = 0.9
    kl_beta: float = 0.0
    lora_rank: int = 16
    steps: int = 20              # 20 steps x 4 prompts = 80 prompts (short budget, 6 GB GPU)

SEARCH = [
    ("E0", None, None),
    ("E1", "lr", 1e-4),
]

def run_grpo(tag: str, s: Setup):
    # Training happens in a child process (grpo_run.py) so every run starts with an empty GPU.
    proc = subprocess.run([sys.executable, "grpo_run.py", tag, json.dumps(dataclasses.asdict(s))],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-3000:])
    meta = json.load(open(os.path.join(WORKDIR, tag, "meta.json")))
    history = pd.read_csv(os.path.join(WORKDIR, tag, "history.csv"))
    return os.path.join(WORKDIR, tag, "lora"), history, meta["minutes"]
""")

P("""
records, histories = [], {}
champion = None   # (tag, setup, val_reward, adapter_path)

for tag, field, value in SEARCH:
    setup = Setup() if champion is None else replace(champion[1], **{field: value})
    adapter, history, mins = run_grpo(tag, setup)
    net = policy(adapter); val_metrics, _, _ = score(net, val_set); del net; flush()
    histories[tag] = history
    better = champion is None or val_metrics["mean_reward"] > champion[2]
    records.append({
        "run": tag,
        "derived_from": "—" if champion is None else champion[0],
        "changed": "reference" if field is None else f"{field}: {getattr(champion[1], field)} → {value}",
        **dataclasses.asdict(setup),
        "val_mean_reward": round(val_metrics["mean_reward"], 4),
        "val_pass@1": round(val_metrics["pass@1"], 4),
        "minutes": round(mins, 1),
        "decision": "keep ✔" if better else "discard ✘",
    })
    if better:
        champion = (tag, setup, val_metrics["mean_reward"], adapter)
    print(records[-1])
    pd.DataFrame(records).to_csv(os.path.join(WORKDIR, "experiment_log.csv"), index=False)
    pd.concat({k: v for k, v in histories.items()}).to_csv(os.path.join(WORKDIR, "reward_history.csv"))
""")

M("### Experiment log")
P("""
exp_log = pd.DataFrame(records)
print(f"Reference point — base model, validation mean reward = {before_val['mean_reward']:.4f}, pass@1 = {before_val['pass@1']:.4f}")
exp_log
""")

M("### Reward curves")
P("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for tag, h in histories.items():
    axes[0].plot(h["step"], h["reward"], alpha=.35)
    axes[0].plot(h["step"], h["reward"].ewm(span=6).mean(), label=tag, color=axes[0].lines[-1].get_color())
axes[0].set(title="Training reward (raw + EMA)", xlabel="step", ylabel="fraction of tests passed")
axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].bar(["base"] + exp_log["run"].tolist(), [before_val["mean_reward"]] + exp_log["val_mean_reward"].tolist(),
            color=["#999"] + ["#2a9d8f" if d.startswith("keep") else "#e76f51" for d in exp_log["decision"]])
axes[1].set(title="Validation mean reward per run", ylabel="mean reward"); axes[1].grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(WORKDIR, "reward_curves.png"), dpi=150); plt.show()
""")

M("## Step 4 · Final model and the one-time test evaluation")
P("""
best_tag, best_setup, _, best_adapter = champion
print("Selected run:", best_tag, best_setup)
EXPORT = "mbpp-coder-grpo"
model_after = policy(best_adapter)
model_after.save_pretrained(EXPORT); tok.save_pretrained(EXPORT)

model_before = policy()
test_before, raw_before, rew_before = score(model_before, test_set)
del model_before; flush()
test_after, raw_after, rew_after = score(model_after, test_set)

table = pd.DataFrame({
    "metric": ["mean reward (fraction of tests passed)", "pass@1 (all tests pass)"],
    "before RL": [test_before["mean_reward"], test_before["pass@1"]],
    "after RL": [test_after["mean_reward"], test_after["pass@1"]],
}).round(4)
table["Δ"] = (table["after RL"] - table["before RL"]).round(4)
table.to_csv(os.path.join(WORKDIR, "test_before_after.csv"), index=False)
table
""")

M("## Step 5 · Five examples (successes and failures)")
P("""
ok = [i for i, r in enumerate(rew_after) if r == 1.0]
ko = [i for i, r in enumerate(rew_after) if r < 1.0]
pick = random.Random(SEED).sample(ok, 3) + random.Random(SEED).sample(ko, 2)
showcase = []
for i in pick:
    showcase.append({"task_id": test_set[i]["task_id"], "task": test_set[i]["text"],
                     "reward_before": rew_before[i], "reward_after": rew_after[i],
                     "generated_code": extract_code(raw_after[i])})
    print("=" * 90)
    print(f"[task {test_set[i]['task_id']}] {test_set[i]['text']}")
    print(f"reward before RL = {rew_before[i]:.2f} | after RL = {rew_after[i]:.2f}")
    print(extract_code(raw_after[i]))
json.dump(showcase, open(os.path.join(WORKDIR, "examples.json"), "w"), indent=2)
""")

M("## Step 6 · Upload to the Hugging Face Hub")
P("""
from huggingface_hub import HfApi, get_token
if get_token():
    repo = f"{HfApi().whoami()['name']}/qwen2.5-coder-0.5b-mbpp-grpo"
    model_after.push_to_hub(repo); tok.push_to_hub(repo)
    print("Uploaded:", "https://huggingface.co/" + repo)
else:
    print("Not logged in to the Hub — run `hf auth login` then `python upload_model.py`.")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "rl_mbpp_codegen.ipynb")
print("notebook generated")
