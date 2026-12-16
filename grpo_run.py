"""Single GRPO experiment for MBPP, launched by the notebook in a fresh process
(guarantees the GPU is empty before each run).

usage: python grpo_run.py <tag> '<json setup>'
output: runs/<tag>/lora/ and runs/<tag>/history.csv, runs/<tag>/meta.json
"""
import json
import os
import sys
import time

import mbpp_reward  # noqa: F401  (sets USE_HUB_KERNELS before transformers loads)
from mbpp_reward import make_prompt, unit_test_reward

import pandas as pd
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
tag, s = sys.argv[1], json.loads(sys.argv[2])
workdir = os.path.join("runs", tag)

rl_train = load_dataset("google-research-datasets/mbpp", "full", split="train").map(
    lambda r: {"prompt": make_prompt(r["text"], r["test_list"][0])}
)
tok = AutoTokenizer.from_pretrained(MODEL_ID)

cfg = GRPOConfig(
    output_dir=workdir,
    learning_rate=s["lr"],
    num_generations=s["group_size"],
    per_device_train_batch_size=s["group_size"],
    gradient_accumulation_steps=4,  # 4 prompts per optimizer update
    temperature=s["temperature"],
    beta=s["kl_beta"],
    max_completion_length=256,
    max_steps=s["steps"],
    logging_steps=2,
    warmup_steps=3,
    fp16=True,
    gradient_checkpointing=True,
    save_strategy="no",
    report_to="none",
    seed=0,
    disable_tqdm=True,
)
lora = LoraConfig(r=s["lora_rank"], lora_alpha=2 * s["lora_rank"], lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")
trainer = GRPOTrainer(
    model=AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32),
    reward_funcs=unit_test_reward, args=cfg, train_dataset=rl_train,
    processing_class=tok, peft_config=lora,
)
start = time.time()
trainer.train()
trainer.model.save_pretrained(os.path.join(workdir, "lora"))
pd.DataFrame([h for h in trainer.state.log_history if "reward" in h])[["step", "reward"]].to_csv(
    os.path.join(workdir, "history.csv"), index=False)
json.dump({"setup": s, "minutes": (time.time() - start) / 60}, open(os.path.join(workdir, "meta.json"), "w"))
print(f"finished {tag}")
