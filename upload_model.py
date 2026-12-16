"""Upload the exported model folder (mbpp-coder-grpo/) to the Hugging Face Hub.

    hf auth login
    python upload_model.py --repo qwen2.5-coder-0.5b-mbpp-grpo
"""
import argparse

from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="qwen2.5-coder-0.5b-mbpp-grpo")
parser.add_argument("--folder", default="mbpp-coder-grpo")
args = parser.parse_args()

hub = HfApi()
target = f"{hub.whoami()['name']}/{args.repo}"
hub.create_repo(target, exist_ok=True)
hub.upload_folder(repo_id=target, folder_path=args.folder)
print(f"done -> https://huggingface.co/{target}")
