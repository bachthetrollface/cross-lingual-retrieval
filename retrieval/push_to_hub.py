import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import validate_repo_id

from .checkpoints import CHECKPOINT_CONFIG

WEIGHT_FILES = ("model*.safetensors", "pytorch_model*.bin")
CHECKPOINT_FILES = [
    *WEIGHT_FILES, CHECKPOINT_CONFIG,
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "config.json", "generation_config.json", "README.md", "validation.json",
    "config_sentence_transformers.json", "sentence_bert_config.json", "modules.json",
    "*_Pooling/config.json", "*_Normalize/config.json",
    "tokenizer.json", "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json",
    "vocab.*", "merges.txt", "*.model", "chat_template.jinja",
]


def push_checkpoint(checkpoint: Path, repo_id: str, *, public: bool = False) -> str:
    validate_repo_id(repo_id)
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if not (checkpoint / "config.json").is_file() or not any(
        path.is_file() for pattern in WEIGHT_FILES for path in checkpoint.glob(pattern)
    ):
        raise ValueError(f"Expected a model checkpoint with config.json and weights at {checkpoint}")

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise ValueError("Set HF_TOKEN to a token with write access to the model repo")

    api = HfApi(token=token)
    repo = api.create_repo(repo_id, repo_type="model", private=not public, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo.repo_id,
        folder_path=checkpoint,
        repo_type="model",
        allow_patterns=CHECKPOINT_FILES,
        commit_message="Upload trained retrieval checkpoint",
    )
    return commit.commit_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a trained retrieval checkpoint to the Hugging Face Hub")
    parser.add_argument("checkpoint", type=Path, help="Checkpoint folder, for example runs/me5-small/best")
    parser.add_argument("repo_id", help="Target model repo, for example username/vi-en-me5-small")
    parser.add_argument("--public", action="store_true", help="Create a public repo if it does not already exist")
    args = parser.parse_args()
    try:
        commit_url = push_checkpoint(args.checkpoint, args.repo_id, public=args.public)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(commit_url)


if __name__ == "__main__":
    main()
