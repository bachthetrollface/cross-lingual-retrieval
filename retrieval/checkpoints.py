import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import validate_repo_id

CHECKPOINT_CONFIG = "retrieval_config.json"


def resolve_checkpoint(reference: str | Path, revision: str | None = None) -> tuple[str, str | None, dict]:
    location = str(reference)
    path = Path(location).expanduser()
    if not location.startswith("hf://") and path.is_dir():
        if revision is not None:
            raise ValueError("A checkpoint revision requires a Hugging Face model ID")
        config = path / CHECKPOINT_CONFIG
        settings = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        return str(path.resolve()), None, settings

    if not location.startswith("hf://") and (
        isinstance(reference, Path) or path.exists() or location.startswith((".", "~", "/"))
        or location.count("/") > 1
    ):
        raise FileNotFoundError(f"Expected a model checkpoint directory at {path}")

    repo_id = location.removeprefix("hf://")
    validate_repo_id(repo_id)
    # Hub cache snapshots name their directories after the resolved commit.
    model_config = Path(hf_hub_download(repo_id, "config.json", revision=revision))
    commit = model_config.parent.name
    try:
        config_path = hf_hub_download(repo_id, CHECKPOINT_CONFIG, revision=commit)
    except EntryNotFoundError:
        return repo_id, commit, {}
    return repo_id, commit, json.loads(Path(config_path).read_text(encoding="utf-8"))
