from collections.abc import Iterable
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.sentence_transformer.modules import Pooling
from sentence_transformers.util import batch_to_device
from torch import nn

from .checkpoints import CHECKPOINT_CONFIG, resolve_checkpoint
from .io import write_json

QUERY_LENGTH = 64
DOC_LENGTH = 160
QWEN_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "


@dataclass(frozen=True)
class ModelSpec:
    hub_id: str
    revision: str
    pooling: str = "mean"
    query_prefix: str = ""
    doc_prefix: str = ""
    learning_rate: float = 2e-5
    checkpoint_gradients: bool = False


MODELS = {
    "me5-small": ModelSpec(
        "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        query_prefix="query: ", doc_prefix="passage: ",
    ),
    "me5-base": ModelSpec(
        "intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a",
        query_prefix="query: ", doc_prefix="passage: ",
    ),
    "me5-large": ModelSpec(
        "intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        query_prefix="query: ", doc_prefix="passage: ",
        learning_rate=1e-5, checkpoint_gradients=True,
    ),
    "bge-m3": ModelSpec(
        "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181",
        pooling="cls", learning_rate=1e-5, checkpoint_gradients=True,
    ),
    "xlm-roberta": ModelSpec("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "xlm-roberta-large": ModelSpec(
        "FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389",
        learning_rate=1e-5, checkpoint_gradients=True,
    ),
    "mbert": ModelSpec("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    "mminilmv2-l6": ModelSpec(
        "nreimers/mMiniLMv2-L6-H384-distilled-from-XLMR-Large", "160deb78aca30f63754e512a93337ce8013a32ca",
    ),
    "mminilmv2-l12": ModelSpec(
        "nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large", "d828558d1a570cbbb5e62a8dbf85c8f18bf7982a",
    ),
    "qwen3-0.6b": ModelSpec(
        "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        pooling="lasttoken", query_prefix=QWEN_PROMPT,
    ),
}
TRAINABLE_MODELS = tuple(name for name in MODELS if name != "qwen3-0.6b")


class DenseEncoder(nn.Module):
    def __init__(
        self,
        name: str,
        checkpoint: str | Path | None = None,
        *,
        checkpoint_revision: str | None = None,
        query_length: int | None = None,
        doc_length: int | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.name = name
        self.spec = MODELS[name]
        if checkpoint is None:
            if checkpoint_revision is not None:
                raise ValueError("--checkpoint-revision requires --checkpoint")
            self.source, self.revision = self.spec.hub_id, self.spec.revision
            settings = {}
        else:
            self.source, self.revision, settings = resolve_checkpoint(checkpoint, checkpoint_revision)
            if settings and settings["model"] != name:
                raise ValueError(f"{checkpoint} belongs to {settings['model']}, requested {name}")

        self.query_length = query_length if query_length is not None else settings.get("query_length", QUERY_LENGTH)
        self.doc_length = doc_length if doc_length is not None else settings.get("doc_length", DOC_LENGTH)
        if min(self.query_length, self.doc_length) < 1:
            raise ValueError("Token limits must be positive")

        model_kwargs = {"revision": self.revision, "dtype": dtype, "attn_implementation": "sdpa"}
        processor_kwargs = {"revision": self.revision}
        if self.spec.pooling == "lasttoken":
            processor_kwargs["padding_side"] = "left"
        else:
            model_kwargs["add_pooling_layer"] = False
        transformer = Transformer(
            self.source, model_kwargs=model_kwargs, config_kwargs={"revision": self.revision},
            processor_kwargs=processor_kwargs, max_seq_length=max(self.query_length, self.doc_length),
            query_length=self.query_length, document_length=self.doc_length,
        )
        self.embedder = SentenceTransformer(
            modules=[transformer, Pooling(transformer.get_embedding_dimension(), self.spec.pooling), Normalize()],
            device="cpu", prompts={"query": self.spec.query_prefix, "document": self.spec.doc_prefix},
            similarity_fn_name="dot",
        )

    def tokenize(self, texts: Iterable[str], *, query: bool, device: torch.device):
        prefix = self.spec.query_prefix if query else self.spec.doc_prefix
        task = "query" if query else "document"
        return batch_to_device(self.embedder.preprocess(list(texts), prompt=prefix, task=task), device)

    def _encode(self, tokens) -> torch.Tensor:
        return self.embedder(tokens)["sentence_embedding"].float()

    def forward(self, tokens, documents=None):
        vectors = self._encode(tokens)
        if documents is not None:
            return vectors, self._encode(documents)
        return vectors

    def save(self, path: Path) -> None:
        self.embedder.save(str(path), create_model_card=False)
        write_json(path / CHECKPOINT_CONFIG, {
            "model": self.name,
            "query_length": self.query_length,
            "doc_length": self.doc_length,
            "base_model": self.spec.hub_id,
            "base_revision": self.spec.revision,
            "pooling": self.spec.pooling,
            "query_prefix": self.spec.query_prefix,
            "doc_prefix": self.spec.doc_prefix,
        })


@torch.inference_mode()
def encode(
    encoder: DenseEncoder,
    texts: Iterable[str],
    *,
    query: bool,
    batch_size: int,
    device: torch.device,
    output_device: torch.device | str = "cpu",
    amp: bool = False,
) -> torch.Tensor:
    vectors = []
    for batch in batched(texts, batch_size):
        tokens = encoder.tokenize(batch, query=query, device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            vectors.append(encoder(tokens).to(output_device))
    return torch.cat(vectors)


def inference_options(device_arg: str | None) -> tuple[torch.device, torch.dtype]:
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    return device, torch.float16 if device.type == "cuda" else torch.float32
