import hashlib
from itertools import batched
import json
from pathlib import Path

import torch

from retrieval.io import write_json

MODEL = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
LANGUAGES = {"en": "eng_Latn", "vi": "vie_Latn", "fr": "fra_Latn", "zh": "zho_Hans"}
INPUT_LENGTH = 192
MAX_NEW_TOKENS = 128
BEAMS = 4


class NllbTranslator:
    def __init__(self, device: torch.device, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizers = {}

    def metadata(self, source: str, target: str) -> dict:
        import transformers

        return {
            "model": MODEL,
            "revision": REVISION,
            "source_language": source,
            "query_language": target,
            "source_code": LANGUAGES[source],
            "target_code": LANGUAGES[target],
            "dtype": str(self.dtype),
            "transformers_version": transformers.__version__,
            "input_length": INPUT_LENGTH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_beams": BEAMS,
            "do_sample": False,
        }

    def prepare(self, source: str) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if source not in self.tokenizers:
            self.tokenizers[source] = AutoTokenizer.from_pretrained(
                MODEL, revision=REVISION, src_lang=LANGUAGES[source],
            )
        if self.model is None:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL, revision=REVISION, dtype=self.dtype,
            ).to(self.device).eval()

    @torch.inference_mode()
    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        self.prepare(source)
        tokenizer = self.tokenizers[source]
        inputs = tokenizer(
            texts, padding=True, truncation=True, max_length=INPUT_LENGTH, return_tensors="pt",
        ).to(self.device)
        outputs = self.model.generate(
            **inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(LANGUAGES[target]),
            num_beams=BEAMS, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        )
        translated = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        if any(not text.strip() for text in translated):
            raise ValueError(f"NLLB returned an empty translation for {source}-{target}")
        return translated

    def cached_queries(
        self, queries: dict[str, str], source: str, target: str, cache_dir: Path, batch_size: int,
    ) -> tuple[dict[str, str], dict | None]:
        if source == target:
            return queries, None
        metadata = self.metadata(source, target)
        cache_settings = {**metadata, "batch_size": batch_size, "device_type": self.device.type}
        contents = json.dumps([cache_settings, list(queries.items())], sort_keys=True).encode()
        digest = hashlib.sha256(contents).hexdigest()[:16]
        path = cache_dir / "translations" / f"nllb-{source}-{target}-{digest}.json"
        if path.is_file():
            translated = json.loads(path.read_text(encoding="utf-8"))
            return {qid: translated[qid] for qid in queries}, metadata

        print(f"Translating {len(queries)} queries with NLLB from {source} to {target}", flush=True)
        translated = {}
        for items in batched(queries.items(), batch_size):
            ids, texts = zip(*items, strict=True)
            translated.update(zip(ids, self.translate(list(texts), source, target), strict=True))
        write_json(path, translated)
        return translated, metadata
