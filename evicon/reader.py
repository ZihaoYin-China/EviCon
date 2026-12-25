"""Frozen retriever and VLM reader wrappers with prefix-caching support."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from .cache import (
    PrefixCacheStore,
    canonical_json,
    compute_prefix_cache_key,
    sha256_file,
    sha256_text,
)
from .prompts import VISRAG_QUERY_PREFIX, build_visual_rag_prompt


@dataclass(frozen=True)
class ReaderConfig:
    """Decoding and image-preprocessing settings for the frozen VLM reader."""

    model_name: str = "EVisRAG-7B"
    backend: str = "vllm"
    dtype: str = "bfloat16"
    temperature: float = 0.0
    repetition_penalty: float = 1.05
    max_tokens: int = 1024
    max_model_len: int = 12288
    min_pixels: int = 4 * 28 * 28
    max_pixels: int = 3072 * 28 * 28
    enable_prefix_caching: bool = True
    max_num_seqs: int = 16
    limit_images: int = 20
    seed: int = 42
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.88


class CallableReader:
    """CPU reader wrapper backed by a callable or lookup table."""

    def __init__(self, fn: Callable[[str, tuple[int, ...]], Mapping[str, Any]]) -> None:
        self._fn = fn

    def generate_prefix(self, qid: str, query: str, page_indices: Sequence[int], page_paths: Sequence[str]) -> dict[str, Any]:
        del query, page_paths
        rec = dict(self._fn(qid, tuple(page_indices)))
        rec.setdefault("status", "success")
        rec.setdefault("raw_output", "")
        rec.setdefault("visual_tokens", None)
        rec.setdefault("completion_tokens", None)
        rec.setdefault("prompt_tokens", None)
        rec.setdefault("batch_size", 1)
        rec.setdefault("generation_wall_ms", 0.0)
        return rec


class VisRAGRetriever:
    """Frozen VisRAG-Ret dense encoder producing unit query/page embeddings."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch_dtype = getattr(torch, dtype)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True, local_files_only=local_files_only
        )
        self.model = (
            AutoModel.from_pretrained(
                str(model_path),
                trust_remote_code=True,
                local_files_only=local_files_only,
                attn_implementation="sdpa",
                torch_dtype=torch_dtype,
            )
            .eval()
            .to(device)
        )

    def _encode_batch(self, texts: Sequence[str], images: Sequence[Image.Image | None]) -> np.ndarray:
        import torch

        # Attention-masked mean pooling followed by L2 normalization matches VisRAG-Ret.
        def _weighted_mean_pooling(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            mask_f = mask.unsqueeze(-1).expand(hidden.size()).float()
            lengths = mask_f.sum(dim=1)
            return (hidden * mask_f).sum(dim=1) / lengths.clamp(min=1e-9)

        inputs = self.tokenizer(
            list(texts),
            images=list(images) if any(im is not None for im in images) else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
            pooled = _weighted_mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        return normed.cpu().numpy().astype(np.float32)

    def encode_queries(self, queries: Sequence[str], *, batch_size: int = 8) -> np.ndarray:
        chunks = []
        for start in range(0, len(queries), batch_size):
            batch = [VISRAG_QUERY_PREFIX + q for q in queries[start : start + batch_size]]
            chunks.append(self._encode_batch(batch, [None] * len(batch)))
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)

    def encode_pages(self, image_paths: Sequence[str | Path], *, batch_size: int = 4) -> np.ndarray:
        chunks = []
        for start in range(0, len(image_paths), batch_size):
            imgs = []
            for p in image_paths[start : start + batch_size]:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            chunks.append(self._encode_batch([""] * len(imgs), imgs))
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)


class FrozenVLMReader:
    """Frozen VLM reader supporting vLLM (prefix caching) and Transformers backends."""

    def __init__(
        self,
        model_path: str | Path,
        cfg: ReaderConfig | None = None,
        *,
        cache: PrefixCacheStore | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_path = str(model_path)
        self.cfg = cfg or ReaderConfig()
        self.cache = cache
        self.local_files_only = local_files_only
        self._engine: Any = None
        self._processor: Any = None
        self._sampling: Any = None
        self._model: Any = None
        self._image_token_id: int | None = None

        self.preprocess_hash = sha256_text(
            canonical_json({"min_pixels": self.cfg.min_pixels, "max_pixels": self.cfg.max_pixels})
        )
        self.decode_hash = sha256_text(
            canonical_json(
                {
                    "backend": self.cfg.backend,
                    "dtype": self.cfg.dtype,
                    "temperature": self.cfg.temperature,
                    "repetition_penalty": self.cfg.repetition_penalty,
                    "max_tokens": self.cfg.max_tokens,
                    "max_model_len": self.cfg.max_model_len,
                    "enable_prefix_caching": self.cfg.enable_prefix_caching,
                    "seed": self.cfg.seed,
                }
            )
        )

    def _ensure_loaded(self) -> None:
        if self._engine is not None or self._model is not None:
            return
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_path, local_files_only=self.local_files_only, padding_side="left"
        )
        if self.cfg.backend == "vllm":
            from vllm import LLM, SamplingParams
            from transformers import AutoConfig

            auto_cfg = AutoConfig.from_pretrained(self.model_path, local_files_only=self.local_files_only)
            self._image_token_id = getattr(auto_cfg, "image_token_id", None)
            self._engine = LLM(
                model=self.model_path,
                tensor_parallel_size=self.cfg.tensor_parallel_size,
                dtype=self.cfg.dtype,
                gpu_memory_utilization=self.cfg.gpu_memory_utilization,
                max_model_len=self.cfg.max_model_len,
                limit_mm_per_prompt={"image": self.cfg.limit_images, "video": 0},
                mm_processor_kwargs={
                    "min_pixels": self.cfg.min_pixels,
                    "max_pixels": self.cfg.max_pixels,
                },
                enable_prefix_caching=self.cfg.enable_prefix_caching,
                max_num_seqs=self.cfg.max_num_seqs,
                generation_config="vllm",
                seed=self.cfg.seed,
                disable_log_stats=True,
            )
            self._sampling = SamplingParams(
                temperature=self.cfg.temperature,
                repetition_penalty=self.cfg.repetition_penalty,
                max_tokens=self.cfg.max_tokens,
                seed=self.cfg.seed,
            )
        elif self.cfg.backend == "transformers":
            import torch
            from transformers import AutoModelForImageTextToText

            torch_dtype = getattr(torch, self.cfg.dtype)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch_dtype,
                device_map="auto",
                local_files_only=self.local_files_only,
            ).eval()
        else:
            raise ValueError(f"Unsupported reader backend: {self.cfg.backend!r}")

    def _build_messages_and_prompt(self, query: str, page_paths: Sequence[str | Path]) -> tuple[list[dict[str, Any]], str]:
        self._ensure_loaded()
        text = build_visual_rag_prompt(query)
        images = [
            {
                "type": "image",
                "image": str(p),
                "min_pixels": self.cfg.min_pixels,
                "max_pixels": self.cfg.max_pixels,
            }
            for p in page_paths
        ]
        messages = [{"role": "user", "content": [{"type": "text", "text": text}, *images]}]
        prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return messages, prompt

    def cache_key_for(self, query: str, prompt: str, page_hashes: Sequence[str]) -> str:
        return compute_prefix_cache_key(
            model_id=self.cfg.model_name,
            prompt_sha256=sha256_text(prompt),
            question_hash=sha256_text(query),
            ordered_page_hashes=page_hashes,
            preprocess_hash=self.preprocess_hash,
            decode_hash=self.decode_hash,
            seed=self.cfg.seed,
        )

    def generate_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Execute a batch of ordered prefix requests, writing hits to self.cache."""
        self._ensure_loaded()
        from qwen_vl_utils import process_vision_info

        prepared = []
        for req in requests:
            paths = list(req["page_paths"])
            hashes = list(req.get("page_hashes") or [sha256_file(p) for p in paths])
            messages, prompt = self._build_messages_and_prompt(req["query"], paths)
            key = self.cache_key_for(req["query"], prompt, hashes)
            prepared.append((req, paths, hashes, messages, prompt, key))

        cached = (
            self.cache.get_many(item[5] for item in prepared)
            if (use_cache and self.cache is not None)
            else {}
        )
        # Dispatch only cache misses to the VLM backend and persist new responses.
        todo = [item for item in prepared if item[5] not in cached]

        new_records: dict[str, dict[str, Any]] = {}
        if todo:
            if self.cfg.backend == "vllm":
                inputs = []
                for _req, paths, _hashes, messages, prompt, _key in todo:
                    pil_images = []
                    for entry, p in zip(messages[0]["content"][1:], paths):
                        with Image.open(p) as im:
                            pil_images.append({**entry, "image": im.convert("RGB")})
                    vision, _ = process_vision_info(
                        [{"role": "user", "content": [messages[0]["content"][0], *pil_images]}]
                    )
                    inputs.append({"prompt": prompt, "multi_modal_data": {"image": vision}})
                t0 = time.perf_counter()
                outputs = self._engine.generate(inputs, sampling_params=self._sampling, use_tqdm=False)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                for (req, _paths, hashes, _messages, prompt, key), out in zip(todo, outputs):
                    comp = out.outputs[0]
                    ptoks = list(out.prompt_token_ids)
                    vtoks = (
                        ptoks.count(self._image_token_id)
                        if self._image_token_id is not None
                        else None
                    )
                    new_records[key] = {
                        "cache_key": key,
                        "model_id": self.cfg.model_name,
                        "prompt_sha256": sha256_text(prompt),
                        "question_hash": sha256_text(req["query"]),
                        "ordered_page_hashes": hashes,
                        "preprocess_hash": self.preprocess_hash,
                        "decode_hash": self.decode_hash,
                        "seed": self.cfg.seed,
                        "raw_output": comp.text,
                        "visual_tokens": vtoks,
                        "prompt_tokens": len(ptoks),
                        "completion_tokens": len(comp.token_ids),
                        "batch_size": len(todo),
                        "generation_wall_ms": wall_ms,
                        "finish_reason": comp.finish_reason,
                        "status": "success" if out.finished else "incomplete",
                    }
            else:
                import torch

                for req, paths, hashes, messages, prompt, key in todo:
                    pil_images = []
                    for entry, p in zip(messages[0]["content"][1:], paths):
                        with Image.open(p) as im:
                            pil_images.append({**entry, "image": im.convert("RGB")})
                    vision, _ = process_vision_info(
                        [{"role": "user", "content": [messages[0]["content"][0], *pil_images]}]
                    )
                    model_inputs = self._processor(
                        text=[prompt], images=vision, padding=True, return_tensors="pt"
                    ).to(self._model.device)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        gen_ids = self._model.generate(
                            **model_inputs,
                            max_new_tokens=self.cfg.max_tokens,
                            do_sample=False,
                            repetition_penalty=self.cfg.repetition_penalty,
                        )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    in_len = model_inputs["input_ids"].shape[1]
                    comp_ids = gen_ids[0, in_len:]
                    text_out = self._processor.decode(comp_ids, skip_special_tokens=True)
                    new_records[key] = {
                        "cache_key": key,
                        "model_id": self.cfg.model_name,
                        "prompt_sha256": sha256_text(prompt),
                        "question_hash": sha256_text(req["query"]),
                        "ordered_page_hashes": hashes,
                        "preprocess_hash": self.preprocess_hash,
                        "decode_hash": self.decode_hash,
                        "seed": self.cfg.seed,
                        "raw_output": text_out,
                        "visual_tokens": None,
                        "prompt_tokens": int(in_len),
                        "completion_tokens": int(comp_ids.shape[0]),
                        "batch_size": 1,
                        "generation_wall_ms": wall_ms,
                        "finish_reason": "stop",
                        "status": "success",
                    }
            if self.cache is not None and not self.cache.read_only:
                self.cache.put_many(list(new_records.values()))

        return [cached.get(item[5]) or new_records[item[5]] for item in prepared]

    def generate_prefix(
        self,
        qid: str,
        query: str,
        page_indices: Sequence[int],
        page_paths: Sequence[str],
        page_hashes: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        del page_indices
        req: dict[str, Any] = {"qid": qid, "query": query, "page_paths": list(page_paths)}
        if page_hashes is not None:
            req["page_hashes"] = list(page_hashes)
        return self.generate_batch([req])[0]

    def reset_prefix_cache(self) -> None:
        """Reset vLLM prefix KV cache between independent serial trajectories."""
        if self._engine is not None and hasattr(self._engine.llm_engine, "reset_prefix_cache"):
            self._engine.llm_engine.reset_prefix_cache()
