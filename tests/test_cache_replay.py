"""Exercise real cache I/O with a tiny in-memory replacement for the GPU backend."""
from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from evicon.cache import PrefixCacheStore, sha256_file, sha256_text
from evicon.reader import FrozenVLMReader
from scripts import build_prefix_cache, run_horizon_scaling
from scripts._data import CachedPrefixLookup, default_cache_hashes, reader_config


class CacheReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "cache.sqlite"
        self.record = self.make_pool(3)

    def make_pool(self, size):
        pages = []
        for i in range(size):
            path = self.root / f"{i}.png"
            Image.new("RGB", (32, 32), (i, 0, 0)).save(path)
            pages.append({"path": path.name, "sha256": sha256_file(path)})
        return {"qid": "q", "query": "What value?", "pages": pages}

    def lookup(self, store, *, k=3, fill=None):
        model, pre, dec, seed = default_cache_hashes({}, max_k=k)
        return CachedPrefixLookup(
            store, [self.record], model_id=model, preprocess_hash=pre, decode_hash=dec,
            seed=seed, fill_reader=fill, image_root=self.root,
        )

    @staticmethod
    def fake_load(reader):
        def template(messages, **kwargs):
            text = messages[0]["content"][0]["text"]
            return f"<user>{text}</user><assistant>"

        def generate(inputs, **kwargs):
            outputs = []
            for item in inputs:
                images = item["multi_modal_data"]["image"]
                # Encode the actual image order, independently of the supplied page hashes.
                page_ids = [im.getpixel((0, 0))[0] for im in images]
                answer = SimpleNamespace(text=json.dumps(page_ids), token_ids=[42], finish_reason="stop")
                outputs.append(SimpleNamespace(outputs=[answer], prompt_token_ids=[1, 2], finished=True))
            return outputs

        reader._processor = SimpleNamespace(apply_chat_template=template)
        reader._engine = SimpleNamespace(generate=generate)

    @staticmethod
    def fake_vision(messages):
        return [entry["image"] for entry in messages[0]["content"] if entry["type"] == "image"], None

    def build_cache(self, k):
        src = self.root / "pools.jsonl"
        src.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
        config = self.root / "reader.yaml"
        config.write_text("reader: {}\n", encoding="utf-8")
        argv = [
            "build_prefix_cache.py", "--reader-model", "mock", "--dataset-jsonl", str(src),
            "--image-root", str(self.root), "--cache-db", str(self.db), "--config", str(config),
            "--batch-size", "4", "--max-k", str(k),
        ]
        vision = SimpleNamespace(process_vision_info=self.fake_vision)
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"qwen_vl_utils": vision}), \
                patch.object(FrozenVLMReader, "_ensure_loaded", self.fake_load):
            build_prefix_cache.main()

    def test_cache_builder_replays_all_three_page_orders(self):
        self.build_cache(3)
        store = PrefixCacheStore(self.db, read_only=True)
        replay = self.lookup(store)
        self.assertEqual(store.count(), 15)
        for depth in (1, 2, 3):
            for order in permutations(range(3), depth):
                hit = replay.generate_prefix("q", "What value?", order, [])
                self.assertEqual(json.loads(hit["raw_output"]), list(order))
                self.assertEqual(hit["ordered_page_hashes"], [self.record["pages"][i]["sha256"] for i in order])

    def test_ambiguous_templates_rejected(self):
        store = PrefixCacheStore(self.db)
        live = FrozenVLMReader("mock", reader_config({}), cache=store)
        query = self.record["query"]
        hashes = [self.record["pages"][0]["sha256"]]
        for prompt in ("<user>What value?</user>", "USER: What value?"):
            store.put_many([{
                "cache_key": live.cache_key_for(query, prompt, hashes),
                "model_id": live.cfg.model_name, "prompt_sha256": sha256_text(prompt),
                "question_hash": sha256_text(query), "ordered_page_hashes": hashes,
                "preprocess_hash": live.preprocess_hash, "decode_hash": live.decode_hash,
                "seed": live.cfg.seed, "raw_output": "42",
            }])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.lookup(store).generate_prefix("q", query, (0,), [])

    def test_long_pool_fills_only_requested_prefix(self):
        self.record = self.make_pool(20)
        hashes = [page["sha256"] for page in self.record["pages"]]
        self.assertEqual(len(set(hashes)), 20)
        self.build_cache(20)
        rc = reader_config({}, max_k=20)
        self.assertEqual(rc.max_pixels, 903168)
        self.assertEqual(reader_config({}, max_k=10).max_pixels, 2408448)
        pre_hash = default_cache_hashes({}, max_k=20)[1]
        self.assertNotEqual(pre_hash, default_cache_hashes({}, max_k=10)[1])
        self.assertNotEqual(default_cache_hashes({"reader": {"backend": "transformers"}})[2],
                            default_cache_hashes({})[2])

        def check_prefix(reader, order):
            row = reader.generate_prefix("q", "What value?", order, [])
            self.assertEqual(row["preprocess_hash"], pre_hash)
            self.assertEqual(row["ordered_page_hashes"], [hashes[i] for i in order])
            self.assertEqual(json.loads(row["raw_output"]), list(order))
            return row

        readonly = PrefixCacheStore(self.db, read_only=True)
        self.assertEqual(readonly.count(), 20)
        original = self.lookup(readonly, k=20)
        for depth in range(1, 21):
            check_prefix(original, tuple(range(depth)))
        with self.assertRaises(KeyError):
            self.lookup(readonly, k=10).generate_prefix("q", "What value?", (0,), [])

        reversed_pages = tuple(reversed(range(20)))
        sparse = [reversed_pages[:d] for d in (1, 2, 4, 8, 20)]
        store = PrefixCacheStore(self.db)
        live = FrozenVLMReader("mock", rc, cache=store)
        replay = self.lookup(store, k=20, fill=live)
        vision = SimpleNamespace(process_vision_info=self.fake_vision)
        expected = {}
        with patch.dict(sys.modules, {"qwen_vl_utils": vision}), \
                patch.object(FrozenVLMReader, "_ensure_loaded", self.fake_load):
            for n, order in enumerate(sparse, start=1):
                with self.assertRaises(KeyError):
                    original.generate_prefix("q", "What value?", order, [])
                row = check_prefix(replay, order)
                self.assertEqual(store.count(), 20 + n)
                expected[order] = store.get(row["cache_key"])

        with patch.object(FrozenVLMReader, "_ensure_loaded", side_effect=AssertionError("GPU access")):
            offline = self.lookup(PrefixCacheStore(self.db, read_only=True), k=20)
            for order in sparse:
                self.assertEqual(check_prefix(offline, order), expected[order])
            with self.assertRaises(KeyError):
                offline.generate_prefix("q", "What value?", reversed_pages[:3], [])
            with self.assertRaises(KeyError):
                self.lookup(readonly, k=10).generate_prefix("q", "What value?", sparse[1], [])
        self.assertEqual(readonly.count(), 25)

    def test_horizon_cli_replays_twenty_pages_without_loading_reader(self):
        import torch
        from evicon.caver import GeoRanker
        from evicon.larc import LARCActor

        self.record = self.make_pool(20)
        self.record.update(domain="SlideNative", is_sufficient=True, answer=["42"])
        self.build_cache(20)
        ranker, actor = GeoRanker(), LARCActor()
        bundle = self.root / "bundle.pt"
        fold = {
            "recipe": {"ranker": "test", "delta": 0.0, "seed_mode": "individual"},
            "geo_rankers": {"test": {42: {
                "state_dict": ranker.state_dict(), "dimension": 40, "mean": [0.] * 40, "std": [1.] * 40,
            }}},
            "controllers": {42: {
                "state_dict": actor.state_dict(), "mean": [0.] * 31, "std": [1.] * 31,
                "temperature_by_depth": {"1": 1., "2": 1.},
            }},
        }
        torch.save({"seeds": [42], "folds": {"SlideVQA": fold}}, bundle)
        out = self.root / "scores.json"
        argv = [
            "run_horizon_scaling.py", "--dataset-jsonl", str(self.root / "pools.jsonl"),
            "--image-root", str(self.root), "--cache-db", str(self.db), "--bundle-pt", str(bundle),
            "--config", str(Path(__file__).resolve().parents[1] / "configs/default.yaml"),
            "--budgets", "20", "--fold", "SlideVQA", "--output-json", str(out),
        ]
        # Always expand so every supplied-order prefix, including page 20, must be found.
        with patch.object(sys, "argv", argv), \
                patch("evicon.inference.margin_gated_order", return_value=tuple(range(20))), \
                patch("evicon.inference.CalibratedLARC.predict_step", return_value=("EXPAND", {}, 0., {})), \
                patch.object(FrozenVLMReader, "_ensure_loaded", side_effect=AssertionError("GPU access")):
            run_horizon_scaling.main()
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["max_pixels"], 903168)
        self.assertEqual([r["mean_calls"] for r in data["rows"]], [20, 5, 1])
        self.assertEqual([r["mean_depth"] for r in data["rows"]], [20, 20, 20])
