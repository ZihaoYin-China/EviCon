# Running EviCon

[Overview](../README.md) · [Data](#data-format) · [Cache](#build-the-cache) · [Training](#train-and-evaluate) · [Longer pools](#longer-pools) · [Tests](#tests)

## Scope

This repository contains the page ranker, controller, inference policies, reader adapters, and training and evaluation scripts. Start with the [CPU installation](../README.md#installation) and run commands from the repository root. The [reported results](results.md) use the paper's candidate pools, splits, reader outputs, and evaluation protocol.

To run on real documents, supply your own benchmark pages, candidate-pool manifests, model weights, and cache or live reader. The release does not include the original experiment archives or trained checkpoints. Exact numerical reproduction also depends on the training trajectories. The public training scripts calibrate on supplied-order trajectories and use a shared first-seed anchor with a terminal fallback after expansion. The paper's cross-domain calibration additionally pools deduplicated auxiliary orderings, and its shared multi-domain experiments use seed-specific anchors.

## Data format

Create `data/pools.jsonl` with one JSON object per line. The example below is expanded for readability. Replace the file paths and hash placeholders, then serialize each complete pool on one line.

```json
{
  "qid": "InfoVQA_0001",
  "domain": "InfoVQA",
  "doc_id": "survey_01",
  "split": "train",
  "query": "What percentage of businesses keep a check on social media usage at work?",
  "answer": ["35.8%"],
  "is_sufficient": true,
  "pages": [
    {"path": "images/branding.png", "sha256": "<hash-1>", "score": 1.00, "is_gold": false, "support_mask": true},
    {"path": "images/survey.png", "sha256": "<hash-2>", "score": 0.92, "is_gold": true, "support_mask": true},
    {"path": "images/storage.png", "sha256": "<hash-3>", "score": 0.84, "is_gold": false, "support_mask": true}
  ]
}
```

- Use a unique `qid` across domains and splits. Group questions by primary document with `doc_id`. Keep primary documents disjoint across `train`, `val`, and `test`.
- For the main experiment, use three pages per pool in supplied order. Use the domain names `InfoVQA`, `MP-DocVQA`, and `SlideVQA`. Set `support_mask` to `false` for SlideVQA.
- Set `sha256` to the SHA-256 digest of the image bytes. Paths are relative to `--image-root`. Set `is_sufficient` to a JSON boolean. Supply `factual_answer` if the factual reference differs from `answer`.
- Provide a query similarity vector of length K and a K × K page affinity matrix as `similarity` and `affinity`, or generate embeddings below. Inline geometry takes precedence. With neither source, the fallback uses retrieval scores and an identity matrix, which omits inter-page similarity.

## Build the cache

The live pipeline uses [VisRAG-Ret](https://huggingface.co/openbmb/VisRAG-Ret) and [EVisRAG-7B](https://huggingface.co/openbmb/EVisRAG-7B). Use a separate Linux GPU environment for the optional dependencies. The commands below use Bash. Set the two paths to local model directories from the official releases.

```bash
python -m pip install -e ".[gpu]"
export RETRIEVER=/path/to/VisRAG-Ret
export READER=/path/to/EVisRAG-7B

python scripts/build_prefix_cache.py \
  --dataset-jsonl data/pools.jsonl --image-root data \
  --cache-db cache/pools.sqlite --embeddings-npz cache/pools.npz \
  --retriever-model "$RETRIEVER" --reader-model "$READER" \
  --config configs/default.yaml --max-k 3
```

For three distinct pages the builder requests 3 single pages, 6 ordered pairs, and 6 ordered triples. These 15 prefixes support both Static and Online replay. Building them is offline work. The deployed policy only reads the prefixes it selects.

Use one database per model revision and chat template. Set `reader.model_name` in [the configuration](../configs/default.yaml) to identify the reader. Keep the backend, pixel limits, generation settings, and seed identical when writing and replaying the cache. If you override `--backend` or `--max-pixels`, reflect that choice in the replay configuration. A template conflict or a missing prefix stops read-only replay. For a partial three-page cache, rerun the builder with the original settings to fill missing orders.

## Train and evaluate

The three-page pipeline uses Leave-One-Domain-Out (LODO) training. Each fold trains and selects on the other two domains. Supply distinct training and validation records. Each test domain needs its own matching fold in the saved bundle.

```bash
python scripts/train_lodo.py \
  --dataset-jsonl data/pools.jsonl --image-root data \
  --cache-db cache/pools.sqlite --embeddings-npz cache/pools.npz \
  --config configs/default.yaml --output-dir outputs/lodo

python scripts/evaluate_evicon.py \
  --dataset-jsonl data/pools.jsonl --image-root data \
  --cache-db cache/pools.sqlite --embeddings-npz cache/pools.npz \
  --bundle-pt outputs/lodo/lodo_bundle.pt --split test --mode all \
  --output-json outputs/lodo_eval.json
```

Inspect `outputs/lodo/lodo_selection.json` for selected recipes. [The paper's fold recipes](../configs/lodo_recipes.json) are reference values. Training performs its own validation search. The evaluation report includes mean accuracy, reader calls, visual tokens, and paired comparisons. Missing visual-token counts are reported as `null`.

### Multi-domain training

Prepare `data/multidomain_pools.jsonl` using the same record format. See [the split and regime reference](../configs/multidomain.yaml). Build a separate cache for those records.

```bash
python scripts/build_prefix_cache.py \
  --dataset-jsonl data/multidomain_pools.jsonl --image-root data \
  --cache-db cache/multi.sqlite --embeddings-npz cache/multi.npz \
  --retriever-model "$RETRIEVER" --reader-model "$READER" --max-k 3

python scripts/train_multidomain.py \
  --dataset-jsonl data/multidomain_pools.jsonl --image-root data \
  --cache-db cache/multi.sqlite --embeddings-npz cache/multi.npz \
  --regime all --output-dir outputs/multidomain
```

The output contains Per-Domain, Pooled, and MacroBalanced policies in `multidomain_bundle.pt`. The LODO evaluator expects the separate `lodo_bundle.pt` structure.

### ChartQA and AI2D

These modes score the first page only. Build the corresponding cache with `--max-k 1`. ChartQA accepts a list of reference answers. For AI2D, include the choices in the question, provide an `options` list, and store the zero-based correct option index in `answer`.

```bash
python scripts/evaluate_evicon.py \
  --dataset-jsonl data/chartqa.jsonl --cache-db cache/chartqa.sqlite \
  --mode chartqa --split test --output-json outputs/chartqa_eval.json

python scripts/evaluate_evicon.py \
  --dataset-jsonl data/ai2d.jsonl --cache-db cache/ai2d.sqlite \
  --mode ai2d --split test --output-json outputs/ai2d_eval.json
```

## Longer pools

Use an evaluation-only manifest with one domain per run. For the SlideNative experiment, use the SlideVQA holdout and seed 42. The paper uses different image budgets for the two cohorts. Build and evaluate them separately.

| Budgets | Pools in the paper | Max pixels per page | Cache |
| --- | ---: | ---: | --- |
| 3, 5, 10 | 371 | 2,408,448 | `slide10.sqlite` |
| 20 | 363 | 903,168 | `slide20.sqlite` |

Set `--cache-max-k` to the value of `--max-k` used to create the database. For long pools, the builder caches cumulative prefixes in the supplied order. Passing `--reader-model` to the horizon script fills missing reordered prefixes on demand. The second run can replay the same policy and schedules on CPU without that argument.

```bash
# Build embeddings and caches for the two input manifests.
for k in 10 20; do
  python scripts/build_prefix_cache.py \
    --dataset-jsonl "data/slidenative_k${k}.jsonl" --image-root data \
    --cache-db "cache/slide${k}.sqlite" --embeddings-npz "cache/slide${k}.npz" \
    --retriever-model "$RETRIEVER" --reader-model "$READER" \
    --max-k "$k" --batch-size 1
done

# Fill any missing ordered prefixes for each of the two cohorts.
python scripts/run_horizon_scaling.py \
  --dataset-jsonl data/slidenative_k10.jsonl --image-root data \
  --cache-db cache/slide10.sqlite --embeddings-npz cache/slide10.npz \
  --bundle-pt outputs/lodo/lodo_bundle.pt --fold SlideVQA --seed 42 \
  --cache-max-k 10 --budgets 3 5 10 --schedules plus_one sparse one_shot \
  --mode static --reader-model "$READER" --output-json outputs/slide10.json

python scripts/run_horizon_scaling.py \
  --dataset-jsonl data/slidenative_k20.jsonl --image-root data \
  --cache-db cache/slide20.sqlite --embeddings-npz cache/slide20.npz \
  --bundle-pt outputs/lodo/lodo_bundle.pt --fold SlideVQA --seed 42 \
  --cache-max-k 20 --budgets 20 --schedules plus_one sparse one_shot \
  --mode static --reader-model "$READER" --output-json outputs/slide20.json

# Read-only replay. The SQLite cache must already cover the requested prefixes.
python scripts/run_horizon_scaling.py \
  --dataset-jsonl data/slidenative_k20.jsonl --image-root data \
  --cache-db cache/slide20.sqlite --embeddings-npz cache/slide20.npz \
  --bundle-pt outputs/lodo/lodo_bundle.pt --fold SlideVQA --seed 42 \
  --cache-max-k 20 --budgets 20 --schedules plus_one sparse one_shot \
  --mode static --output-json outputs/slide20_replay.json
```

Check `cache_max_k`, `max_pixels`, and the reported counts before comparing runs. At K = 20, `plus_one` checks every page, `sparse` checks pages 1, 2, 4, 8, and 20, and `one_shot` reads the whole ranked pool in one call. For large images, make sure the model context fits both the prompt and the output budget. Changing `reader.max_model_len` changes the cache key.

## Tests

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_cache_replay.py' -v
```

The [cache tests](../tests/test_cache_replay.py) exercise SQLite with synthetic page images and a simulated reader. They cover all 15 three-page orders, template ambiguity, 20-page read-only replay, selective cache filling, and isolation between pixel limits. The [pipeline tests](../tests/test_evicon_pipeline.py) cover controller training, ordering, inference, metrics, and command-line integration. [Input tests](../tests/test_inputs.py) check fold selection and the retriever interface. Live GPU inference and benchmark scores require separate validation.
