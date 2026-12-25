# EviCon

Code for **EviCon: Zero-Preread Evidence Ordering and Calibrated Sequential Control for Visual RAG**.


[Method overview](#method-overview) · [Paper figures](#paper-figures) · [Installation](#installation) · [Reproduction](#usage) · [Citation](#citation)

## Method Overview

![EviCon method overview showing sequential inference and the three offline training stages](figures/figure-02.png)

*Figure 2. EviCon uses zero-preread page ordering and calibrated control over frozen backbones.*

EviCon handles evidence acquisition over a frozen visual retriever (`VisRAG-Ret`) and a frozen vision-language model reader (`EVisRAG-7B`, `Qwen3-VL-8B`, `Qwen2.5-VL-3B`) as a cost-sensitive sequential control problem with at most 7,848 deployed learned parameters (2,468 single-seed, 7,848 five-seed ranker ensemble):

- `Geo-LUPI-CAVER` (`Geo`): learns a 40-D geometric RankNet scorer (1,345 parameters per ranker) from offline trajectory utilities without preliminary reader calls.
- `Calibrated LARC` (`LARC`): evaluates 31-D prefix states (22 current + 9 history coordinates) with `NormFix` variance-guarded standardization, upper-expectile AWR (1,123 deployed actor parameters; the 1,057-parameter value baseline is discarded after training), out-of-fold per-depth temperature scaling, and an abstention evidence guard.
- `EviCon (Static)` keeps the initial `Geo-LUPI-CAVER` page order throughout reading.
- `EviCon (Online)` reorders unread suffix pages at most once using depth-1 uncertainty feedback when the first step chooses `EXPAND` on pools with `K >= 3`.
- `MacroBalanced` equalizes post-mask empirical risk across active domains (`1/M_+` per domain) for shared single-policy deployment.

## Results

### Leave-One-Domain-Out (1,865 Three-Page Pools, Five Seeds)

| Method | InfoVQA Acc-F | MP-DocVQA Acc-F | SlideVQA Acc-F | Macro Acc-F | Macro EM | Macro Tok-F1 | V-Tok | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Top-1 | 44.57 | 43.65 | 64.03 | 50.75 | 48.15 | 51.51 | 2,088 | 2.77 |
| Top-2 | 65.88 | 70.22 | 73.74 | 69.95 | 66.65 | 70.82 | 4,147 | 2.87 |
| Top-3 | 65.88 | 70.73 | **77.88** | 71.49 | 67.93 | 72.29 | 6,212 | 3.01 |
| Rule-Seq | 66.99 | 71.07 | 75.00 | 71.02 | 67.80 | 72.01 | 5,136 | 4.68 |
| Rule-Jump | 65.60 | 70.73 | 77.70 | 71.34 | 67.78 | 72.13 | 8,300 | 5.78 |
| **EviCon (Static)** | **68.16** | **71.40** | 76.08 | **71.88** | **68.61** | **72.98** | 5,338 | 4.73 |
| **EviCon (Online)** | **68.16** | 71.37 | 76.08 | 71.87 | 68.58 | 72.96 | 5,361 | 4.73 |
| *Full Pre-Reading (ref.)* | *68.22* | *71.37* | *76.83* | *72.14* | *68.60* | *73.07* | *17,611* | *11.28* |

Across 1,865 pools, zero-preread ordering raises pooled first-read accuracy from 50.08% to 66.71% and correct single-page exits from 45.99% to 54.52%.

### Multi-Domain Training (1,865 Pools, Five Seeds)

| Mode | Regime (Policy Sets) | InfoVQA | MP-DocVQA | SlideVQA | Macro Acc-F | Macro Strict F1 | Calls | M-Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static | Per-Domain (3) | 67.08 | 71.13 | **76.26** | **71.49** | 83.20 | 2.354 | 7,767 |
| Static | Pooled (1) | **67.47** | 71.34 | 74.24 | 71.02 | 84.41 | 1.723 | 6,018 |
| Static | MacroBalanced (1) | 67.35 | **71.37** | 75.32 | 71.35 | **84.77** | 1.766 | 6,167 |
| Online | Per-Domain (3) | 66.69 | 71.00 | 74.82 | 70.83 | 81.50 | 2.399 | 8,212 |
| Online | Pooled (1) | **67.35** | **71.13** | 74.39 | 70.96 | 83.96 | 1.729 | 6,079 |
| Online | MacroBalanced (1) | 67.19 | **71.13** | **75.22** | **71.18** | **84.05** | 1.767 | 6,199 |

## Paper Figures

| Figure | Description | Original file |
| --- | --- | --- |
| 1 | Motivating example for page ordering and early stopping | [PNG](figures/figure-01.png) |
| 2 | Sequential inference and offline training | [PNG](figures/figure-02.png) |
| 3 | Paired leave-one-domain-out results | [PDF](figures/figure-03.pdf) |
| 4 | Controller calibration, risk, and reading cost | [PDF](figures/figure-04.pdf) |
| 5 | Horizon scaling and sparse checkpoints | [PDF](figures/figure-05.pdf) |
| 6 | Held-out evidence trajectories | [PNG](figures/figure-06.png) |

## Repository Layout

- `figures/` contains the six original figures used in the manuscript.
- `configs/default.yaml`: default hyperparameters for CAVER, LARC, Online refinement, reader decoding, and stats.
- `configs/lodo_recipes.json`: validation-selected per-fold LODO recipes from the paper.
- `configs/multidomain.yaml`: multi-domain split sizes and training regimes.
- `evicon/__init__.py`: package exports.
- `evicon/prompts.py`: Visual RAG reader prompt and VisRAG query prefix.
- `evicon/parsing.py`: tag extraction, normalization, refusal checks, and evidence-line parsing.
- `evicon/features.py`: 29-D base descriptors and 40-D Gram-geometry features.
- `evicon/caver.py`: CAVER proxy utilities, RankNet training, and 48-D pre-reading reference.
- `evicon/larc.py`: 31-D prefix state, NormFix, AWR training, and OOF per-depth temperature scaling.
- `evicon/online.py`: depth-1 uncertainty feedback and one-time unread-suffix refinement.
- `evicon/inference.py`: EviCon sequential policy, rule baselines, and 16-token KV-miss simulator.
- `evicon/cache.py`: SHA-256 SQLite prefix cache.
- `evicon/reader.py`: VisRAG-Ret and VLM reader wrappers (vLLM and Transformers).
- `evicon/evaluation.py`: Acc-F, EM, Tok-F1, Strict F1, ANLS_2, ChartQA, AI2D, ECE, and AURC.
- `evicon/stats.py`: primary-document bootstrap CIs, sign-flip tests, and Holm correction.
- `scripts/_data.py`: shared JSONL, embedding, and prefix-cache helpers.
- `scripts/build_prefix_cache.py`: encode pools with VisRAG-Ret and populate the SQLite cache.
- `scripts/train_lodo.py`: leave-one-domain-out training and validation selection.
- `scripts/train_multidomain.py`: Per-Domain, Pooled, and MacroBalanced training.
- `scripts/evaluate_evicon.py`: evaluation, ablations, OOD scoring, and paired tests.
- `scripts/run_horizon_scaling.py`: `K in {3, 5, 10, 20}` unit-step and sparse checkpoint runs.
- `tests/test_evicon_pipeline.py`: synthetic CPU unit and CLI tests.

## Installation

Python 3.10+ is required. Training, calibration, replay, and evaluation run on CPU:

```bash
conda create -n evicon python=3.10 -y
conda activate evicon
pip install -r requirements.txt
pip install -e .
```

To run live embedding extraction (`openbmb/VisRAG-Ret`) and VLM decoding (`EVisRAG-7B`, `Qwen3-VL-8B-Instruct`, `Qwen2.5-VL-3B-Instruct`), install the optional GPU packages (tested with Python 3.10, PyTorch 2.7.0+cu126, Transformers 4.51.3, vLLM 0.9.1, BF16):

```bash
pip install -e ".[gpu]"
```

## Tests

Run the synthetic CPU test suite (no external data required):

```bash
python -m unittest discover -s tests -v
```

This checks parameter counts (`1,345` / `1,123` / `1,057` / `2,468` / `7,848`), Gram-geometry equivalence across `K in {3, 5, 10, 20}`, NormFix scaling, MacroBalanced `1/3` post-mask weights, OOF temperature fitting, Static and Online inference, sparse checkpoints `(1, 2, 4, 8, 20)`, KV-miss accounting, evaluation metrics, paired document-cluster tests, and all CLI scripts.

## Data Format

Download benchmarks (`InfoVQA`, `MP-DocVQA`, `SlideVQA`, `DocVQA`, `ChartQA`, `AI2D`, `MMLongBench-Doc`) and pretrained models (`openbmb/VisRAG-Ret`, `EVisRAG-7B`, `Qwen3-VL-8B-Instruct`, `Qwen2.5-VL-3B-Instruct`) from their official releases.

Each CLI script reads a JSONL file with one candidate pool per line:

```json
{
  "qid": "info_0001",
  "domain": "InfoVQA",
  "doc_id": "doc_01",
  "split": "train",
  "query": "What percentage of businesses monitor social media at work?",
  "answer": ["35.8%"],
  "factual_answer": ["35.8%"],
  "is_sufficient": true,
  "pages": [
    {"path": "images/p1.png", "sha256": "<sha256>", "score": 1.00, "is_gold": false, "support_mask": true},
    {"path": "images/p2.png", "sha256": "<sha256>", "score": 0.92, "is_gold": true,  "support_mask": true},
    {"path": "images/p3.png", "sha256": "<sha256>", "score": 0.84, "is_gold": false, "support_mask": true}
  ]
}
```

Set `support_mask` to `false` on `SlideVQA`, which has no slot-level CAVER supervision. You can store precomputed `similarity` (length `K`) and `affinity` (`K x K`) inline, or pass `--embeddings-npz` from `build_prefix_cache.py`.

## Usage

### Build the Prefix Cache (GPU)

```bash
python scripts/build_prefix_cache.py \
  --dataset-jsonl data/pools.jsonl \
  --image-root data/ \
  --cache-db cache/prefix_cache.sqlite \
  --embeddings-npz cache/embeddings.npz \
  --retriever-model /path/to/VisRAG-Ret \
  --reader-model /path/to/EVisRAG-7B \
  --backend vllm \
  --max-k 3 \
  --config configs/default.yaml
```

Pass `--max-k 20` for 20-page runs; this applies the `903,168`-pixel per-page cap from `configs/default.yaml`.

### Leave-One-Domain-Out Training (CPU)

```bash
python scripts/train_lodo.py \
  --dataset-jsonl data/pools.jsonl \
  --cache-db cache/prefix_cache.sqlite \
  --embeddings-npz cache/embeddings.npz \
  --image-root data/ \
  --config configs/default.yaml \
  --output-dir outputs/lodo
```

Validation-selected per-fold hyperparameters from the paper are stored in `configs/lodo_recipes.json`.

### Multi-Domain Training (CPU)

```bash
python scripts/train_multidomain.py \
  --dataset-jsonl data/multidomain_pools.jsonl \
  --cache-db cache/prefix_cache.sqlite \
  --embeddings-npz cache/embeddings.npz \
  --image-root data/ \
  --config configs/default.yaml \
  --regime all \
  --output-dir outputs/multidomain
```

### Evaluation and OOD Transfer (CPU)

```bash
# Main LODO evaluation (Rule-Seq, Rule-Jump, Raw+LARC, ReSort+LARC, Static, Online)
python scripts/evaluate_evicon.py \
  --dataset-jsonl data/pools.jsonl \
  --cache-db cache/prefix_cache.sqlite \
  --bundle-pt outputs/lodo/lodo_bundle.pt \
  --embeddings-npz cache/embeddings.npz \
  --image-root data/ \
  --config configs/default.yaml \
  --split test \
  --output-json outputs/lodo_eval.json

# Zero-shot ChartQA / AI2D scoring
python scripts/evaluate_evicon.py \
  --dataset-jsonl data/chartqa.jsonl \
  --cache-db cache/chartqa_cache.sqlite \
  --bundle-pt outputs/lodo/lodo_bundle.pt \
  --mode chartqa \
  --output-json outputs/chartqa_eval.json
```

### Horizon Scaling and Sparse Checkpoints (CPU)

```bash
python scripts/run_horizon_scaling.py \
  --dataset-jsonl data/slidenative_k20.jsonl \
  --cache-db cache/slidenative_k20.sqlite \
  --bundle-pt outputs/lodo/lodo_bundle.pt \
  --embeddings-npz cache/slidenative_embeddings.npz \
  --budgets 3 5 10 20 \
  --schedules plus_one sparse one_shot \
  --mode static \
  --output-json outputs/horizon_scaling.json
```

## Citation

```bibtex
@article{yin2026evicon,
  title   = {EviCon: Zero-Preread Evidence Ordering and Calibrated Sequential Control for Visual RAG},
  author  = {Yin, Zihao and Maimaiti, Mieradilijiang and Qian, Yurong and Zhou, Zheng and Wang, Leifeng and Wang, Tao},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
