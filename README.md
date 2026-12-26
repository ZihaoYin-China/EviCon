<h1 align="center">EviCon</h1>
<p align="center"><strong>Zero-Preread Evidence Ordering and Calibrated Sequential Control for Visual RAG</strong></p>

<p align="center">
  <a href="#framework">Framework</a> ·
  <a href="#results">Results</a> ·
  <a href="#repository-layout">Code</a> ·
  <a href="#installation">Quick start</a> ·
  <a href="docs/reproduction.md">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

**Which page should a vision-language model read first, and when should it stop?** EviCon learns both decisions while keeping the retriever and reader frozen. It ranks pages without asking the reader to inspect them first.

<p align="center">
  <a href="figures/figure-01.png"><img src="figures/figure-01.png" width="444" alt="EviCon reads the workplace survey first and answers 35.8%. A third read would change the answer to the policy adoption rate of 68.9%."></a>
</p>
<p align="center"><strong>Figure 1.</strong> One read finds the monitoring rate (35.8%). A third read would confuse it with policy adoption (68.9%).</p>

<a id="method-overview"></a>

## Framework

<p align="center">
  <a href="figures/figure-02.png"><img src="figures/figure-02.png" width="100%" alt="Geo orders pages before the first read. Calibrated LARC selects an action after each nonterminal read. The lower panel shows offline training."></a>
</p>
<p align="center"><strong>Figure 2.</strong> Sequential inference (top) and offline training (bottom).</p>

1. **Order the pages.** [Geo](evicon/caver.py) learns from offline reading trajectories. At inference time it scores pages using [40 geometric and descriptive features](evicon/features.py).
2. **Decide when to stop.** [Calibrated LARC](evicon/larc.py) uses the reader’s response to answer, expand, or abstain. At the page limit, the policy returns the reader’s output.
3. **Refine the order if needed.** [Static](evicon/inference.py) keeps the initial order. [Online](evicon/online.py) can reorder the unread pages once if the first read triggers expansion and the pool contains at least three pages.

A deployed policy uses **2,468 learned parameters** with one ranker or **7,848** with five rankers.

## Results

### Leave-one-domain-out evaluation

On **1,865 three-page pools**, reranking raised first-read accuracy from **50.08% to 66.71%** and correct single-page exits from **45.99% to 54.52%**. Both EviCon modes used about 14% fewer visual tokens than Top-3 but took longer to generate answers.

| Method | Info | Doc | Slide | Macro | EM | Tok-F1 | V-Tok | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-1 | 44.57 | 43.65 | 64.03 | 50.75 | 48.15 | 51.51 | 2,088 | 2.77 |
| Top-2 | 65.88 | 70.22 | 73.74 | 69.95 | 66.65 | 70.82 | 4,147 | 2.87 |
| Top-3 | 65.88 | 70.73 | **77.88** | 71.49 | 67.93 | 72.29 | 6,212 | 3.01 |
| Rule-Seq | 66.99 | 71.07 | 75.00 | 71.02 | 67.80 | 72.01 | 5,136 | 4.68 |
| Rule-Jump | 65.60 | 70.73 | 77.70 | 71.34 | 67.78 | 72.13 | 8,300 | 5.78 |
| **EviCon (Static)** | **68.16** | **71.40** | 76.08 | **71.88** | **68.61** | **72.98** | 5,338 | 4.73 |
| **EviCon (Online)** | **68.16** | 71.37 | 76.08 | 71.87 | 68.58 | 72.96 | 5,361 | 4.73 |
| *Full Pre-Reading (ref.)* | *68.22* | *71.37* | *76.83* | *72.14* | *68.60* | *73.07* | *17,611* | *11.28* |

Info, Doc, and Slide report factual accuracy (Acc-F) on InfoVQA, MP-DocVQA, and SlideVQA. Macro Acc-F, exact match (EM), and token F1 weight each dataset equally. Scores are percentages averaged over five seeds. V-Tok counts visual tokens before caching. Time measures batch-amortized generation seconds per question.

### Multi-domain training

A single MacroBalanced policy reduced reader calls by **24.99%** for Static and **26.33%** for Online compared with three domain specialists.

| Mode | Training | Info | Doc | Slide | Macro | Strict F1 | Calls | M-Tok |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | Per-Domain (3) | 67.08 | 71.13 | **76.26** | **71.49** | 83.20 | 2.354 | 7,767 |
| Static | Pooled (1) | **67.47** | 71.34 | 74.24 | 71.02 | 84.41 | 1.723 | 6,018 |
| Static | MacroBalanced (1) | 67.35 | **71.37** | 75.32 | 71.35 | **84.77** | 1.766 | 6,167 |
| Online | Per-Domain (3) | 66.69 | 71.00 | 74.82 | 70.83 | 81.50 | 2.399 | 8,212 |
| Online | Pooled (1) | **67.35** | **71.13** | 74.39 | 70.96 | 83.96 | 1.729 | 6,079 |
| Online | MacroBalanced (1) | 67.19 | **71.13** | **75.22** | **71.18** | **84.05** | 1.767 | 6,199 |

Parentheses show the number of policy sets per seed. Macro Acc-F, strict F1, reader calls, and pre-cache visual tokens (M-Tok) are averaged across domains. [Detailed benchmark tables](docs/results.md)

### 20-page pools on SlideNative

Checking at pages **1, 2, 4, 8, and 20** preserved the number of correct answers while cutting visual tokens by **81.81%** relative to checking after every page. Exact match fell by 1.10 percentage points.

| Method | Correct | Acc-F | EM | Visual tokens | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Top-20 | 297/363 | **81.82%** | 30.03% | 19,150 | 8.06 |
| Static, every page | 288/363 | 79.34% | **41.60%** | 135,198 | 76.81 |
| Static, sparse | 288/363 | 79.34% | 40.50% | 24,593 | 17.34 |

The two Static runs use the SlideVQA holdout policy with seed 42. [Run the 20-page experiment](docs/reproduction.md#longer-pools) · [Cache tests](tests/test_cache_replay.py)

<a id="paper-figures"></a>
<a id="paired-comparisons"></a>

**More figures** · [Paired comparisons](figures/figure-03.pdf) · [Calibration](figures/figure-04.pdf) · [Reading budgets](figures/figure-05.pdf) · [Case studies](figures/figure-06.png)

## Repository layout

```text
EviCon/
├── evicon/         Page ordering, control, inference and metrics
├── scripts/        Cache generation, training and evaluation
├── configs/        Default settings, fold recipes and splits
├── tests/          Synthetic pipeline and cache regression tests
├── figures/        Six original figures and PDF previews
├── docs/           Experiment guide and benchmark tables
├── pyproject.toml  Package metadata and optional GPU dependencies
└── requirements.txt
```

## Installation

Use **Python 3.10+**. The CPU tests use synthetic inputs and require no model weights or benchmark downloads.

```bash
git clone https://github.com/ZihaoYin-China/EviCon.git
cd EviCon
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

<a id="tests"></a>
<a id="data-format"></a>

## Usage

1. [Prepare candidate pools](docs/reproduction.md#data-format) and [build the prefix cache](scripts/build_prefix_cache.py) with the frozen retriever and reader.
2. Train a [leave-one-domain-out policy](scripts/train_lodo.py) or [multi-domain policies](scripts/train_multidomain.py).
3. [Evaluate held-out questions](scripts/evaluate_evicon.py) or [compare reading schedules](scripts/run_horizon_scaling.py).

See the [experiment guide](docs/reproduction.md) for commands, required data, and [differences between the public training workflow and the paper](docs/reproduction.md#scope).

## Citation

```bibtex
@misc{yin2026evicon,
  title  = {EviCon: Zero-Preread Evidence Ordering and Calibrated Sequential Control for Visual RAG},
  author = {Yin, Zihao and Maimaiti, Mieradilijiang and Qian, Yurong and Zhou, Zheng and Wang, Leifeng and Wang, Tao},
  year   = {2026},
  url    = {https://github.com/ZihaoYin-China/EviCon}
}
```

## License

The code is released under the [MIT License](LICENSE).
