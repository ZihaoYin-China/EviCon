<h1 align="center">EviCon</h1>
<p align="center"><strong>Zero-Preread Evidence Ordering and Calibrated Sequential Control for Visual RAG</strong></p>

<p align="center">
  <a href="#method-overview">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Quick start</a> ·
  <a href="#paper-figures">Figures</a> ·
  <a href="docs/reproduction.md">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

## Method overview

**Which page should the model read first, and when should it stop?** EviCon ranks retrieved pages without calling the vision-language model first. After each read, the controller can answer, expand the context, or abstain. The retriever and reader stay frozen.

<p align="center">
  <a href="figures/figure-02.png"><img src="figures/figure-02.png" width="100%" alt="Geo ranks the retrieved pages. A frozen reader and Calibrated LARC decide whether to expand, answer, or abstain. The lower panel shows offline training."></a>
</p>
<p align="center"><strong>Figure 2.</strong> Sequential inference and offline training · <a href="figures/figure-02.png">Open PNG</a></p>

**Static** keeps the initial page order. **Online** can reorder the unread pages once if the first read triggers expansion and at least three pages are available. Both use at most **7,848 learned parameters** per deployed policy.

## Results

Across **1,865 three-page pools** from InfoVQA, MP-DocVQA, and SlideVQA, reranking raised first-read accuracy from **50.08% to 66.71%**. Both modes used about 14% fewer visual tokens than one-shot Top-3. Sequential calls took longer.

| Method | Macro Acc-F | Visual tokens | Time |
| :--- | ---: | ---: | ---: |
| One-shot Top-3 | 71.49% | 6,212 | 3.01 s |
| **EviCon (Static)** | **71.88%** | **5,338** | 4.73 s |
| **EviCon (Online)** | **71.87%** | **5,361** | 4.73 s |
| Full pre-reading | 72.14% | 17,611 | 11.28 s |

The paper reports five-seed leave-one-domain-out results. Tokens are counted before caching. Time is batch-amortized generation time per question.

[Full results by domain](docs/results.md) · [Paired comparisons](#paired-comparisons) · [What the code reproduces](docs/reproduction.md#scope)

## Installation

Run the CPU tests with **Python 3.10+**. The tests use synthetic data and require no model weights or benchmark downloads.

```bash
git clone https://github.com/ZihaoYin-China/EviCon.git
cd EviCon
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead of `source`.

<a id="usage"></a>
<a id="data-format"></a>
<a id="tests"></a>

For real data, follow the [experiment guide](docs/reproduction.md) to [prepare page pools](docs/reproduction.md#data-format), [build the reader cache](docs/reproduction.md#build-the-cache), [train and evaluate](docs/reproduction.md#train-and-evaluate), or [run the 20-page experiment](docs/reproduction.md#longer-pools).

## Paper figures

Select any figure to open the original file. The [method diagram](#method-overview) appears above.

### When an extra page changes the answer

The workplace survey gives **35.8%** for monitoring social media use. EviCon finds that figure on its first read. A third read would change the answer to **68.9%**, the proportion of businesses with a policy.

<p align="center">
  <a href="figures/figure-01.png"><img src="figures/figure-01.png" width="512" alt="The workplace survey moves from second to first. One read returns 35.8%. Further reading can replace it with the policy adoption rate of 68.9%."></a>
</p>
<p align="center"><strong>Figure 1.</strong> Page order and early stopping · <a href="figures/figure-01.png">Open PNG</a></p>

### Paired comparisons

Compared with Top-3, Online improved factual accuracy on InfoVQA and MP-DocVQA. On SlideVQA it saved the most tokens but lost 1.80 percentage points of accuracy.

<p align="center">
  <a href="figures/figure-03.pdf"><img src="figures/previews/figure-03.png" width="100%" alt="Paired macro differences with document-bootstrap confidence intervals and a breakdown of Online versus Top-3 across three domains."></a>
</p>
<p align="center"><strong>Figure 3.</strong> Accuracy and visual-token use by domain · <a href="figures/figure-03.pdf">Open PDF</a></p>

### Controller calibration

With the actions held fixed, temperature scaling reduced the gap between confidence and oracle agreement at both reading depths. The lower panel shows how risk varies with the number of pages read.

<p align="center">
  <a href="figures/figure-04.pdf"><img src="figures/previews/figure-04.png" width="548" alt="Reliability plots at depths one and two, followed by risk-coverage area and mean pages read for five controller settings."></a>
</p>
<p align="center"><strong>Figure 4.</strong> Confidence, risk, and reading cost · <a href="figures/figure-04.pdf">Open PDF</a></p>

### Reading up to 20 pages

Checking at pages **1, 2, 4, 8, and 20** reduced repeated processing of the same pages. On SlideNative, sparse Static used 24,593 visual tokens per question versus 135,198 with a check after every page. Exact match fell from 41.60% to 40.50%.

<p align="center">
  <a href="figures/figure-05.pdf"><img src="figures/previews/figure-05.png" width="100%" alt="SlideNative performance at four budgets, visual-token cost by schedule, and the fraction of questions still active at each read."></a>
</p>
<p align="center"><strong>Figure 5.</strong> Longer pools and sparse checkpoints · <a href="figures/figure-05.pdf">Open PDF</a></p>

### Three reading decisions

The first example needs one page. The second combines evidence across slides. In the third, an early answer misses a year cue on the next slide.

<p align="center">
  <a href="figures/figure-06.png"><img src="figures/figure-06.png" width="100%" alt="Three held-out trajectories show successful reranking, multi-slide expansion, and a premature answer caused by a missing year cue."></a>
</p>
<p align="center"><strong>Figure 6.</strong> Held-out examples and an early-exit error · <a href="figures/figure-06.png">Open PNG</a></p>

## Repository layout

- [Page ranking](evicon/caver.py) uses [geometric features](evicon/features.py) and preferences from offline trajectories.
- [Calibrated LARC](evicon/larc.py) decides when to stop. [Online refinement](evicon/online.py) updates the unread pages.
- [Inference](evicon/inference.py) runs the policies. [Evaluation](evicon/evaluation.py) and [paired tests](evicon/stats.py) measure their performance.
- [Scripts](scripts/), [configurations](configs/), and [tests](tests/) provide the command-line workflow.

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
