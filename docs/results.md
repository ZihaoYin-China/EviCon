# EviCon results

[Overview](../README.md) · [Figures](../README.md#paper-figures) · [Experiment guide](reproduction.md)

These tables summarize results reported in the manuscript on 1,865 held-out three-page pools across five seeds. Accuracy, exact match (EM), and F1 are percentages. Macro scores give the three datasets equal weight. V-Tok counts pre-cache visual tokens per question. Time is batch-amortized generation time in seconds.

## Leave-one-domain-out results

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

## Multi-domain training

Calls and M-Tok are the domain averages of reader calls and pre-cache visual tokens per question. The number in parentheses counts deployed policy sets per seed.

| Mode | Regime (Policy Sets) | InfoVQA | MP-DocVQA | SlideVQA | Macro Acc-F | Macro Strict F1 | Calls | M-Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static | Per-Domain (3) | 67.08 | 71.13 | **76.26** | **71.49** | 83.20 | 2.354 | 7,767 |
| Static | Pooled (1) | **67.47** | 71.34 | 74.24 | 71.02 | 84.41 | 1.723 | 6,018 |
| Static | MacroBalanced (1) | 67.35 | **71.37** | 75.32 | 71.35 | **84.77** | 1.766 | 6,167 |
| Online | Per-Domain (3) | 66.69 | 71.00 | 74.82 | 70.83 | 81.50 | 2.399 | 8,212 |
| Online | Pooled (1) | **67.35** | **71.13** | 74.39 | 70.96 | 83.96 | 1.729 | 6,079 |
| Online | MacroBalanced (1) | 67.19 | **71.13** | **75.22** | **71.18** | **84.05** | 1.767 | 6,199 |
