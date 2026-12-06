# Manuscript-Reported AutoEvaluation Results

This file records aggregate results reported in the SAFE-Triage manuscript so
readers can see what the included AutoEvaluation code is intended to reproduce
when run with restricted local inputs.

## 10,030-Case ESI Classification

| Metric | PLT | rPLT | Paired difference |
|---|---:|---:|---:|
| Exact ESI accuracy | 57.47% | 42.84% | 14.63 percentage points, 95% CI 13.31 to 15.94, p < 0.001 |
| Acceptable ESI accuracy | 86.12% | 67.20% | 18.92 percentage points, 95% CI 17.94 to 19.89, p < 0.001 |
| Undertriage | 13.07% | 29.77% | -16.70 percentage points, 95% CI -17.61 to -15.77, p < 0.001 |
| Overtriage | 29.46% | 27.39% | 2.07 percentage points, 95% CI 1.07 to 3.09, p < 0.001 |

Code:

- `../code/evaluation/plt_10k_direct_esi/`
- `../code/evaluation/rplt_10k_agent_esi/`
- `../code/evaluation/paired_model_comparison/`

## 40-Vignette Repeated-Output Stability

| Stability metric | PLT | rPLT | p value |
|---|---:|---:|---:|
| ESI modal consistency | 0.85 | 1.00 | < 0.001 |
| Patient recommendation modal consistency | 0.95 | 0.96 | 0.815 |
| Primary diagnosis cosine similarity | 0.96 | 0.94 | < 0.001 |
| Primary plus differential diagnosis stability | 0.94 | 0.95 | 0.002 |

Code:

- `../code/simulation/vignette_40_case_20x/`

## Scorecard-Aligned Automated Metrics

These aggregate values are reported for manuscript crosswalk when applicable.

| Metric | PLT | rPLT | p value |
|---|---:|---:|---:|
| Output length, words | 230.45 | 124.75 | < 0.001 |
| Flesch readability | 72.88 | 86.99 | < 0.001 |
| Perplexity | 16.90 | 11.79 | < 0.001 |
| Medical term density | 0.2546 | 0.3064 | < 0.001 |

Reported rPLT reference-based similarity:

| Metric | Value |
|---|---:|
| BERTScore precision | 0.975 |
| BERTScore F1 | 0.966 |
| BERTScore recall | 0.957 |
| BLEU | 0.716 |
| METEOR | 0.740 |
| ROUGE-L F1 | 0.815 |

## Rare Disease Stress Test

- TTP: both PLT and rPLT achieved exact case-level ESI accuracy of 3/5.
- MG: both PLT and rPLT achieved exact case-level ESI accuracy of 4/4.
- In the two non-exact TTP cases, PLT undertriaged both by one ESI level; rPLT
  undertriaged one by one level and overtriaged one by one level.

Code:

- `../code/simulation/rare_cases/`
- `../code/simulation/rare_disease_20x/`

## Must-Not-Miss Stress Test

Twelve cases (4 stroke, 4 pulmonary embolism, 4 myocardial infarction), each
run 20 times per tool with `gpt-5.2-chat` for all LLM steps.

| Condition | PLT exact modal ESI | rPLT exact modal ESI |
|---|---:|---:|
| Stroke | 3/4 | 4/4 |
| Pulmonary embolism | 1/4 | 1/4 |
| Myocardial infarction | 2/4 | 3/4 |

- PLT undertriaged two cases by one ESI level and one case by two levels, and
  overtriaged three cases by one level.
- rPLT undertriaged one case and overtriaged three cases, all by one level.

Code:

- `../code/simulation/must_not_miss_20x/`

## ICPC-2 Chief Complaint Sensitivity Analysis

Of the 10,030 cases, 10,015 were assigned an ICPC-2 code.

| Tool | Metric | Original chief complaint | ICPC-2 |
|---|---|---:|---:|
| PLT | Exact ESI accuracy | 57.468% | 60.060% |
| PLT | Acceptable ESI accuracy | 86.122% | 71.924% |
| PLT | Undertriage | 13.071% | 27.637% |
| PLT | Overtriage | 29.462% | 12.303% |
| rPLT | Exact ESI accuracy | 42.841% | 42.792% |
| rPLT | Acceptable ESI accuracy | 67.198% | 69.172% |
| rPLT | Undertriage | 29.771% | 28.385% |
| rPLT | Overtriage | 27.388% | 28.824% |

Code:

- `../code/evaluation/icpc2_sensitivity/`
