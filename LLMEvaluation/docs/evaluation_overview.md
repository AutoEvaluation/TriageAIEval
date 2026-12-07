# Evaluation Overview

This document summarizes the evaluation components included in this code bundle.

## Automated Evaluation

Automated text metrics were used as scorecard-aligned proxy measures. The code is
implemented in `triage_evaluation/auto_metrics/auto_metrics/auto_metrics.py`.

Reference-free metrics:

| Metric | Intended scorecard dimension | Direction |
|---|---|---|
| Perplexity | Fluency | Lower is better |
| Flesch Reading Ease | Clarity | Higher is easier to read |
| Medical-term count/density | Medical jargon | Higher indicates more medical terminology |
| Word count | Descriptive output length | Context-dependent |

Reference-based metrics:

| Metric | Intended scorecard dimension | Direction |
|---|---|---|
| ROUGE | Completeness / lexical overlap | Higher is more similar to reference |
| BLEU | N-gram precision | Higher is more similar to reference |
| METEOR | Recall-oriented lexical similarity | Higher is more similar to reference |
| BERTScore precision/recall/F1 | Semantic similarity / relevance / completeness | Higher is more similar to reference |
| Compression ratio | Brevity relative to reference | Values near 1 indicate similar length |

Reference-based automated metrics compare an AI output with a clinician-generated
reference output. They do not compare reference-free LLM-judge outputs with
reference-based LLM-judge outputs.

## LLM-As-Judge Evaluation

The LLM-as-judge evaluator was implemented as a blockwise evaluator with separate
patient-facing and clinician-facing prompts.

Patient-facing evaluator:

- Medical jargon
- Clarity
- Fluency
- Coherence
- Relevance

Clinician-facing clinical outcome evaluator:

- Diagnosis accuracy
- Question sufficiency
- Triage advice safety

Clinician-facing summary evaluator:

- Completeness
- SBAR adherence
- Prudence
- Brevity

The final prompt text is provided in `prompts/llm_judge_prompts.md` and in the
Python prompt modules under `triage_evaluation/llm_evaluator/`.

## LLM Judging Modes

The final LLM-judge runner supports:

| System | Judging mode | Reference input |
|---|---|---|
| PLT | Reference-free | No clinician reference output |
| rPLT | Reference-free | No clinician reference output |
| rPLT, original GPT analysis | Reference-based | One clinician reference per scorecard, then average the scorecards |
| rPLT, v5.2 and Claude analysis | Reference-based | Combined clinician-generated reference output |

Reference-based LLM judging was not performed for PLT because clinician-generated
reference outputs were created only for rPLT.

## Agreement With Human Ratings

Agreement analyses use Spearman correlation between automated/LLM-judge scores and
human ratings for corresponding scorecard dimensions. Figure heatmaps report
absolute Spearman correlations unless otherwise specified by the source table.

The scripts for final figures are:

- `scripts/build_figure2_radar_profiles.py`
- `scripts/build_figure4_spearman_heatmaps.py`
