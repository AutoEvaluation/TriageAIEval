# TriageAIEval

This repository contains evaluation materials for the SAFE-Triage manuscript.
Code and prompts concerning the triage AI systems themselves and MIMIC data
gathering belong in the separate `TriageAIDev` repository.

## Current Upload

```text
TriageAIEval/
  AutoEvaluation/
    code/
      benchmarks/
      evaluation/
      simulation/
      tools/
    results/
      manuscript_reported_results.md
      tables/
      figures/
  LLMEvaluation/
  evaluation_code_and_prompts.md
  README.md
  requirements.txt
```

## Evaluation Code And Prompts

All code and prompt templates used for the scorecard-based evaluation aspects
are collected in one file:

```text
evaluation_code_and_prompts.md
```

This single file includes:

- scorecard-aligned automated metrics
- LLM-as-judge clinician evaluator prompts
- LLM-as-judge patient evaluator prompts
- LLM judge runner code
- agreement and Spearman correlation utilities
- final radar plot and heatmap scripts

Restricted inputs such as MIMIC-derived case text, AI outputs,
clinician-generated references, human ratings, API keys, generated result CSVs,
and figures are intentionally not included.

## AutoEvaluation

`AutoEvaluation/code/` contains the executable workflows we are releasing:

| Analysis | Code path |
|---|---|
| PLT 10,030-case direct ESI benchmark | `AutoEvaluation/code/evaluation/plt_10k_direct_esi/` |
| rPLT 10,030-case ESI evaluation | `AutoEvaluation/code/evaluation/rplt_10k_agent_esi/` |
| Paired PLT vs rPLT statistics | `AutoEvaluation/code/evaluation/paired_model_comparison/` |
| Manuscript classification figures | `AutoEvaluation/code/evaluation/figures/` |
| 40-vignette repeated-output stability | `AutoEvaluation/code/simulation/vignette_40_case_20x/` |
| Rare disease stress tests | `AutoEvaluation/code/simulation/rare_cases/`, `AutoEvaluation/code/simulation/rare_disease_20x/` |

Aggregate manuscript-facing results are summarized in:

```text
AutoEvaluation/results/manuscript_reported_results.md
```

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env.local
```

Configure restricted local inputs in `.env.local`:

```bash
TRIAGE_RAW_10K_COHORT=/path/to/cohort_10k.csv
TRIAGE_RPLT_EVAL_ARTIFACT_ROOT=/path/to/rplt_evaluation_artifacts
TRIAGE_RPLT_ARTIFACT_ROOT=/path/to/rplt_runtime_artifacts
```

## Example Smoke Tests

```bash
python AutoEvaluation/code/evaluation/plt_10k_direct_esi/prepare_cases.py
python AutoEvaluation/code/evaluation/plt_10k_direct_esi/run_direct_esi_benchmark.py --limit 5

cd AutoEvaluation/code/simulation/vignette_40_case_20x
python scripts/run_20x_plt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
python scripts/run_20x_rplt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
```

Raw MIMIC-derived data, restricted artifacts, patient-level predictions,
clinician reference outputs, human rating spreadsheets, generated sessions,
rendered figures, and logs are not committed.
