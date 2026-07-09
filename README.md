# TriageAIEval

This repository contains the code and prompt templates used for the evaluation
aspects of the SAFE-Triage manuscript, including automated evaluation,
scorecard-aligned metrics, LLM-as-judge evaluation, agreement analyses, and
release-safe aggregate result summaries.

Code and prompts concerning the triage AI systems themselves, rPLT runtime
development, PLT/rPLT generation prompts, and MIMIC data gathering belong in the
separate `TriageAIDev` repository.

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
    prompts/
      llm_judge_prompts.md
  triage_evaluation/
    auto_metrics/
    llm_evaluator/
    analysis/
  scripts/
    run_llm_judge_v5_2.py
    build_figure2_radar_profiles.py
    build_figure4_spearman_heatmaps.py
  docs/
    evaluation_overview.md
  prompts/
    llm_judge_prompts.md
  README.md
  requirements.txt
```

## AutoEvaluation

`AutoEvaluation/code/` contains executable workflows and aggregate-result
summaries for automated evaluation and related manuscript analyses:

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

The scorecard-aligned automated text metrics used for the 40-case evaluation are
implemented in:

```text
triage_evaluation/auto_metrics/
```

These include reference-free metrics such as perplexity, Flesch Reading Ease,
medical-term density, and word count, plus reference-based metrics such as
ROUGE, BLEU, METEOR, BERTScore, and compression ratio.

## LLM Evaluation

`LLMEvaluation/` contains the final LLM-as-judge prompt documentation. The
executable final LLM judge is implemented in:

```text
triage_evaluation/llm_evaluator/
scripts/run_llm_judge_v5_2.py
```

The final clinician and patient evaluator prompts are provided in:

```text
LLMEvaluation/prompts/llm_judge_prompts.md
prompts/llm_judge_prompts.md
```

The LLM judge supports:

- PLT reference-free judging.
- rPLT reference-free judging.
- rPLT reference-based judging using combined clinician-generated references.

Reference-based LLM judging was performed only for rPLT because
clinician-generated reference outputs were created only for rPLT.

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
