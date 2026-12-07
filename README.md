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
      clinician_and_student_eval/
    results/
      manuscript_reported_results.md
      tables/
      figures/
  LLMEvaluation/
    prompts/
      llm_judge_prompts.md
    code/
      triage_evaluation/
      scripts/
    docs/
      evaluation_overview.md
  README.md
  requirements.txt
```

## AutoEvaluation

`AutoEvaluation/code/` contains the executable workflows we are releasing:

| Analysis | Code path |
|---|---|
| PLT 10,030-case direct ESI benchmark | `AutoEvaluation/code/evaluation/plt_10k_direct_esi/` |
| rPLT 10,030-case ESI evaluation | `AutoEvaluation/code/evaluation/rplt_10k_agent_esi/` |
| Paired PLT vs rPLT statistics | `AutoEvaluation/code/evaluation/paired_model_comparison/` |
| ICPC-2 chief complaint sensitivity analysis (Supplementary Information A.6) | `AutoEvaluation/code/evaluation/icpc2_sensitivity/` |
| Manuscript classification figures | `AutoEvaluation/code/evaluation/figures/` |
| 40-vignette repeated-output stability | `AutoEvaluation/code/simulation/vignette_40_case_20x/` |
| Rare disease stress tests | `AutoEvaluation/code/simulation/rare_cases/`, `AutoEvaluation/code/simulation/rare_disease_20x/` |
| Must-not-miss stress test, 12 cases x 20 repeats | `AutoEvaluation/code/simulation/must_not_miss_20x/` |
| Downstream outcomes and outcome-to-ESI concordance | `AutoEvaluation/code/evaluation/downstream_outcomes/` |
| Final 40-case age and full-source HPI summaries and distributions | `AutoEvaluation/code/evaluation/vignette_characteristics/` |

Aggregate manuscript-facing results are summarized in:

```text
AutoEvaluation/results/manuscript_reported_results.md
```

The scorecard-aligned automated text metrics used for the 40-case evaluation are
implemented in:

```text
LLMEvaluation/code/triage_evaluation/auto_metrics/
```

These include reference-free metrics such as perplexity, Flesch Reading Ease,
medical-term density, and word count, plus reference-based metrics such as
ROUGE, BLEU, METEOR, BERTScore, and compression ratio.

### Clinician and Student Evaluation

`AutoEvaluation/code/clinician_and_student_eval/` contains the analysis workflow used for human evaluation of PLT and rPLT outputs by clinician and student raters.

The full evaluation dataset consisted of four rating groups:

- Clinician PLT ratings
- Clinician rPLT ratings
- Student PLT ratings
- Student rPLT ratings

The example scripts included in this directory demonstrate the workflow using a single evaluation set. The same procedures were applied across all four groups, with only the input rating files differing.

The workflow consists of:

1. **Initial inter-rater agreement**
   - Exact agreement (1–6 scale)
   - Exact agreement (collapsed 3-level scale)
   - Agreement within ±1 point
   - Disagreement counts (≥2 and ≥3 points)

2. **Consensus adjudication**
   - Review of substantial disagreements
   - Assignment of consensus ratings
   - Creation of final averaged consensus scores

3. **Clinician–student comparison**
   - Agreement analyses between final clinician and student consensus ratings
   - Spearman rank correlation
   - Dimension-level mean score comparisons

Example scripts include:

```text
AutoEvaluation/code/clinician_and_student_eval/
  01_clinician_agreement.R
  02_clinician_final.R
  03_clinician_v_stuent.R
  04_table_creation.R
  05_spearman_correlation.R
```

These scripts are provided as representative examples of the human evaluation workflow used throughout the study.

## LLM Evaluation

`LLMEvaluation/` contains the final LLM-as-judge prompt documentation. The
executable LLM judge is implemented in:

```text
LLMEvaluation/code/triage_evaluation/llm_evaluator/
LLMEvaluation/code/scripts/run_llm_judge_v5_2.py
```

The final clinician and patient evaluator prompts are provided in:

```text
LLMEvaluation/prompts/llm_judge_prompts.md
```

The LLM judge supports:

- PLT reference-free judging.
- rPLT reference-free judging.
- rPLT reference-based judging. The original GPT manuscript analysis averages
  separately reference-anchored scorecards. The v5.2 runner and Claude sensitivity
  analysis supply both clinician references together.

Reference-based LLM judging was performed only for rPLT because
clinician-generated reference outputs were created only for rPLT.

### Revision Analysis Code

The Claude runner, original GPT evaluator and prompts, repeated-scoring utilities,
and Claude/GPT comparison are included under `LLMEvaluation/code/`. The shared
v5.2 prompts are imported directly by the Claude evaluator.

Complete input conventions, commands, settings, and analysis-to-code coverage are
documented in [Revision Reproducibility](LLMEvaluation/docs/revision_reproducibility.md).
This includes the exact paired sign test, signed and absolute Spearman summaries,
across-run stability, and dimension-level comparisons.

Pain reporting was removed during revision. The current vignette-characteristics
workflow summarizes age and full source HPI length. Its HPI measure counts the
source text before any patient-simulator truncation.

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
