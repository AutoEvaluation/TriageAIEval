# Evaluation Manuscript

This folder contains the supplemental paired statistical analysis needed for
the manuscript comparison of PLT and rPLT on the 10,030-case MIMIC-IV triage
evaluation.

The original PLT and rPLT evaluation outputs report
model-specific metrics. They do not include paired PLT-vs-rPLT statistical
tests. This folder adds those tests using the existing case-level prediction
outputs.

## Input files

Default PLT input:

```text
AutoEvaluation/code/evaluation/plt_10k_direct_esi/outputs/evaluations/esi_evaluation_latest/tables/merged_evaluation_dataset.csv
```

Default rPLT input:

```text
AutoEvaluation/code/evaluation/rplt_10k_agent_esi/outputs/evaluations/agent_esi_evaluation_latest/tables/merged_evaluation_dataset.csv
```

Both files are joined by `case_index`, and the script verifies that truth labels
match after pairing.

## Run

From the project root:

```bash
python AutoEvaluation/code/evaluation/paired_model_comparison/run_paired_model_comparison.py \
  --plt AutoEvaluation/code/evaluation/plt_10k_direct_esi/outputs/evaluations/<plt_eval_id>/tables/merged_evaluation_dataset.csv \
  --rplt AutoEvaluation/code/evaluation/rplt_10k_agent_esi/outputs/evaluations/<rplt_eval_id>/tables/merged_evaluation_dataset.csv
```

Optional arguments:

```bash
python "AutoEvaluation/code/evaluation/paired_model_comparison/run_paired_model_comparison.py" \
  --n-boot 10000 \
  --seed 20260506
```

## Outputs

```text
AutoEvaluation/code/evaluation/paired_model_comparison/outputs/
  Table_paired_PLT_vs_rPLT_mcnemar.csv
  Table_paired_PLT_vs_rPLT_mcnemar.md
  triage_outcome_breakdown.csv
  triage_outcome_breakdown.md
  ordinal_error_paired_comparison.csv
  ordinal_error_paired_comparison.md
  paired_case_level_predictions.csv
  paired_model_comparison_summary.json
```

Primary manuscript table:

- exact accuracy
- undertriage
- overtriage
- acceptable accuracy

For these binary paired outcomes, the table reports PLT and rPLT event counts,
percentages, paired percentage-point differences, paired bootstrap 95% CIs, and
exact McNemar p values.
