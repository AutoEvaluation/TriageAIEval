# Data And Artifacts

This repository is code-only by default. Patient-level MIMIC-IV data and derived case files are excluded because they are governed by the MIMIC-IV Data Use Agreement.

## Required Local Inputs

Place these files locally when rerunning workflows:

```text
benchmarks/plt_conversation_benchmark/data/cases_40_final.csv
simulation/rare_cases/data/rare_cases_benchmark.csv
evaluation/plt_10k_direct_esi/data/cases_10k_prepared.csv
```

`cases_10k_prepared.csv` can be regenerated from the credentialed raw cohort:

```bash
export TRIAGE_RAW_10K_COHORT=/path/to/cohort_10k.csv
python evaluation/plt_10k_direct_esi/prepare_cases.py
```

## rPLT Artifacts

The rPLT workflows depend on restricted model and feature artifacts from the phase8_V2 branch. Configure:

```bash
export TRIAGE_PHASE8_V2_ROOT=/path/to/phase8_V2
```

Expected examples under this root include:

```text
merge_llm_nlp/output_cedis/model_input_for_tree.csv
merge_llm_nlp/output_cedis/kept_xu_features.csv
models/no_pain_race/
models/agent_no_pain_race_5class/
data/processed/model_input_for_tree_40cases_v2.csv
data/cases_40final.csv
```

The rPLT demo uses a separate artifact root:

```bash
export TRIAGE_RPLT_ARTIFACT_ROOT=/path/to/rplt_demo_artifacts
```

It expects the historical phase-style artifact layout:

```text
phase2/
phase3/
phase4/
phase7/
phase8/
phase9/
```

## Outputs

Output directories are intentionally gitignored:

```text
**/outputs/
**/output/
**/sessions/
**/output_PLT_20x/
**/output_rPLT_20x/
**/stability_scores_PLT/
**/stability_scores_rPLT/
```

Keep manuscript result tables and generated reports outside version control unless they have been reviewed for data-use constraints.

