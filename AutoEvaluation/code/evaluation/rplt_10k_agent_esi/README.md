# rPLT 10,030-Case ESI Evaluation

This module runs the rPLT ESI model on the 10,030-case evaluation cohort and
evaluates predictions against the same reference labels used by the PLT direct
ESI benchmark.

## Required Inputs

Set:

```bash
export TRIAGE_RPLT_EVAL_ARTIFACT_ROOT=/path/to/rplt_evaluation_artifacts
```

The artifact bundle should contain the model input matrix and feature files
expected by the scripts. Restricted inputs and generated predictions are not
committed.

## Run

```bash
python run_agent_predictions.py
python evaluate_agent_predictions.py \
  --predictions outputs/predictions/agent_no_pain_race_5class/predictions.csv
```
