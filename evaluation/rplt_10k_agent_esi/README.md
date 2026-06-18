# Agent ESI Evaluation

This folder evaluates an Agent-style ESI model on the 10k ED triage cohort.

It is parallel to `evaluation_benchmark`, but the prediction source is a
no-pain-race Agent model instead of the direct LLM benchmark.

No original files under `phase8_V2`, `evaluation_benchmark`, or the raw cohort
are modified.

## Agent Source

Agent framework read from:

```text
$TRIAGE_PHASE8_V2_ROOT
```

Default 10k model input:

```text
$TRIAGE_PHASE8_V2_ROOT/merge_llm_nlp/output_cedis/model_input_for_tree.csv
```

Default local no-pain-race 5-class models:

```text
evaluation/rplt_10k_agent_esi/models/agent_no_pain_race_5class/stage1_xcc_logistic.joblib
evaluation/rplt_10k_agent_esi/models/agent_no_pain_race_5class/chatbot_tree.joblib
```

The current Agent prediction target is raw 5-class ESI:

```text
ESI 1 -> 1
ESI 2 -> 2
ESI 3 -> 3
ESI 4 -> 4
ESI 5 -> 5
```

Therefore the default evaluation uses `true_esi`, not collapsed
`true_esi_agent4`.

## Run

Enter the folder:

```bash
cd TriageAIEval/evaluation/rplt_10k_agent_esi
```

Generate Agent predicted ESI for 10k:

```bash
python run_agent_predictions.py
```

Train the local 5-class Agent model:

```bash
python train_agent_5class.py
```

Quick test on the first few rows:

```bash
python run_agent_predictions.py --limit 5
```

Evaluate the Agent predictions:

```bash
python evaluate_agent_predictions.py \
  --predictions outputs/predictions/agent_no_pain_race_5class/predictions.csv
```

## Outputs

Prediction output:

```text
outputs/predictions/agent_no_pain_race_5class/
  predictions.csv
  prediction_summary.json
```

Evaluation output:

```text
outputs/evaluations/agent_esi_evaluation_<timestamp>/
  evaluation_summary.json
  tables/
    merged_evaluation_dataset.csv
    threshold_metric_point_estimates.csv
    Table_1_under_over_triage.csv
    Table_2_confusion_matrix.csv
```

## Notes

- This framework uses the no-pain-race feature set.
- The prediction column is `predicted_esi`, copied from the Agent's
  `corrected_pred` logic.
- The default truth column is raw `true_esi`.
- Cutoff metrics default to `ESI <= 1`, `ESI <= 2`, `ESI <= 3`, and
  `ESI <= 4`. In the 5-class target, `ESI <= 5` is all cases and has no
  negative class.
- sklearn version warnings are not handled here per current task scope.
