# Direct ESI Evaluation Benchmark

This folder contains the 10k ED triage benchmark pipeline that only evaluates
`Predicted ESI` against the raw cohort `acuity` column.

It does not modify the original cohort or the existing
`ED_Triage_Agent_Benchmark` / `evaluation` folders.

## Architecture

The previous 40-case flow had two separate responsibilities:

- `ED_Triage_Agent_Benchmark/`
  generated conversation sessions and wrote `predicted_esi` in a batch summary.
- `evaluation/evaluation.py`
  compared predicted ESI against true ESI and generated metrics.

This 10k flow keeps the same separation but removes the conversation layer:

1. `prepare_cases.py`
   reads the raw 10k cohort and writes a stable benchmark case file.
   `acuity` is renamed to `true_esi` for evaluation only.
2. `run_direct_esi_benchmark.py`
   sends each prepared case to the model once and writes `predicted_esi`.
   The model does not see `true_esi`.
3. `evaluate_esi_predictions.py`
   evaluates `predicted_esi` against `true_esi`.

## Input Data

Default raw cohort:

```bash
$TRIAGE_RAW_10K_COHORT
```

Note: the requested path `conort_10k.csv` was not present on disk; the available
file is `cohort_10k.csv`.

The raw file has 10,030 rows. There are duplicate `subject_id`/`hadm_id` pairs,
so this pipeline uses `case_index` as the stable evaluation key.

## Run

Prepare cases:

```bash
cd TriageAIEval/evaluation/plt_10k_direct_esi
python prepare_cases.py
```

Preview the direct benchmark prompt without calling the API:

```bash
python run_direct_esi_benchmark.py --dry-run --limit 1
```

Run a small API smoke test:

```bash
python run_direct_esi_benchmark.py --limit 5
```

Run the full 10k benchmark:

```bash
python run_direct_esi_benchmark.py \
  --run-dir outputs/benchmarks/10k_direct_esi \
  --workers 1 \
  --resume
```

Resume the same run after interruption:

```bash
python run_direct_esi_benchmark.py \
  --run-dir outputs/benchmarks/10k_direct_esi \
  --resume
```

Evaluate predictions:

```bash
python evaluate_esi_predictions.py \
  --predictions outputs/benchmarks/<run_id>/predictions.csv
```

Optional bootstrap uncertainty:

```bash
python evaluate_esi_predictions.py \
  --predictions outputs/benchmarks/<run_id>/predictions.csv \
  --n-boot 1000
```

## Outputs

Benchmark output:

```text
outputs/benchmarks/<run_id>/
  predictions.csv
  run_summary.json
```

Evaluation output:

```text
outputs/evaluations/esi_evaluation_<timestamp>/
  evaluation_summary.json
  tables/
    merged_evaluation_dataset.csv
    threshold_metric_point_estimates.csv
    Table_1_under_over_triage.csv
    Table_2_confusion_matrix.csv
    Table_3_bootstrap_uncertainty.csv   # only when --n-boot > 0
```

## Environment

The direct benchmark uses the same environment-variable conventions as the
existing benchmark:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`, `OPENAI_ENDPOINT`, `OPENAI_CHAT_ENDPOINT`,
  `OPENAI_API_BASE`, or `AZURE_OPENAI_ENDPOINT`
- `ED_TRIAGE_MODEL`, `OPENAI_MODEL`, `OPEN_CHAT_MODEL`,
  `OPENAI_DEPLOYMENT`, or `AZURE_OPENAI_DEPLOYMENT`
- `ED_TRIAGE_REASONING_EFFORT`
- `ED_TRIAGE_VERBOSITY`

Default model is `gpt-5.2`, matching the existing benchmark folder.
