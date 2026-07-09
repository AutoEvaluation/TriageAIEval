# PLT 10,030-Case Direct ESI Benchmark

This module evaluates prompted LLM triage (PLT) by asking the model for a direct
ESI prediction for each case in the restricted 10,030-case cohort.

## Flow

```text
restricted cohort CSV
      |
      v
prepare_cases.py
      |
      v
run_direct_esi_benchmark.py
      |
      v
evaluate_esi_predictions.py
```

`prepare_cases.py` reads the raw cohort and writes a stable benchmark case file.
The reference `acuity` value is renamed to `true_esi` for evaluation only and is
not shown to the model.

## Input

```bash
export TRIAGE_RAW_10K_COHORT=/path/to/cohort_10k.csv
```

The raw file has 10,030 rows. Because duplicate `subject_id`/`hadm_id` pairs may
exist, this pipeline uses `case_index` as the stable evaluation key.

## Run

```bash
python prepare_cases.py
python run_direct_esi_benchmark.py --limit 5
python evaluate_esi_predictions.py \
  --predictions outputs/benchmarks/<run_id>/predictions.csv
```

Generated case files, predictions, and evaluation outputs are not committed.
