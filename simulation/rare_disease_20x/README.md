# Rare Cases 20x Stability Experiment

This experiment reruns the same rare-case inputs through both rare-case
pipelines 20 times per case, then summarizes output stability across repeats.
Run PLT and rPLT separately because they use different model deployments.

The source rare-case inputs are not duplicated or modified. Each repeat calls the
existing pipelines with:

```text
rare_cases/data/rare_cases_benchmark.csv
```

Each repeat writes to an isolated output directory:

```text
rare_cases_20x/output_PLT_20x/repeat_01
rare_cases_20x/output_PLT_20x/repeat_02
...
rare_cases_20x/output_PLT_20x/repeat_20

rare_cases_20x/output_rPLT_20x/repeat_01
rare_cases_20x/output_rPLT_20x/repeat_02
...
rare_cases_20x/output_rPLT_20x/repeat_20
```

This avoids collisions in the original pipeline, which uses
`subject_id,hadm_id` as the case key.

## PLT Pipeline

PLT is the direct LLM pipeline. Configure the 5.2 deployment in a fresh shell,
then run only the PLT 20x wrapper.

```bash
cd TriageAIEval/simulation
```

Dry-run the PLT commands:

```bash
python \
  rare_cases_20x/scripts/run_20x_plt_pipeline.py \
  --dry-run
```

Run all 20 PLT repeats:

```bash
export OPENAI_API_KEY=YOUR_KEY_HERE
export OPENAI_CHAT_ENDPOINT=https://dhd-aihealth-oai01.openai.azure.com/openai/v1/
export OPENAI_ENDPOINT="$OPENAI_CHAT_ENDPOINT"
export OPEN_CHAT_MODEL=gpt-5.2-chat

python \
  rare_cases_20x/scripts/run_20x_plt_pipeline.py \
  --resume
```

The PLT wrapper skips Word report generation by default. Add `--with-report` if
you want a report inside each repeat directory.

For a one-case PLT smoke check:

```bash
python \
  rare_cases_20x/scripts/run_20x_plt_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --resume
```

After PLT repeats complete:

```bash
python \
  rare_cases_20x/scripts/compute_plt_stability_scores.py
```

PLT score outputs:

```text
rare_cases_20x/stability_scores_PLT/repeat_level_outputs.csv
rare_cases_20x/stability_scores_PLT/case_stability_scores.csv
rare_cases_20x/stability_scores_PLT/overall_stability_summary.json
```

The PLT score scaffold reports per-case agreement for:

- `predicted_esi`
- `suggestion_category`
- `primary_diagnosis`
- `differential_diagnoses`
- `generated_summary`

## rPLT Pipeline

rPLT is the rule-based pipeline. Configure the 4o deployment in a separate
fresh shell, then run only the rPLT 20x wrapper.

Dry-run the rPLT commands:

```bash
python \
  rare_cases_20x/scripts/run_20x_rplt_pipeline.py \
  --dry-run
```

Run all 20 rPLT repeats:

```bash
export OPENAI_CHAT_ENDPOINT=https://dhd-aihealth-oai01.openai.azure.com/openai/v1/
export OPENAI_ENDPOINT="$OPENAI_CHAT_ENDPOINT"
export OPENAI_API_KEY=YOUR_KEY_HERE
export OPEN_CHAT_MODEL=aihealth-openai-model4o

python \
  rare_cases_20x/scripts/run_20x_rplt_pipeline.py \
  --resume \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10
```

For a non-LLM rPLT smoke check:

```bash
python \
  rare_cases_20x/scripts/run_20x_rplt_pipeline.py \
  --repeat-start 1 \
  --repeat-end 2 \
  --stop-after predict \
  --resume
```

After rPLT repeats complete:

```bash
python \
  rare_cases_20x/scripts/compute_rplt_stability_scores.py
```

rPLT score outputs:

```text
rare_cases_20x/stability_scores_rPLT/repeat_level_outputs.csv
rare_cases_20x/stability_scores_rPLT/case_stability_scores.csv
rare_cases_20x/stability_scores_rPLT/overall_stability_summary.json
```

The rPLT score scaffold reports per-case agreement for:

- `corrected_pred`
- `final_patient_facing_suggestion`
- `Main Diagnosis`
- `Differential diagnosis`
- `AI generated summary`
