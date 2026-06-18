# 40 Cases 20x Conversation Stability Experiment

This experiment replaces the paused full 10k repeated-run stability experiment.
The collaborator request is limited to repeated-run stability on the 40 clinical
vignettes.

The experiment still runs the standard conversation workflow, because ESI,
patient-facing triage recommendation, primary diagnosis, and differential
diagnosis are conversation-derived in the standard PLT pipeline. The delivered
stability tables score ESI and patient-facing recommendation with exact-match
majority fractions:

- `predicted_esi`
- `patient_triage_recommendation`

Diagnosis stability is scored separately with BioClinicalBERT cosine
similarity:

- `primary_dx_cosine_*`: primary/main diagnosis only
- `all_dx_cosine_*`: primary/main diagnosis plus all differential diagnosis
  items, weighted equally with symmetric soft set matching

Conversation transcripts, SBAR summaries, and intermediate files are kept as
audit artifacts, not primary stability endpoints.

## Source Paths

PLT benchmark:

```text
TriageAIEval/benchmarks/plt_conversation_benchmark
TriageAIEval/benchmarks/plt_conversation_benchmark/data/cases_40_final.csv
```

rPLT phase8 no-pain-race branch:

```text
$TRIAGE_PHASE8_V2_ROOT
$TRIAGE_PHASE8_V2_ROOT/data/processed/model_input_for_tree_40cases_v2.csv
$TRIAGE_PHASE8_V2_ROOT/data/cases_40final.csv
$TRIAGE_PHASE8_V2_ROOT/models/no_pain_race
```

The current framework writes only under this experiment directory:

```text
TriageAIEval/simulation/vignette_40_case_20x
```

## Output Layout

PLT:

```text
output_PLT_20x/repeat_01/
output_PLT_20x/repeat_02/
...
output_PLT_20x/repeat_20/
stability_scores_PLT/
```

rPLT:

```text
output_rPLT_20x/repeat_01/
output_rPLT_20x/repeat_02/
...
output_rPLT_20x/repeat_20/
stability_scores_rPLT/
```

## Environment

Use the edtriage environment unless you have another environment with the same
packages:

```bash
python --version
```

LLM stages require:

```bash
export OPENAI_API_KEY=...
export OPENAI_ENDPOINT=...
export OPEN_CHAT_MODEL=...
```

`OPENAI_CHAT_ENDPOINT`, `OPENAI_BASE_URL`, `ED_TRIAGE_MODEL`, or
`OPENAI_MODEL` are also supported by the upstream scripts.

## Dry Runs

PLT command preview:

```bash
cd TriageAIEval/simulation/vignette_40_case_20x

python \
  scripts/run_20x_plt_conversation_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --resume \
  --dry-run
```

rPLT command preview:

```bash
python \
  scripts/run_20x_rplt_conversation_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --resume \
  --dry-run
```

## Smoke Runs

One PLT case, one repeat:

```bash
python \
  scripts/run_20x_plt_conversation_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --resume
```

One rPLT case, prediction only, no LLM:

```bash
python \
  scripts/run_20x_rplt_conversation_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --stop-after predict \
  --resume
```

One rPLT case through full conversation workflow:

```bash
python \
  scripts/run_20x_rplt_conversation_pipeline.py \
  --repeat-start 1 \
  --repeat-end 1 \
  --limit 1 \
  --resume \
  --llm-request-interval-seconds 8 \
  --rate-limit-cooldown-seconds 90 \
  --llm-max-retries 8
```

## Full Runs

Full PLT 20x:

```bash
python \
  scripts/run_20x_plt_conversation_pipeline.py \
  --resume
```

Full rPLT 20x:

```bash
python \
  scripts/run_20x_rplt_conversation_pipeline.py \
  --resume \
  --llm-request-interval-seconds 8 \
  --rate-limit-cooldown-seconds 90 \
  --llm-max-retries 8
```

## Stability Scores

PLT:

```bash
python \
  scripts/compute_plt_stability_scores.py
```

rPLT:

```bash
python \
  scripts/compute_rplt_stability_scores.py
```

Each scorer writes:

```text
repeat_level_outputs.csv
diagnosis_pairwise_similarity.csv
case_stability_scores.csv
overall_stability_summary.json
```

## Generate Reports

Generate the PLT Word report after PLT stability scores are available:

```bash
python \
  scripts/generate_40_cases_20x_report.py \
  --pipeline PLT
```

This writes:

```text
output_PLT_20x/40_cases_20x_PLT_report.docx
```

Generate the rPLT Word report after rPLT stability scores are available:

```bash
python \
  scripts/compute_rplt_stability_scores.py

python \
  scripts/generate_40_cases_20x_report.py \
  --pipeline rPLT
```

This writes:

```text
output_rPLT_20x/40_cases_20x_rPLT_report.docx
```

Use `--skip-appendix` to omit the all-repeat triage chat appendix.

## Important Notes

- PLT uses the upstream automated patient-simulator conversation benchmark.
- rPLT uses the `phase8_V2/models/no_pain_race` model branch for ESI
  prediction.
- The no-pain-race constraint applies to the rPLT prediction model features.
  The existing phase8 conversation builder may still use documented pain score
  to answer pain-severity follow-up questions. If the study requires excluding
  pain from the conversation itself, add a separate conversation-level ablation
  before running the final experiment.
- The 10k scripts are not used for this 40-case conversation experiment except
  as structural reference for repeat directories and stability scoring.
