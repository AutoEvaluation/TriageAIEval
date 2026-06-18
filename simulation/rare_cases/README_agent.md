# Rare Cases Agent Pipeline

This document is for the rare-cases Agent experiment under:

```text
TriageAIEval/simulation/rare_cases
```

The pipeline mirrors only the `phase8_V2` `no_pain_race` Agent branch:

```text
$TRIAGE_PHASE8_V2_ROOT
```

All outputs are written under:

```text
rare_cases/output_Agent
```

Generated Agent files include `_Agent` in their file names.

## Environment

Use the `edtriage` Python environment:

```bash
cd TriageAIEval

export OPENAI_CHAT_ENDPOINT=https://dhd-aihealth-oai01.openai.azure.com/openai/v1/
export OPENAI_ENDPOINT="$OPENAI_CHAT_ENDPOINT"
export OPENAI_API_KEY=YOUR_KEY_HERE
export OPEN_CHAT_MODEL=aihealth-openai-model4o
```

`OPENAI_ENDPOINT` is set to the same value for compatibility with scripts that
expect the older variable name.

## Current Resume Command

The current `output_Agent` directory already has complete Stage 1-3 outputs:

```text
rare_cases/output_Agent/model_input_for_tree_Agent.csv
rare_cases/output_Agent/validate_no_pain_race_Agent/case_predictions_Agent.csv
rare_cases/output_Agent/patient_suggestion_Agent/patient_suggestions_Agent.csv
```

Resume from the first missing stage. This skips complete Stage 1-3 outputs and
continues at Stage 4 conversation generation. Stage 4 now checkpoints after each
case by appending/updating:

```text
rare_cases/output_Agent/conversation_Agent/non_conversation_xcc_Agent.csv
rare_cases/output_Agent/conversation_Agent/conversation_log_Agent.csv
```

If the job is interrupted by walltime or API rate limits, rerun the same
`--resume` command. Completed Stage 4 case rows are reused.

```bash
cd TriageAIEval

LOG=rare_cases/output_Agent/run_Agent_resume_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python \
  simulation/rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --resume \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10 \
  2>&1 | tee -a "$LOG"
```

If Azure/OpenAI still returns `429` / `too_many_requests`, rerun the same resume
command with slower settings:

```bash
PYTHONUNBUFFERED=1 python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --resume \
  --llm-request-interval-seconds 30 \
  --rate-limit-cooldown-seconds 300 \
  --llm-max-retries 12 \
  2>&1 | tee -a "$LOG"
```

## Safer Two-Step Resume

For debugging, first stop after conversation generation. This is the preferred
way to recover the current run because Stage 4 is the heaviest step and is now
case-checkpointed:

```bash
LOG=rare_cases/output_Agent/run_Agent_resume_conversation_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --resume \
  --stop-after conversation \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10 \
  2>&1 | tee -a "$LOG"
```

Then run the remaining SBAR and diagnosis stages:

```bash
LOG=rare_cases/output_Agent/run_Agent_resume_remaining_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --resume \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10 \
  2>&1 | tee -a "$LOG"
```

## Full Run From Scratch

Use this only when intentionally rebuilding all outputs. It will re-call the API
for patient suggestions and later stages:

```bash
LOG=rare_cases/output_Agent/run_Agent_full_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10 \
  2>&1 | tee -a "$LOG"
```

## Debug Subset Runs

Production runs should process the full rare-case input file. The old `--limit`
option is intentionally disabled so accidental truncated outputs fail fast.

For a deliberate smoke test only, use `--debug-limit`:

```bash
LOG=rare_cases/output_Agent/run_Agent_debug_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --debug-limit 1 \
  --stop-after conversation \
  --llm-request-interval-seconds 20 \
  --rate-limit-cooldown-seconds 180 \
  --llm-max-retries 10 \
  2>&1 | tee -a "$LOG"
```

## Non-API Checks

Run preparation and model prediction only:

```bash
python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --stop-after predict
```

Run patient suggestions without GPT disambiguation:

```bash
python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --stop-after suggest \
  --suggestion-fallback-only
```

## Progress Checks

Follow the active log:

```bash
tail -f "$LOG"
```

Check whether a pipeline process is still running:

```bash
ps -u "$USER" -o pid,etime,stat,cmd | rg 'run_rare_cases_agent_pipeline|rare_cases/output_Agent'
```

List generated Agent outputs:

```bash
find rare_cases/output_Agent -maxdepth 4 -type f | sort
```

Expected final stage outputs:

```text
rare_cases/output_Agent/conversation_Agent/non_conversation_xcc_Agent.csv
rare_cases/output_Agent/conversation_Agent/conversation_log_Agent.csv
rare_cases/output_Agent/sbar_Agent/phase8v2_sbar_summaries_Agent.csv
rare_cases/output_Agent/final_tables_Agent/final_case_table_Agent.csv
rare_cases/output_Agent/diagnosis_Agent/case_diagnoses_Agent.csv
rare_cases/output_Agent/diagnosis_Agent/final_case_table_for_review_Agent.csv
```

## Generate Word Report

After `final_case_table_for_review_Agent.csv` exists:

```bash
python \
  $TRIAGE_PHASE8_V2_ROOT/scripts/export_cases_to_docx.py \
  --input-csv rare_cases/output_Agent/diagnosis_Agent/final_case_table_for_review_Agent.csv \
  --output-docx rare_cases/output_Agent/Rare_Cases_Agent_Report.docx
```

## Why Agent/API Is Slower Than Benchmark

The Agent pipeline is slower mostly because it is not the same workload as the
benchmark pipeline.

1. The direct benchmark makes one direct ESI prediction call per case. The Agent
   pipeline has multiple LLM stages: patient suggestion selection, conversation
   generation, SBAR generation, main diagnosis, and differential diagnosis.

2. Stage 4 conversation generation is the heaviest step. It runs one case at a
   time and writes case-level checkpoints, so interrupted jobs can resume from
   the first missing case row. The original
   `phase8_V2` conversation module makes many small LLM calls per case, including
   hypertension/diabetes grounding checks, chief-complaint normalization,
   grounded question answering, question rewriting, and additional question
   generation.

3. The Agent prompts and outputs are longer. It generates full conversation logs,
   clinician-facing SBAR text, and diagnosis text, while the benchmark mainly
   asks for a compact ESI prediction.

4. Azure/OpenAI rate limits are usually enforced by deployment quota, RPM, and
   TPM, not only model name. `aihealth-openai-model4o` can still be slower or
   more likely to hit `429` if the deployment has low quota or is shared by other
   jobs.

5. Retries make the wall time longer by design. On `429`, this runner sleeps and
   retries instead of failing immediately. This looks like "stuck", but it is the
   intended cooldown behavior.

6. Before `--resume` was added, rerunning after interruption restarted Stage 3
   and re-called the API for already completed patient suggestions. That wasted
   quota and made repeated `429` more likely. Use `--resume` for all continuation
   runs.

7. The local model stages are fast. The wall-time bottleneck is almost entirely
   remote LLM calls plus rate-limit cooldown, not sklearn prediction or local CSV
   processing.
