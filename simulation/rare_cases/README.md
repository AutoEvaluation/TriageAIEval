# Rare Cases Benchmark Wrapper

This folder adapts the existing `ED_Triage_Agent_Benchmark` pipeline to the
rare-case source document.

## Feasibility

This is feasible without modifying the benchmark runner. The benchmark already
supports custom `--cases-csv` and `--output-dir` values. The only required
adapter is a DOCX-to-CSV conversion step because the rare-case data currently
lives in `data/rare_disease cases.docx`, while the benchmark runner expects the
same CSV schema used by `ED_Triage_Agent_Benchmark/data/cases_40_final.csv`.

The converter maps the current DOCX labels into benchmark columns:

- `Subject_ID` to `Subject ID`
- `hadm_ID` to `HADM ID`
- `Sex` to `Gender`
- `Pain level` to `Pain Score`
- `Complaint summary` to `HPI`
- `Triage level` to numeric `ESI Level`
- disease section heading `TTP` or `MG` to `Complaint Group`

The discharge diagnosis fields are kept in the converted CSV for audit, but are
not passed into the simulated patient context by the benchmark runner.

## Outputs

By default all benchmark artifacts are written under:

```bash
rare_cases/output
```

Expected files after a successful run:

- session `.json` files
- session `.md` transcripts
- `batch_summary_*.csv`
- `Rare_Cases_Report.docx`

## Commands

From the project root:

```bash
cd TriageAIEval
```

Convert the rare-case DOCX to benchmark CSV only:

```bash
python simulation/rare_cases/scripts/convert_rare_docx_to_cases_csv.py
```

Run a one-case smoke test:

```bash
export OPENAI_API_KEY=...
python simulation/rare_cases/scripts/run_rare_cases_benchmark.py --mode auto-batch --limit 1
```

Run the full rare-case batch and generate the report:

```bash
export OPENAI_API_KEY=...
python rare_cases/scripts/run_rare_cases_benchmark.py --mode auto-batch --resume
```

If the run reaches report generation and fails with
`ModuleNotFoundError: No module named 'docx'`, use a Python environment that has
`python-docx` installed for the report step:

```bash
python rare_cases/scripts/run_rare_cases_benchmark.py \
  --mode auto-batch \
  --resume \
  --report-python /usr/bin/python
```

To run the benchmark first and generate the Word report later:

```bash
python rare_cases/scripts/run_rare_cases_benchmark.py --mode auto-batch --resume --skip-report
```

Run one selected rare case:

```bash
python rare_cases/scripts/run_rare_cases_benchmark.py --mode auto-case --hadm-id 21937044
```

Regenerate the Word report from existing markdown sessions:

```bash
python rare_cases/scripts/generate_rare_cases_report.py \
  --sessions-dir rare_cases/output \
  --output-path rare_cases/output/Rare_Cases_Report.docx
```

Print the benchmark and report commands without calling the API:

```bash
python rare_cases/scripts/run_rare_cases_benchmark.py --dry-run
```

## Agent Pipeline

The rare-case Agent pipeline mirrors the `phase8_V2` `no_pain_race` branch only.
It uses the original saved models from:

```text
$TRIAGE_PHASE8_V2_ROOT/models/no_pain_race
```

Outputs are written under `rare_cases/output_Agent`, and generated files include
`_Agent` in their names.

Run non-LLM preparation and no-pain/race model prediction:

```bash
python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --stop-after predict
```

Run the full Agent pipeline:

```bash
export OPENAI_API_KEY=...
export OPENAI_CHAT_ENDPOINT=https://dhd-aihealth-oai01.openai.azure.com/openai/v1/
export OPENAI_ENDPOINT="$OPENAI_CHAT_ENDPOINT"
export OPEN_CHAT_MODEL=aihealth-openai-model4o

python \
  rare_cases/scripts/run_rare_cases_agent_pipeline.py \
  --llm-request-interval-seconds 10 \
  --rate-limit-cooldown-seconds 90 \
  --llm-max-retries 8
```

If Azure/OpenAI returns `429` / `too_many_requests`, increase
`--llm-request-interval-seconds` to 15-20 and rerun with the same output path.

Main outputs:

- `rare_cases/output_Agent/model_input_for_tree_Agent.csv`
- `rare_cases/output_Agent/validate_no_pain_race_Agent/case_predictions_Agent.csv`
- `rare_cases/output_Agent/patient_suggestion_Agent/patient_suggestions_Agent.csv`
- `rare_cases/output_Agent/conversation_Agent/conversation_log_Agent.csv`
- `rare_cases/output_Agent/sbar_Agent/phase8v2_sbar_summaries_Agent.csv`
- `rare_cases/output_Agent/final_tables_Agent/final_case_table_Agent.csv`
- `rare_cases/output_Agent/diagnosis_Agent/final_case_table_for_review_Agent.csv`
