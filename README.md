# TriageAIEval

Evaluation code for the SAFE-Triage manuscript workflows comparing prompted LLM triage (PLT) and rule-augmented prompted LLM triage (rPLT).

This directory is a curated, GitHub-ready copy of the manuscript-relevant code from the working project. It intentionally excludes exploratory Ada/MIMIC experiments, raw or derived MIMIC-IV patient-level data, generated sessions, model binaries, reports, and output tables.

## Repository Layout

```text
TriageAIEval/
  benchmarks/
    plt_conversation_benchmark/     # PLT automated patient-simulator benchmark
  tools/
    rplt_agent_demo/                # rPLT patient-facing demo server
  evaluation/
    plt_10k_direct_esi/             # PLT 10,030-case direct ESI benchmark
    rplt_10k_agent_esi/             # rPLT 10,030-case agent ESI evaluation
    paired_model_comparison/        # Paired PLT vs rPLT manuscript statistics
    figures/                        # Manuscript ESI classification figures
  simulation/
    vignette_40_case_20x/           # 40-vignette repeated-output stability
    rare_cases/                     # Rare disease single-run PLT/rPLT pipelines
    rare_disease_20x/               # Rare disease 20-repeat stability wrappers
  docs/
    ARCHITECTURE.md
    DATA_AND_ARTIFACTS.md
    CODE_SELECTION.md
```

## Setup

Use Python 3.11 or newer. Install the shared dependencies:

```bash
cd TriageAIEval
python -m pip install -r requirements.txt
cp .env.example .env.local
```

Fill `.env.local` with local API and artifact paths. The most important variables are:

```bash
OPENAI_API_KEY=...
OPENAI_ENDPOINT=...
OPEN_CHAT_MODEL=...
TRIAGE_RAW_10K_COHORT=/path/to/cohort_10k.csv
TRIAGE_PHASE8_V2_ROOT=/path/to/phase8_V2
TRIAGE_RPLT_ARTIFACT_ROOT=/path/to/rplt_demo_artifacts
```

Patient-level MIMIC-IV data and derived case files are not included. See `docs/DATA_AND_ARTIFACTS.md`.

## Main Workflows

Run the 40-vignette PLT conversation benchmark:

```bash
python benchmarks/plt_conversation_benchmark/run_benchmark_chat.py \
  --mode auto-batch \
  --cases-csv benchmarks/plt_conversation_benchmark/data/cases_40_final.csv \
  --resume
```

Prepare and run the PLT 10,030-case direct ESI benchmark:

```bash
python evaluation/plt_10k_direct_esi/prepare_cases.py
python evaluation/plt_10k_direct_esi/run_direct_esi_benchmark.py --limit 5
python evaluation/plt_10k_direct_esi/evaluate_esi_predictions.py \
  --predictions evaluation/plt_10k_direct_esi/outputs/benchmarks/<run_id>/predictions.csv
```

Run rPLT 10,030-case predictions and evaluation:

```bash
python evaluation/rplt_10k_agent_esi/run_agent_predictions.py
python evaluation/rplt_10k_agent_esi/evaluate_agent_predictions.py \
  --predictions evaluation/rplt_10k_agent_esi/outputs/predictions/agent_no_pain_race_5class/predictions.csv
```

Run paired PLT vs rPLT manuscript statistics:

```bash
python evaluation/paired_model_comparison/run_paired_model_comparison.py \
  --plt evaluation/plt_10k_direct_esi/outputs/evaluations/<plt_eval_id>/tables/merged_evaluation_dataset.csv \
  --rplt evaluation/rplt_10k_agent_esi/outputs/evaluations/<rplt_eval_id>/tables/merged_evaluation_dataset.csv
```

Run the 40-vignette repeated-output stability wrappers:

```bash
cd simulation/vignette_40_case_20x
python scripts/run_20x_plt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
python scripts/run_20x_rplt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
```

Run rare disease simulation wrappers:

```bash
cd simulation/rare_disease_20x
python scripts/run_20x_plt_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
python scripts/run_20x_rplt_pipeline.py --repeat-start 1 --repeat-end 1 --debug-limit 1 --dry-run
```

## Notes

- `ada_mimic_task`, `behavioral_cloning`, `run_conversation`, `features_mimic4`, `nlp_process`, and other exploratory/development folders were not copied.
- LLM-as-judge and scorecard-aligned metric scripts are collaborator-owned components and are expected to live in a separate repository, not in this curated PLT/rPLT evaluation code release.
- This folder has not been uploaded to GitHub.
