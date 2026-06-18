# Project Architecture

TriageAIEval is organized around manuscript evaluation modules rather than historical development phases.

## Data Flow

```text
Restricted MIMIC-IV data and rPLT artifacts
        |
        v
Prepared case files and model inputs
        |
        +--> PLT conversation benchmark
        |       benchmarks/plt_conversation_benchmark/run_benchmark_chat.py
        |
        +--> rPLT demo / agent artifacts
        |       tools/rplt_agent_demo/server.py
        |
        +--> 10,030-case ESI classification
        |       evaluation/plt_10k_direct_esi/
        |       evaluation/rplt_10k_agent_esi/
        |       evaluation/paired_model_comparison/
        |       evaluation/figures/
        |
        +--> 40-vignette repeated-output stability
        |       simulation/vignette_40_case_20x/
        |
        +--> Rare disease simulation
                simulation/rare_cases/
                simulation/rare_disease_20x/
```

## Module Responsibilities

`benchmarks/plt_conversation_benchmark`

- Runs PLT as an LLM triage agent.
- Uses a patient-simulator prompt to answer from each case record.
- Saves structured JSON, Markdown transcripts, and batch summaries.

`tools/rplt_agent_demo`

- Hosts the rPLT patient-facing demo with a small Python HTTP server.
- Loads the restricted artifact bundle through `TRIAGE_RPLT_ARTIFACT_ROOT`.
- Separates question policy, ESI model adapter, suggestion mapping, and SBAR summary rendering.

`evaluation/plt_10k_direct_esi`

- Prepares the 10,030-case cohort.
- Runs direct non-conversational PLT ESI prediction.
- Evaluates predicted ESI against reference ESI.

`evaluation/rplt_10k_agent_esi`

- Runs or trains the local no-pain-race rPLT ESI model.
- Evaluates rPLT predictions against the same reference ESI.
- Uses `TRIAGE_PHASE8_V2_ROOT` for restricted external artifacts.

`evaluation/paired_model_comparison`

- Joins PLT and rPLT case-level evaluation tables by `case_index`.
- Computes paired percentage-point differences, bootstrap confidence intervals, and McNemar tests.

`evaluation/figures`

- Generates the manuscript classification confusion matrices and outcome bar plots.
- Reads merged evaluation tables through explicit paths or `TRIAGE_PLT_EVAL_TABLE` / `TRIAGE_RPLT_EVAL_TABLE`.

`simulation/vignette_40_case_20x`

- Repeats each 40-vignette PLT and rPLT workflow 20 times.
- Scores modal-category consistency for ESI and patient-facing recommendations.
- Scores diagnosis stability using BioClinicalBERT cosine similarity.

`simulation/rare_cases` and `simulation/rare_disease_20x`

- Run rare disease PLT/rPLT stress tests.
- Wrap the rare disease pipelines for 20-repeat stability scoring.

## Boundaries

This repository does not own:

- Raw MIMIC-IV source files.
- MIMIC-derived public-release-prohibited case CSVs.
- rPLT model binaries and phase artifacts.
- API credentials.
- Generated sessions, outputs, reports, or figures.

