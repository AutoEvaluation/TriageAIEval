# Must-not-miss simulation (12 cases, 20 repeats per tool)

Code for the must-not-miss stress test reported in the Simulation evaluation
section of the SAFE-Triage manuscript: 4 acute ischemic stroke, 4 pulmonary
embolism and 4 acute myocardial infarction cases, each run 20 times with PLT
and with rPLT (240 case runs per tool, 480 in total).

## What is reused and what is new

The simulation runs the pipelines already released in this repository without
modification. This directory adds only the case preparation, the per-repeat
launcher with its fixed parameters, API metadata tracing, output validation
and the scoring wrapper.

| Step | Code |
|---|---|
| PLT conversation and outputs | `../../benchmarks/plt_conversation_benchmark/run_benchmark_chat.py` |
| rPLT conversation and outputs | `../vignette_40_case_20x/scripts/run_rplt_conversation_pipeline.py` with `../rare_cases/scripts/run_rare_cases_agent_pipeline.py` |
| Repeated-output stability scores | `../rare_disease_20x/scripts/compute_plt_stability_scores.py`, `compute_rplt_stability_scores.py`, `diagnosis_similarity.py` |

## Contents

```text
must_not_miss_20x/
  experiment_manifest.example.json    # manifest fields read by the scripts
  scripts/
    extract_selected_cases.py         # pull the 12 selected admissions from MIMIC-IV extracts
    apply_patient_knowledge_edits.py  # restrict case text to what a patient could report
    run_one_repeat.py                 # one repeat of one tool, fixed parameters
    run_repeat.sbatch                 # Slurm array wrapper for run_one_repeat.py
    trace_pipeline_v2.py              # records request and response metadata only
    validate_plt_outputs.py           # structural checks on PLT sessions
    validate_rplt_repeat.py           # structural checks on rPLT stage outputs
    classify_plt_errors.py            # counts recorded API error categories
    finalize_scores.py                # gates complete repeats, then runs the stability scorers
  inputs/  runs/  scores/             # restricted or generated, not committed
```

## Models and parameters

Both tools requested the `gpt-5.2-chat` deployment for every LLM step,
including the rPLT patient simulator and text generation. The provider returned
the identifier `gpt-5.2-chat` for PLT and `gpt-chat-latest` for rPLT; these
identifiers do not establish that the same model snapshot served both tools.

| Tool | Parameters fixed in `run_one_repeat.py` |
|---|---|
| PLT | `--mode auto-batch --max-auto-turns 16 --min-question-turns 10 --target-question-turns-low 12 --target-question-turns-high 16` |
| rPLT | `--limit 12 --stop-after diagnosis --llm-request-interval-seconds 8 --rate-limit-cooldown-seconds 90 --llm-max-retries 8` |

In rPLT the predicted ESI level comes from the fixed statistical model and the
structured case variables, so it does not vary across repeats.

## Case preparation

1. `extract_selected_cases.py selection.json output.json` reads the 12
   selected admissions from credentialed MIMIC-IV extracts. Set
   `TRIAGE_MIMIC_CASESELECTION_DIR` and `TRIAGE_MIMIC_ED_TRIAGE_CSV` first.
2. The case text shown to both tools was limited to information a patient
   could report at ED triage. Results not documented as disclosed to the
   patient, clinician observations and later care were withheld; established
   history and symptoms the patient experienced were kept.
   `apply_patient_knowledge_edits.py` applies the reviewed edits. Each edit
   must match the source text exactly once and may only retain or remove source
   words, so no clinical content is added. The reported run applied 47 edits
   affecting 9 of the 12 cases.
3. Both tools read the same prepared case file. The rPLT model matrix is built
   from that file with the existing rare-case feature rules.

The selection file, the edit files and the prepared cases contain
MIMIC-IV-derived text and are not committed.

## Running

Copy `experiment_manifest.example.json` to
`<experiment>/experiment_manifest.json`, fill in the input paths and their
SHA-256 hashes, and place the prepared inputs inside the experiment directory.
API credentials are read from the environment by the pipelines.

```bash
export TRIAGE_EXPERIMENT=/path/to/experiment
export TRIAGE_CODE=$PWD/scripts
export TRIAGE_RPLT_EVAL_ARTIFACT_ROOT=/path/to/rplt_evaluation_artifacts
export TRIAGE_BERT_PATH=/path/to/Bio_ClinicalBERT

# One repeat, or all 20 as a Slurm array
python scripts/run_one_repeat.py --experiment "$TRIAGE_EXPERIMENT" --pipeline PLT --repeat 1
sbatch --array=1-20 scripts/run_repeat.sbatch PLT
sbatch --array=1-20 scripts/run_repeat.sbatch rPLT

# Validate all repeats, then compute stability scores
python scripts/finalize_scores.py --experiment "$TRIAGE_EXPERIMENT" --pipeline all
```

`run_one_repeat.py` writes each repeat to
`<experiment>/runs/{PLT,rPLT}_20x/repeat_NN/` and validates it.
`finalize_scores.py` writes scores to `<experiment>/scores/{PLT,rPLT}_20x/`.

## How the reported results were derived

The stability scorers report, for each case, the most frequent ESI level across
the 20 repeats. The manuscript compares this modal ESI level with the recorded
ESI level and describes differences as undertriage or overtriage. Diagnostic
recognition is the number of outputs in which the target condition was the
primary diagnosis. These summaries are descriptive.

All 480 completed case runs were kept. No case run was removed or rerun because
of its content; retries were made only for runs that did not complete for
technical reasons.

Events recorded during the reported run:

- PLT: 21 failed API attempts, leading to fallback turns in 12 case runs, and
  rule warnings in 150 case runs, almost all about question form.
- rPLT: 41 completions in core chief complaint confirmations were stopped by
  the provider content filter and were saved as "no". A filtered response
  cannot be distinguished from a valid denial in the saved output.

## Differences from the code as run

Only site-specific settings were changed for release. Absolute cluster paths
were replaced with paths relative to this repository and with environment
variables, and the site-specific step that selected API credentials for each
tool was removed from `run_one_repeat.py`. Slurm job chaining, progress
monitoring, input freezing checks tied to the cluster, and Word report
formatting are not included. No simulation or scoring logic was changed.
