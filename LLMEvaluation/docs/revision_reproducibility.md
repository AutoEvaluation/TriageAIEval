# Revision Reproducibility

## Analysis Coverage

Paths in this section are relative to the repository root.

| Manuscript or response analysis | Implementation and prompts |
| --- | --- |
| 10,030-case PLT and rPLT evaluation and paired statistics | `AutoEvaluation/code/evaluation/plt_10k_direct_esi/`, `rplt_10k_agent_esi/`, and `paired_model_comparison/` |
| ICPC-2 sensitivity | `AutoEvaluation/code/evaluation/icpc2_sensitivity/`, including its prompt files |
| Human scorecards and inter-rater analyses | `AutoEvaluation/code/clinician_and_student_eval/` |
| Reference-free and reference-based text metrics | `LLMEvaluation/code/triage_evaluation/auto_metrics/auto_metrics/auto_metrics.py` and `triage_evaluation.run_evaluation --mode auto` |
| Original GPT manuscript scorecards | `LLMEvaluation/code/triage_evaluation/llm_evaluator/evaluator_triage.py` and `prompt_triage.py` |
| Original GPT reference-free and separate-reference batch runs | `LLMEvaluation/code/triage_evaluation/analysis/run_external_llm_comparison.py` and `run_external_llm_gold_comparison.py` |
| Original GPT seven-run aggregation | `LLMEvaluation/code/scripts/run_original_gpt_repeated.py` and `triage_evaluation/analysis/repeated_evaluation.py` |
| Blockwise v5.2 GPT judge | `LLMEvaluation/code/scripts/run_llm_judge_v5_2.py` and `triage_evaluation/llm_evaluator/evaluator_triage_blockwise_v5_2.py` |
| Shared blockwise prompts | `LLMEvaluation/code/triage_evaluation/llm_evaluator/prompt_triage_blockwise_v5_2.py`, which imports the patient and summary templates from `prompt_triage_blockwise_v5_1.py` |
| Claude judge revision | `LLMEvaluation/code/scripts/run_claude_judge_v5_2_repeated.py` and `triage_evaluation/llm_evaluator/evaluator_triage_blockwise_claude_v5_2.py` |
| Claude/GPT correlations, means, sign test, direction agreement, and stability | `LLMEvaluation/code/scripts/analyze_claude_sensitivity.py` |
| Final radar plots and Spearman heatmaps | `LLMEvaluation/code/scripts/build_figure2_radar_profiles.py`, `build_figure4_spearman_heatmaps.py`, and `run_final_figures.py` |
| 40-vignette repeat stability | `AutoEvaluation/code/simulation/vignette_40_case_20x/` |
| Rare-disease and must-not-miss simulations | `AutoEvaluation/code/simulation/rare_cases/`, `rare_disease_20x/`, and `must_not_miss_20x/`, with triage and patient prompts in the benchmark and TriageAIDev repositories |
| Downstream outcome classification and ESI concordance | `AutoEvaluation/code/evaluation/downstream_outcomes/` |
| Final vignette age and full-source HPI distribution checks | `AutoEvaluation/code/evaluation/vignette_characteristics/summarize_vignettes.py` |

The runnable Python prompt modules are the prompt source for reproducing runs.
`LLMEvaluation/prompts/llm_judge_prompts.md` supplies the supplementary presentation.
The original two-perspective GPT prompts and the blockwise v5.2 prompts are retained
with their respective evaluators. Historical GPT CSVs do not record the exact
deployment identifier. The original evaluator defaults to `gpt-5.2-chat` and allows
the deployment to be set through the environment.

## Setup and Restricted Inputs

Use Python 3.9 or newer and install the root requirements. Set API credentials in
the environment before running an API evaluator. The scripts do not automatically
load `.env.local`. For local examples below, run commands from the repository root.

```bash
export PYTHONPATH="$PWD/LLMEvaluation/code${PYTHONPATH:+:$PYTHONPATH}"
export TRIAGE_EVAL_ROOT=/path/to/restricted/evaluation
```

The evaluation input directory contains `ehr_cases/<case_id>.txt`,
`external_ai_outputs/benchmark/<case_id>.txt`,
`external_ai_outputs/in_house/<case_id>.txt`, and
`gold_standard_outputs/{hpf,mahmoud}/<case_id>.txt`. Case IDs are hospital encounter
IDs. Each evaluator passes patient dialogue and clinician-facing output through
the existing extraction helpers in `dataset_utils.py`.

Automated metrics require the Hugging Face metric/model resources used by
`evaluate` and BERTScore, plus the scispaCy `en_core_sci_sm` model for medical-term
metrics. The metric code logs unavailable components. Check that every required
metric is available before reproducing the final comparisons.

## Original GPT Evaluation

```bash
python -m triage_evaluation.analysis.run_external_llm_comparison
python -m triage_evaluation.analysis.run_external_llm_gold_comparison
python LLMEvaluation/code/scripts/run_original_gpt_repeated.py \
  --ai-folder "$TRIAGE_EVAL_ROOT/external_ai_outputs/in_house" \
  --ehr-folder "$TRIAGE_EVAL_ROOT/ehr_cases" \
  --gold-folder "$TRIAGE_EVAL_ROOT/gold_standard_outputs/hpf" \
  --n-runs 7 --model gpt-5.2-chat --output-dir /path/to/repeated_hpf
```

Repeat the last command with the other reference folder to obtain its independent
scorecard. Omit `--gold-folder` for reference-free runs and choose the appropriate
AI output folder. The repeated runner writes per-dimension medians, means, minima,
maxima, raw scores, and population standard deviations. Failed runs are reflected
in `n_runs`, which should be checked against the requested seven runs. The original
Figure 4 implementation averages the separately anchored GPT scorecards by case ID.

## Claude Sensitivity Analysis

```bash
export ANTHROPIC_MODEL=claude-sonnet-4-6
python LLMEvaluation/code/scripts/run_claude_judge_v5_2_repeated.py \
  --root "$TRIAGE_EVAL_ROOT" --mode all --n-runs 7 \
  --output-dir /path/to/claude_results
python LLMEvaluation/code/scripts/analyze_claude_sensitivity.py \
  --source-root "$TRIAGE_EVAL_ROOT" \
  --claude-results /path/to/claude_results \
  --output-dir /path/to/sensitivity_analysis
```

The Claude runner uses three modes, comprising PLT reference-free, rPLT
reference-free, and rPLT reference-based. Each case-run comprises three API calls
for the patient, clinical-outcome, and summary blocks. Thus the 840 reported
evaluations denote case-runs, comprising 2,520 successful block calls before any
retries. The output allowance is 4096 tokens per block call. Temperature is omitted
from the API request. The two available clinician references are combined in the
reference-based clinical prompts. The patient block uses dialogue only.

The analysis verifies all 40 IDs in each mode, seven runs, all 12 scores, unique
case-run records, and exact agreement between raw-run medians and aggregated
scores. It uses these existing input files for the GPT and human comparators.

- `human_scores_average_llm_benchmark.csv` and `human_scores_average_ihai.csv`
- `Average Scores Student LLM  - Sheet1.csv` and `Average Scores Student IHAI - Sheet1.csv`
- `case_hadm_mapping.csv`, whose row order maps the non-clinician scorecards
- `benchmark_llm_eval_results.csv` and `in_house_llm_eval_results.csv`
- `in_house_llm_eval_results_hpf.csv` and `in_house_llm_eval_results_mahmoud.csv`

Signed Spearman correlations are calculated across cases for corresponding
dimensions. Mean absolute correlations summarize 12 clinician-rated and five
non-clinician-rated dimensions. User trust is excluded. Undefined correlations
from constant scores are excluded from the aggregate and the defined-dimension
count is reported. Exported exploratory P values are unadjusted.

The exact two-sided paired sign test compares each case's mean across 12 median
scores, excluding tied pairs. Across-run stability uses population SD (`ddof=0`)
and flags case-dimensions with SD greater than 0.5. These calculations reproduce
the revision statistics of 38 PLT-higher cases, one rPLT-higher case, one tie,
mean paired difference 0.8, mean SD approximately 0.127, and 9 of 1,440 unstable
case-dimensions. Reference presentation differs between the original GPT and
Claude protocols and should be described when reporting their comparison.

## Downstream Outcomes

```bash
python AutoEvaluation/code/evaluation/downstream_outcomes/extract_downstream_outcomes.py \
  --data-dir /path/to/outcome_inputs --output-dir /path/to/outcome_results
python AutoEvaluation/code/evaluation/downstream_outcomes/analyze_esi_concordance.py \
  --input /path/to/outcome_results/downstream_outcomes_encounter_level.csv \
  --esi-column acuity --label mimic_esi --output-dir /path/to/concordance
```

The data directory contains `cohort_10k.csv`, plus `edstays_cohort.csv`,
`admissions_cohort.csv`, and `icustays_cohort.csv`. Full `edstays.csv.gz`,
`admissions.csv.gz`, and `icustays.csv.gz` can be used when the corresponding
cohort table is absent. The study cohort supports `stay_id` or `hadm_id` linkage.
`stay_id` linkage is preferable for encounters discharged home.

Death has first priority and reflects ED disposition or linked in-hospital
mortality. ICU duration is summed within admission, using timestamps and `los`
as a fallback. Short ICU stay means 0-7 completed days, corresponding to less
than 192 hours. Prolonged stay starts at 192 hours. Missing ICU durations remain
unclassified when no higher-priority outcome applies. The prespecified mapping
CSV assigns death and prolonged ICU stay to ESI 1-2, short ICU stay to 2-3,
hospitalization without ICU to 3-4, and discharge home to 4-5. This is the study's
outcome-concordance mapping. Other dispositions can remain unclassified.

## Vignette Characteristics

```bash
python AutoEvaluation/code/evaluation/vignette_characteristics/summarize_vignettes.py \
  --mapping "$TRIAGE_EVAL_ROOT/case_hadm_mapping.csv" \
  --source-csv /path/to/selected_cases_by_group_final.csv \
    /path/to/selected_cases_esi45_supplement.csv \
  --output-dir /path/to/vignette_characteristics
```

The two source CSVs together cover the final 40 encounters. The script checks
membership and conflicting HPI text, counts whitespace-delimited words, uses
linearly interpolated quartiles, and exports summaries, Shapiro-Wilk tests,
histograms, and Q-Q plots. It reproduces age median 55.5 (IQR 33.5-68.0) and
full-source HPI median 332 (IQR 244.5-371.25 before rounding), range 108-585.
The full-source HPI measure precedes simulator truncation. Pain reporting was
removed from the revised manuscript, so the published final-characteristics
workflow includes age and source HPI.

## Release Boundaries

Offline regression checks can be run from the repository root.

```bash
python -m unittest discover -s LLMEvaluation/code/tests -v
```

The checks exercise prompt rendering, incomplete-score rejection, combined
references, seven-run medians, the ICU duration boundary, and death priority
using synthetic inputs. No API requests are made by the tests.

Only code, prompt templates, configuration examples, and the prespecified outcome
mapping are released in this update. Restricted source cases, human ratings,
AI outputs, clinician references, credentials, and generated case-level results
are external inputs. The development repository retains MIMIC gathering and
triage-generation code. The evaluation repository retains the analysis entry points.
