# ICPC-2 chief complaint sensitivity analysis

Code for the ICPC-2 sensitivity analysis reported in Supplementary Information
A.6 of the SAFE-Triage manuscript. The analysis asks whether replacing the
chief complaint representation with ICPC-2 codes changes ESI classification in
the 10,030-case analysis. It is a direct, non-conversational ESI
classification; no simulated patient conversation is run.

## Design

| Tool | Control arm | ICPC-2 arm |
|---|---|---|
| PLT | Raw free-text chief complaint (the manuscript 10,030-case run) | ICPC-2 code plus official rubric in place of the chief complaint text |
| rPLT | Original chief complaint CUI indicators | Chief complaint CUI indicators replaced by ICPC-2 indicators; HPI CUI indicators, LLM-derived features and base features unchanged |

- PLT model: `gpt-5.2-chat`, with the same runner and system prompt as the
  manuscript 10,030-case run (`../plt_10k_direct_esi/`).
- rPLT: both arms are retrained with the same seed, split and feature search
  using `../rplt_10k_agent_esi/train_agent_5class.py`, then all 10,030 rows are
  predicted with `../rplt_10k_agent_esi/run_agent_predictions.py`.
- The reference ESI level is never present in a PLT model input. It is kept in
  a separate gold key used only for evaluation.

Outcome definitions (ESI 1 is most urgent):

```text
Exact:       predicted == reference
Acceptable:  predicted == reference OR predicted == reference - 1
Undertriage: predicted > reference
Overtriage:  predicted < reference
```

## Contents

```text
icpc2_sensitivity/
  Makefile                      # one target per step
  config/experiment.json        # frozen definitions, seeds and required inputs
  prompts/
    direct_esi_system_prompt.md               # identical to ../plt_10k_direct_esi/prompts/
    icpc2_cleanup_system_prompt.txt           # optional blinded mapping audit
    icpc2_cleanup_user_prompt_template.txt
  scripts/
    prepare_plt_inputs.py       # label-free raw and ICPC-2 PLT inputs plus gold key
    validate_framework.py       # row alignment, codebook validity, label leakage checks
    run_icpc2_llm_review.py     # optional blinded LLM audit of the mapping
    apply_icpc2_llm_review.py
    rebuild_icpc_cases.py
    prepare_rplt_icpc_matrix.py # rPLT matrix with ICPC-2 indicators
    evaluate_esi_manuscript.py  # exact, acceptable, undertriage, overtriage
    compare_representation_arms.py        # paired bootstrap CIs and McNemar tests
    analyze_plt_representation_shift.py   # prediction shift by reference ESI level
    check_plt_status.py
    freeze_manifest.py          # hashes and environment versions
  data/                         # restricted inputs, not committed
  outputs/                      # generated, not committed
```

## Restricted inputs

None of the inputs are committed. Place them under `data/` or point to them
with the variables below.

| Input | Location or variable |
|---|---|
| Prepared 10,030 cases | `data/source/cases_10k_prepared.csv` |
| Cases joined to ICPC-2 codes, and gold key | `data/frozen/cases_10k_icpc2_prepared_draft.csv`, `data/frozen/cases_10k_gold_key.csv` |
| ICPC-2e v7.0 short-title codebook (obtain from WONCA/WHO) | `data/icpc/icpc-2e-v7.0-shorttitle-csv.txt` |
| Manuscript PLT predictions | `TRIAGE_HIST_PLT_PREDICTIONS` |
| Manuscript rPLT predictions | `TRIAGE_HIST_RPLT_PREDICTIONS` |
| rPLT baseline model matrix | `TRIAGE_RPLT_BASE_MATRIX` |
| rPLT baseline retained features | `TRIAGE_RPLT_BASE_KEPT_XU` |
| Feature to CEDIS mapping | `TRIAGE_FEATURE_CEDIS_MAP` |
| Structured 10,030-case matrix | `TRIAGE_STRUCTURED_10K_MATRIX` |
| 10,030-case cohort with CUIs | `TRIAGE_COHORT_10K_CUIS` |

The chief complaint to ICPC-2 mapping was produced with a codebook-constrained,
LLM-assisted rule set. The rule set and the mapping table contain terms taken
from MIMIC-IV-ED chief complaint text and are not released; the analysis starts
from the cases already joined to ICPC-2 codes.

## Running

API credentials are read from the environment (`OPENAI_API_KEY`, and
`OPENAI_ENDPOINT` or `OPENAI_BASE_URL` with `OPENAI_DEPLOYMENT` where a
deployment is used). They are never written to this directory.

```bash
# 1. Validate inputs and reproduce the manuscript metrics from saved predictions
make validate
make historical-eval

# 2. PLT: inspect the first prompt without an API call, then run the ICPC-2 arm
make plt-smoke
make plt-icpc WORKERS=1
make plt-eval
make plt-compare

# 3. rPLT: build the ICPC-2 matrix, retrain both arms, predict, evaluate, compare
make rplt-matrix
make rplt-control
make rplt-icpc
make rplt-eval
make rplt-compare

# 4. Freeze hashes and environment versions
make freeze
```

`make historical-eval` should reproduce the manuscript values before any new
run is started:

| Tool | Exact | Acceptable | Undertriage | Overtriage |
|---|---:|---:|---:|---:|
| PLT | 57.47% | 86.12% | 13.07% | 29.46% |
| rPLT | 42.84% | 67.20% | 29.77% | 27.39% |

## Reported results

Of the 10,030 cases, 10,015 were assigned an ICPC-2 code.

| Tool | Metric | Control | ICPC-2 | Difference, pp | Paired 95% CI, pp |
|---|---|---:|---:|---:|---:|
| PLT | Exact | 57.468% | 60.060% | +2.592 | 1.456 to 3.719 |
| PLT | Acceptable | 86.122% | 71.924% | -14.197 | -14.935 to -13.470 |
| PLT | Undertriage | 13.071% | 27.637% | +14.566 | 13.858 to 15.294 |
| PLT | Overtriage | 29.462% | 12.303% | -17.159 | -17.936 to -16.401 |
| rPLT | Exact | 42.841% | 42.792% | -0.050 | -0.788 to 0.688 |
| rPLT | Acceptable | 67.198% | 69.172% | +1.974 | 1.436 to 2.513 |
| rPLT | Undertriage | 29.771% | 28.385% | -1.386 | -1.894 to -0.877 |
| rPLT | Overtriage | 27.388% | 28.824% | +1.436 | 0.897 to 1.964 |

## Notes for interpretation

- The PLT control arm is the manuscript 10,030-case run. The ICPC-2 arm used
  the same deployment name, runner, prompt and source cases, but was run about
  two months later. The comparison is paired by case, yet it cannot fully
  separate the effect of the ICPC-2 representation from a possible
  service-side change in the model. `make plt-raw` runs a contemporaneous raw
  chief complaint arm; it was not run for the manuscript.
- The mapping used for the reported results is the codebook-constrained,
  LLM-assisted mapping described under Restricted inputs. The blinded batch
  audit (`make mapping-run`, `make mapping-apply`) is optional and was not used
  for the reported results.
- `train_agent_5class.py` also writes predictions for an internal 20% hold-out.
  The reported rPLT results use models refitted on the full cohort, as in the
  manuscript 10,030-case analysis.

## Differences from the code as run

Only site-specific settings were changed for release. Absolute paths on the
computing cluster were replaced with the variables listed above, the copies of
the PLT and rPLT runners were replaced with references to
`../plt_10k_direct_esi/` and `../rplt_10k_agent_esi/` (the copies were
byte-identical to those files), and the institutional deployment name used for
the optional mapping audit was replaced with `gpt-4o`. No analysis logic was
changed.
