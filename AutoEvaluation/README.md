# AutoEvaluation

This is the populated evaluation direction for our part of SAFE-Triage. It
contains executable code plus manuscript-facing aggregate result summaries.

## Contents

```text
AutoEvaluation/
  code/
    benchmarks/      # PLT conversation benchmark adapter
    evaluation/      # 10,030-case ESI analyses and paired statistics
    simulation/      # 40-vignette and rare disease repeated-run workflows
    tools/           # rPLT runtime adapter used by evaluation workflows
  results/
    manuscript_reported_results.md
    tables/
    figures/
```

## Code Map

| Analysis | Code path | Result location |
|---|---|---|
| PLT 10,030-case ESI prediction | `code/evaluation/plt_10k_direct_esi/` | `results/manuscript_reported_results.md` |
| rPLT 10,030-case ESI prediction | `code/evaluation/rplt_10k_agent_esi/` | `results/manuscript_reported_results.md` |
| Paired PLT vs rPLT statistics | `code/evaluation/paired_model_comparison/` | `results/manuscript_reported_results.md` |
| Manuscript figures | `code/evaluation/figures/` | `results/figures/` placeholder |
| 40-vignette stability | `code/simulation/vignette_40_case_20x/` | `results/manuscript_reported_results.md` |
| Rare disease stress test | `code/simulation/rare_cases/`, `code/simulation/rare_disease_20x/` | `results/manuscript_reported_results.md` |

## Run

```bash
# From repository root
python AutoEvaluation/code/evaluation/plt_10k_direct_esi/prepare_cases.py
python AutoEvaluation/code/evaluation/plt_10k_direct_esi/run_direct_esi_benchmark.py --limit 5
```

Generated patient-level predictions, sessions, and figures stay in local output
folders and are not committed.
