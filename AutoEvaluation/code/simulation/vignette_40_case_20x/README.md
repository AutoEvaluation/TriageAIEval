# 40-Vignette Repeated-Output Stability

This module repeats fixed clinical vignettes 20 times for PLT and rPLT, then
computes stability summaries used in the SAFE-Triage manuscript.

## Required Inputs

- PLT benchmark case file.
- rPLT evaluation artifact bundle configured with
  `TRIAGE_RPLT_EVAL_ARTIFACT_ROOT`.
- OpenAI or Azure OpenAI credentials for LLM-backed runs.

## Run Smoke Tests

```bash
python scripts/run_20x_plt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
python scripts/run_20x_rplt_conversation_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
```

## Outputs

- `output_PLT_20x/`
- `output_rPLT_20x/`
- `stability_scores_PLT/`
- `stability_scores_rPLT/`

Generated outputs are not committed. See
`../../AutoEvaluation/results/manuscript_reported_results.md` for the
manuscript-reported stability values.
