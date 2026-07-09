# Rare Disease 20-Repeat Simulation

This module wraps the rare disease PLT/rPLT stress tests for repeated runs.

## Run Smoke Tests

```bash
python scripts/run_20x_plt_pipeline.py --repeat-start 1 --repeat-end 1 --limit 1 --dry-run
python scripts/run_20x_rplt_pipeline.py --repeat-start 1 --repeat-end 1 --debug-limit 1 --dry-run
```

## Outputs

- `output_PLT_20x/`
- `output_rPLT_20x/`
- `stability_scores_PLT/`
- `stability_scores_rPLT/`

Generated outputs are not committed. See
`../../AutoEvaluation/results/manuscript_reported_results.md` for the
manuscript-reported rare disease descriptive results.
