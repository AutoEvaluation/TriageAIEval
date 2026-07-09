# Rare Disease Simulation

This module contains rare disease PLT/rPLT stress-test runners used for the
descriptive SAFE-Triage analysis.

## Scope

- Convert release-approved rare disease case descriptions into structured
  case files.
- Run PLT and rPLT on the same rare disease cases.
- Generate aggregate descriptive reports.

## Inputs

- Rare disease case file supplied locally.
- rPLT evaluation artifact bundle configured with
  `TRIAGE_RPLT_EVAL_ARTIFACT_ROOT`.
- LLM credentials for PLT and any LLM-backed summary generation.

## Outputs

- `output/`
- `output_Agent/`

Generated outputs are not committed.
