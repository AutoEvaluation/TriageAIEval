# Data

This experiment does not copy the source 40-case files by default.

PLT reads:

```text
TriageAIEval/benchmarks/plt_conversation_benchmark/data/cases_40_final.csv
```

rPLT reads:

```text
$TRIAGE_PHASE8_V2_ROOT/data/processed/model_input_for_tree_40cases_v2.csv
$TRIAGE_PHASE8_V2_ROOT/data/cases_40final.csv
```

Keeping these as external read-only sources avoids accidental divergence from
the benchmark and phase8 inputs.
