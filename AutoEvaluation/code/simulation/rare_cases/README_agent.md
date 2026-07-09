# Rare Disease rPLT Pipeline

This document describes the rPLT side of the rare disease stress test.

## Flow

```text
rare disease cases -> rPLT evaluation artifacts -> ESI prediction -> patient-facing output -> aggregate report
```

The scripts read restricted model inputs and artifacts through
`TRIAGE_RPLT_EVAL_ARTIFACT_ROOT`. Generated predictions and reports stay in
local output folders and are not committed.
