# rPLT Agent Demo

This module provides the rPLT patient-facing runtime adapter used by the
evaluation repository.

## Inputs

Set `TRIAGE_RPLT_ARTIFACT_ROOT` to the restricted runtime artifact bundle. The
bundle is not committed to the public repository.

```bash
export TRIAGE_RPLT_ARTIFACT_ROOT=/path/to/rplt_runtime_artifacts
```

## Run

```bash
python server.py
```

The runtime separates artifact loading, question policy, ESI prediction, patient
recommendation mapping, and SBAR-style summary rendering.
