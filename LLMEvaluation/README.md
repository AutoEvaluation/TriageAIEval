# LLMEvaluation

This folder documents the LLM-as-judge component of the SAFE-Triage evaluation.

## Contents

```text
LLMEvaluation/
  prompts/
    llm_judge_prompts.md
  code/
    README.md
  results/
    README.md
```

Executable LLM-judge code is stored at the repository root so it can share the
same `triage_evaluation` Python package used by automated metrics and agreement
analyses:

```text
triage_evaluation/llm_evaluator/
scripts/run_llm_judge_v5_2.py
```

## Judging Modes

- PLT reference-free judging.
- rPLT reference-free judging.
- rPLT reference-based judging anchored to combined clinician-generated
  reference outputs.

Reference-based judging is implemented only for rPLT because clinician-generated
reference outputs were created only for rPLT.

## Prompt Documentation

The final supplement-ready prompt text is provided in:

```text
LLMEvaluation/prompts/llm_judge_prompts.md
```

The executable prompt templates are in:

```text
triage_evaluation/llm_evaluator/prompt_triage_blockwise_v5_1.py
triage_evaluation/llm_evaluator/prompt_triage_blockwise_v5_2.py
```
