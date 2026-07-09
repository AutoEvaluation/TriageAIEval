# Code

The final executable LLM-as-judge code is shared with the repository-level
`triage_evaluation` package:

```text
triage_evaluation/llm_evaluator/
scripts/run_llm_judge_v5_2.py
```

Run from the repository root:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-5.2-chat"
python scripts/run_llm_judge_v5_2.py --root /path/to/local/evaluation/data
```

Local input folders such as EHR cases, AI outputs, clinician-generated reference
outputs, and human score files are not committed to this repository.
