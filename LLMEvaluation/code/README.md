# Code

Executable LLM-as-judge and automated-metric code lives under this folder as
the `triage_evaluation` Python package:

```text
triage_evaluation/
  dataset_utils.py
  run_evaluation.py
  auto_metrics/
  llm_evaluator/
  analysis/
scripts/
  run_llm_judge_v5_2.py
  build_figure2_radar_profiles.py
  build_figure4_spearman_heatmaps.py
  run_final_figures.py
```

Run from this directory (`LLMEvaluation/code/`):

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-5.2-chat"
python scripts/run_llm_judge_v5_2.py --root /path/to/local/evaluation/data
```

Local input folders such as EHR cases, AI outputs, clinician-generated reference
outputs, and human score files are not committed to this repository.
