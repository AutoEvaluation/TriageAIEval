# Code Selection

The source project contains manuscript code, development artifacts, exploratory experiments, cached outputs, and restricted data. This curated folder keeps only code needed for the submitted SAFE-Triage manuscript workflows.

## Included

- `ED_Triage_Agent` -> `tools/rplt_agent_demo`
- `ED_Triage_Agent_Benchmark` -> `benchmarks/plt_conversation_benchmark`
- `evaluation_benchmark` -> `evaluation/plt_10k_direct_esi`
- `evaluation_agent` -> `evaluation/rplt_10k_agent_esi`
- `evaluation manuscript/run_paired_model_comparison.py` -> `evaluation/paired_model_comparison`
- `evaluation_figure/make_evaluation_figures.py` -> `evaluation/figures`
- `simulation_evaluation/40_cases_20x` -> `simulation/vignette_40_case_20x`
- `simulation_evaluation/rare_cases` -> `simulation/rare_cases`
- `simulation_evaluation/rare_cases_20x` -> `simulation/rare_disease_20x`

## Excluded

- `ada_mimic_task`: exploratory/development phase work, not part of this evaluation release.
- `behavioral_cloning`: Ada probing and cloning experiments, not in the final manuscript.
- `run_conversation`: Ada conversation collection utilities and logs.
- `nlp_process`, `features_mimic4`, `feature_schema`: upstream feature extraction and development code for a separate development release.
- `simulation_evaluation/10k_cases_20x`: paused 10k repeated-run experiment; final manuscript uses 40 vignettes x 20 repeats for stability.
- `simulation_evaluation/input_error` and `simulation_evaluation/irrlevant_information`: robustness experiments not described in the submitted manuscript.
- All `data`, `outputs`, `sessions`, reports, logs, `__pycache__`, and model binary files unless represented by placeholder directories.

## Out-Of-Scope Collaborator Modules

The manuscript describes LLM-as-judge evaluation and scorecard-aligned metrics such as ROUGE, BERTScore, BLEU, METEOR, perplexity, readability, and medical-term density. Those modules are not part of this curated repository because they are maintained by collaborators in a separate project repository.
