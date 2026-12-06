ROOT := $(CURDIR)
PY_API ?= python3
PY_ML ?= python3
PLT_MODEL ?= gpt-5.2-chat
# As run: an institutional Azure OpenAI deployment of GPT-4o.
MAPPING_MODEL ?= gpt-4o
WORKERS ?= 1
ICPC_CASES ?= $(ROOT)/data/frozen/cases_10k_icpc2_prepared_draft.csv

PLT_CODE := ../plt_10k_direct_esi
RPLT_CODE := ../rplt_10k_agent_esi

# Restricted inputs: override on the command line or through the environment.
HIST_PLT ?= $(or $(TRIAGE_HIST_PLT_PREDICTIONS),$(PLT_CODE)/outputs/benchmarks/10k_direct_esi/predictions.csv)
HIST_RPLT ?= $(or $(TRIAGE_HIST_RPLT_PREDICTIONS),$(RPLT_CODE)/outputs/predictions/agent_no_pain_race_5class/predictions.csv)
RPLT_BASE_MATRIX ?= $(or $(TRIAGE_RPLT_BASE_MATRIX),data/external/model_input_for_tree.csv)
RPLT_BASE_XU ?= $(or $(TRIAGE_RPLT_BASE_KEPT_XU),data/external/kept_xu_features.csv)

.PHONY: prepare validate mapping-dry mapping-run mapping-apply prepare-final \
        historical-eval plt-smoke plt-raw plt-icpc plt-status plt-eval plt-compare \
        rplt-matrix rplt-control rplt-icpc rplt-eval rplt-compare freeze

prepare:
	$(PY_API) scripts/prepare_plt_inputs.py --icpc-cases $(ICPC_CASES)

validate: prepare
	$(PY_API) scripts/validate_framework.py

mapping-dry:
	$(PY_API) scripts/run_icpc2_llm_review.py --dry-run

mapping-run:
	$(PY_API) scripts/run_icpc2_llm_review.py --model $(MAPPING_MODEL)

mapping-apply:
	$(PY_API) scripts/apply_icpc2_llm_review.py
	$(PY_API) scripts/rebuild_icpc_cases.py

prepare-final:
	$(MAKE) prepare ICPC_CASES=$(ROOT)/data/frozen/cases_10k_icpc2_prepared_final.csv

historical-eval: prepare
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions $(HIST_PLT) --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/historical_plt_evaluation
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions $(HIST_RPLT) --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/historical_rplt_evaluation

plt-smoke: prepare
	$(PY_API) $(PLT_CODE)/run_direct_esi_benchmark.py --cases data/analysis/cases_10k_icpc2_input.csv --prompt prompts/direct_esi_system_prompt.md --out-root outputs/plt_icpc2 --model $(PLT_MODEL) --limit 1 --dry-run

plt-raw: prepare
	$(PY_API) $(PLT_CODE)/run_direct_esi_benchmark.py --cases data/analysis/cases_10k_raw_cc_input.csv --prompt prompts/direct_esi_system_prompt.md --run-dir outputs/plt_raw_current/primary --model $(PLT_MODEL) --workers $(WORKERS) --resume

plt-icpc: prepare
	$(PY_API) $(PLT_CODE)/run_direct_esi_benchmark.py --cases data/analysis/cases_10k_icpc2_input.csv --prompt prompts/direct_esi_system_prompt.md --run-dir outputs/plt_icpc2/primary --model $(PLT_MODEL) --workers $(WORKERS) --resume

plt-status:
	$(PY_API) scripts/check_plt_status.py

plt-eval:
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions $(HIST_PLT) --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/historical_plt_evaluation
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions outputs/plt_icpc2/primary/predictions.csv --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/plt_icpc2/evaluation

plt-compare:
	$(PY_ML) scripts/compare_representation_arms.py --gold data/analysis/cases_10k_gold_key.csv --baseline $(HIST_PLT) --treatment outputs/plt_icpc2/primary/predictions.csv --output-dir outputs/plt_historical_vs_icpc2_comparison
	$(PY_ML) scripts/analyze_plt_representation_shift.py

rplt-matrix:
	$(PY_ML) scripts/prepare_rplt_icpc_matrix.py --icpc-cases $(ICPC_CASES)

rplt-control:
	$(PY_ML) $(RPLT_CODE)/train_agent_5class.py --input-matrix $(RPLT_BASE_MATRIX) --kept-xu-file $(RPLT_BASE_XU) --out-dir outputs/rplt_control_current/models
	$(PY_ML) $(RPLT_CODE)/run_agent_predictions.py --input-matrix $(RPLT_BASE_MATRIX) --model-dir outputs/rplt_control_current/models --out-dir outputs/rplt_control_current/predictions

rplt-icpc: rplt-matrix
	$(PY_ML) $(RPLT_CODE)/train_agent_5class.py --input-matrix data/analysis/rplt_icpc2_chief_only_matrix.csv --kept-xu-file data/analysis/rplt_icpc2_chief_only_kept_xu.csv --out-dir outputs/rplt_icpc2/models
	$(PY_ML) $(RPLT_CODE)/run_agent_predictions.py --input-matrix data/analysis/rplt_icpc2_chief_only_matrix.csv --model-dir outputs/rplt_icpc2/models --out-dir outputs/rplt_icpc2/predictions

rplt-eval:
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions outputs/rplt_control_current/predictions/predictions.csv --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/rplt_control_current/evaluation
	$(PY_API) scripts/evaluate_esi_manuscript.py --predictions outputs/rplt_icpc2/predictions/predictions.csv --gold data/analysis/cases_10k_gold_key.csv --output-dir outputs/rplt_icpc2/evaluation

rplt-compare:
	$(PY_ML) scripts/compare_representation_arms.py --gold data/analysis/cases_10k_gold_key.csv --baseline outputs/rplt_control_current/predictions/predictions.csv --treatment outputs/rplt_icpc2/predictions/predictions.csv --output-dir outputs/rplt_representation_comparison

freeze:
	$(PY_API) scripts/freeze_manifest.py --ml-python $(PY_ML)
