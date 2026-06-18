from __future__ import annotations

import os
from pathlib import Path


DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEMO_ROOT.parent
TASK_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_ARTIFACT_ROOT", DEMO_ROOT / "artifacts")
).expanduser()
STATIC_ROOT = DEMO_ROOT / "static"

PHASE4_ROOT = TASK_ROOT / "phase4"
PHASE2_ROOT = TASK_ROOT / "phase2"
PHASE7_ROOT = TASK_ROOT / "phase7"
PHASE8_ROOT = TASK_ROOT / "phase8"
PHASE9_ROOT = TASK_ROOT / "phase9"

PHASE4_METRICS_CSV = PHASE4_ROOT / "output_llm" / "multiclass_metrics.csv"
PHASE4_MODELS = PHASE4_ROOT / "output_llm" / "models.joblib"
PHASE4_TRAIN_DATA = PHASE7_ROOT.parent / "phase3" / "outputs" / "matrix" / "phase2_full_10K_cleaned_structured.csv"

PHASE7_TREE_JSON = PHASE7_ROOT / "output_tree_llm" / "chatbot_tree_structure.json"
PHASE7_TREE_SVG = PHASE7_ROOT / "output_tree_llm" / "chatbot_tree.svg"
PHASE7_TREE_TOP3_SVG = PHASE7_ROOT / "output_tree_llm" / "chatbot_tree_top3.svg"
PHASE7_SELECTED_TREES_JSON = PHASE7_ROOT / "output_tree_llm" / "selected_trees.json"

PHASE8_VALIDATION_SUMMARY = PHASE8_ROOT / "outputs" / "phase4_validation" / "validation_summary.json"
PHASE8_COHORT_SUMMARY = PHASE8_ROOT / "outputs" / "summary" / "prepare_validation_cohort_summary.json"
PHASE8_REFERENCE_COHORT = PHASE8_ROOT / "data" / "cases_37_validation_cohort.csv"
PHASE8_RAW_CASES = PHASE8_ROOT / "data" / "cases_40.csv"

PHASE9_PREDICTIONS_CSV = PHASE9_ROOT / "outputs" / "predictions" / "phase4_random_forest_predictions.csv"
PHASE9_PREDICTION_SUMMARY = PHASE9_ROOT / "outputs" / "predictions" / "phase4_random_forest_predictions.summary.json"
PHASE9_SUMMARY_JSON_DIR = PHASE9_ROOT / "outputs" / "summaries" / "json"
PHASE9_SUMMARY_SCRIPT = PHASE9_ROOT / "generate_sbar_summaries.py"
PHASE9_INFERENCE_UTILS = PHASE9_ROOT / "phase4_inference_utils.py"
PHASE9_PROMPT_TEMPLATE = PHASE9_ROOT / "prompts" / "sbar_summary_prompt_v1.md"
PHASE2_SCRIPT = PHASE2_ROOT / "build_mimic_feature_matrix.py"

ARTIFACT_DOWNLOADS = {
    "phase7_tree_svg": (PHASE7_TREE_SVG, "image/svg+xml"),
    "phase7_tree_top3_svg": (PHASE7_TREE_TOP3_SVG, "image/svg+xml"),
}
