from __future__ import annotations

import os
from pathlib import Path


DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEMO_ROOT.parent
TASK_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_ARTIFACT_ROOT", DEMO_ROOT / "artifacts")
).expanduser()
STATIC_ROOT = DEMO_ROOT / "static"


def _artifact_path(public_rel: str, legacy_rel: str | None = None) -> Path:
    """Return the public artifact path, falling back to an existing local bundle."""
    public_path = TASK_ROOT / public_rel
    if public_path.exists() or legacy_rel is None:
        return public_path
    legacy_path = TASK_ROOT / legacy_rel
    return legacy_path if legacy_path.exists() else public_path


PHASE4_METRICS_CSV = _artifact_path(
    "models/esi/multiclass_metrics.csv",
    "phase4/output_llm/multiclass_metrics.csv",
)
PHASE4_MODELS = _artifact_path(
    "models/esi/models.joblib",
    "phase4/output_llm/models.joblib",
)
PHASE4_TRAIN_DATA = _artifact_path(
    "data/model_matrix/structured_10k_cleaned.csv",
    "phase3/outputs/matrix/phase2_full_10K_cleaned_structured.csv",
)

PHASE7_TREE_JSON = _artifact_path(
    "question_policy/chatbot_tree_structure.json",
    "phase7/output_tree_llm/chatbot_tree_structure.json",
)
PHASE7_TREE_SVG = _artifact_path(
    "question_policy/chatbot_tree.svg",
    "phase7/output_tree_llm/chatbot_tree.svg",
)
PHASE7_TREE_TOP3_SVG = _artifact_path(
    "question_policy/chatbot_tree_top3.svg",
    "phase7/output_tree_llm/chatbot_tree_top3.svg",
)
PHASE7_SELECTED_TREES_JSON = _artifact_path(
    "question_policy/selected_trees.json",
    "phase7/output_tree_llm/selected_trees.json",
)

PHASE8_VALIDATION_SUMMARY = _artifact_path(
    "validation/outputs/validation_summary.json",
    "phase8/outputs/phase4_validation/validation_summary.json",
)
PHASE8_COHORT_SUMMARY = _artifact_path(
    "validation/outputs/prepare_validation_cohort_summary.json",
    "phase8/outputs/summary/prepare_validation_cohort_summary.json",
)
PHASE8_REFERENCE_COHORT = _artifact_path(
    "validation/data/cases_37_validation_cohort.csv",
    "phase8/data/cases_37_validation_cohort.csv",
)
PHASE8_RAW_CASES = _artifact_path(
    "validation/data/cases_40.csv",
    "phase8/data/cases_40.csv",
)

PHASE9_PREDICTIONS_CSV = _artifact_path(
    "runtime/outputs/predictions/rplt_predictions.csv",
    "phase9/outputs/predictions/phase4_random_forest_predictions.csv",
)
PHASE9_PREDICTION_SUMMARY = _artifact_path(
    "runtime/outputs/predictions/rplt_predictions.summary.json",
    "phase9/outputs/predictions/phase4_random_forest_predictions.summary.json",
)
PHASE9_SUMMARY_JSON_DIR = _artifact_path(
    "runtime/outputs/summaries/json",
    "phase9/outputs/summaries/json",
)
PHASE9_SUMMARY_SCRIPT = _artifact_path(
    "runtime/generate_sbar_summaries.py",
    "phase9/generate_sbar_summaries.py",
)
PHASE9_INFERENCE_UTILS = _artifact_path(
    "runtime/inference_utils.py",
    "phase9/phase4_inference_utils.py",
)
PHASE9_PROMPT_TEMPLATE = _artifact_path(
    "runtime/prompts/sbar_summary_prompt_v1.md",
    "phase9/prompts/sbar_summary_prompt_v1.md",
)
PHASE2_SCRIPT = _artifact_path(
    "feature_pipeline/build_mimic_feature_matrix.py",
    "phase2/build_mimic_feature_matrix.py",
)

ARTIFACT_DOWNLOADS = {
    "question_policy_tree_svg": (PHASE7_TREE_SVG, "image/svg+xml"),
    "question_policy_tree_top3_svg": (PHASE7_TREE_TOP3_SVG, "image/svg+xml"),
}
