from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import (
    ARTIFACT_DOWNLOADS,
    PHASE4_METRICS_CSV,
    PHASE4_MODELS,
    PHASE7_SELECTED_TREES_JSON,
    PHASE7_TREE_JSON,
    PHASE8_COHORT_SUMMARY,
    PHASE8_RAW_CASES,
    PHASE8_REFERENCE_COHORT,
    PHASE8_VALIDATION_SUMMARY,
    PHASE9_PREDICTIONS_CSV,
    PHASE9_PREDICTION_SUMMARY,
    PHASE9_SUMMARY_JSON_DIR,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _case_key(subject_id: Any, hadm_id: Any) -> str:
    return f"{_clean(subject_id)}::{_clean(hadm_id)}"


def _shorten(text: str, *, limit: int = 240) -> str:
    clean = " ".join(_clean(text).split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "..."


@lru_cache(maxsize=1)
def load_phase7_tree_bundle() -> dict[str, Any]:
    return _read_json(PHASE7_TREE_JSON)


@lru_cache(maxsize=1)
def load_bootstrap_context() -> dict[str, Any]:
    tree_bundle = load_phase7_tree_bundle()
    selected = _read_json(PHASE7_SELECTED_TREES_JSON)
    phase4_metrics = _read_csv_rows(PHASE4_METRICS_CSV)
    phase8_validation = _read_json(PHASE8_VALIDATION_SUMMARY)
    phase8_cohort = _read_json(PHASE8_COHORT_SUMMARY)
    rf_row = next((row for row in phase4_metrics if row.get("model") == "Random Forest"), {})
    tree_cfg = selected.get("chatbot_tree_config", {})

    modules = [
        {
            "name": "Question Policy",
            "current_adapter": "Question Policy Tree",
            "status": "replaceable",
            "description": "Uses the distilled question policy tree to decide what the chatbot asks next.",
            "source_path": str(PHASE7_TREE_JSON),
        },
        {
            "name": "ESI Model",
            "current_adapter": "Frozen ESI Model",
            "status": "replaceable",
            "description": "Loads the frozen ESI model bundle to predict collapsed ESI 1/2/3.",
            "source_path": str(PHASE4_MODELS),
        },
        {
            "name": "Suggestion Mapper",
            "current_adapter": "Rule Map",
            "status": "replaceable",
            "description": "Maps predicted ESI to the current patient-facing suggestion category.",
            "source_path": str(PHASE9_PREDICTION_SUMMARY),
        },
        {
            "name": "Summary Generator",
            "current_adapter": "Local Template over Phase9 Payload",
            "status": "replaceable",
            "description": "Builds the runtime payload, then renders an SBAR-style summary locally.",
            "source_path": str(PHASE9_SUMMARY_JSON_DIR),
        },
    ]

    return {
        "headline": "ED Triage Agent",
        "subheadline": (
            "Patient-facing chatbot demo built on top of the restricted rPLT artifact bundle, "
            "with modular question policy, frozen ESI model, suggestion mapping, and summary generation."
        ),
        "metrics": {
            "esi_model_accuracy": float(rf_row.get("accuracy", 0.0) or 0.0),
            "esi_model_macro_auc": float(rf_row.get("ovr_auroc_macro", 0.0) or 0.0),
            "question_tree_fidelity": float(tree_cfg.get("fidelity_vs_rf", 0.0) or 0.0),
            "question_tree_leaves": int(tree_cfg.get("n_leaves", 0) or 0),
            "question_tree_split_features": int(tree_cfg.get("n_split_features", 0) or 0),
            "validation_case_count": int(phase8_validation.get("n_rows", 0) or 0),
            "validation_input_rows": int(phase8_cohort.get("input_rows", 0) or 0),
            "validation_output_rows": int(phase8_cohort.get("output_rows", 0) or 0),
            "question_catalog_size": len(tree_bundle.get("question_catalog", [])),
            "opening_sequence_size": len(tree_bundle.get("opening_sequence", [])),
            "engineered_feature_count": int(phase8_validation.get("n_engineered_features", 0) or 0),
        },
        "pipeline": [
            {
                "stage": "Feature Build",
                "title": "Structured Feature Build + Cleaning",
                "description": "Raw case text becomes the cleaned structured matrix used for model-facing features.",
            },
            {
                "stage": "ESI Model",
                "title": "Frozen ESI Model",
                "description": "The Random Forest is the current inference endpoint for collapsed ESI 1/2/3.",
            },
            {
                "stage": "Question Policy",
                "title": "Patient-Facing Question Tree",
                "description": "The decision tree distills model behavior into a usable chatbot questioning policy.",
            },
            {
                "stage": "Validation + Summary",
                "title": "Validation + Suggestions + Summary",
                "description": "The 37-case workflow validates outputs and produces patient-facing downstream artifacts.",
            },
        ],
        "modules": modules,
        "artifacts": {
            name: {
                "path": str(path),
                "url": f"/api/artifacts/{name}",
            }
            for name, (path, _mime) in ARTIFACT_DOWNLOADS.items()
        },
        "validation_gallery": load_validation_gallery(),
        "artifact_paths": {
            "tree_json": str(PHASE7_TREE_JSON),
            "model_metrics": str(PHASE4_METRICS_CSV),
            "validation_summary": str(PHASE8_VALIDATION_SUMMARY),
            "prediction_summary": str(PHASE9_PREDICTION_SUMMARY),
        },
    }


@lru_cache(maxsize=1)
def load_validation_gallery() -> list[dict[str, Any]]:
    reference_rows = _read_csv_rows(PHASE8_REFERENCE_COHORT)
    reference_keys = {
        _case_key(row.get("subject_id"), row.get("hadm_id"))
        for row in reference_rows
    }
    raw_cases = [
        row
        for row in _read_csv_rows(PHASE8_RAW_CASES)
        if _case_key(row.get("Subject ID"), row.get("HADM ID")) in reference_keys
    ]
    predictions = {
        _case_key(row.get("subject_id"), row.get("hadm_id")): row
        for row in _read_csv_rows(PHASE9_PREDICTIONS_CSV)
    }

    summary_payloads: dict[str, dict[str, Any]] = {}
    for path in sorted(PHASE9_SUMMARY_JSON_DIR.glob("enc_*.json")):
        payload = _read_json(path)
        summary_payloads[_case_key(payload.get("subject_id"), payload.get("hadm_id"))] = payload

    gallery: list[dict[str, Any]] = []
    for row in raw_cases:
        key = _case_key(row.get("Subject ID"), row.get("HADM ID"))
        pred = predictions.get(key, {})
        summary = summary_payloads.get(key, {})
        response = summary.get("response", {})
        x_collected = (
            summary.get("case_payload", {})
            .get("x_collected_from_structured_matrix", {})
        )
        gallery.append(
            {
                "case_id": key.replace("::", "_"),
                "subject_id": _clean(row.get("Subject ID")),
                "hadm_id": _clean(row.get("HADM ID")),
                "chief_complaint": _clean(row.get("Chief Complaint")),
                "complaint_group": _clean(row.get("Complaint Group")),
                "age": _clean(row.get("Age")),
                "sex": {"F": "female", "M": "male"}.get(_clean(row.get("Gender")).upper(), _clean(row.get("Gender"))),
                "race": _clean(row.get("Race")),
                "true_esi": _clean(pred.get("true_acuity") or row.get("ESI Level")),
                "predicted_esi": _clean(pred.get("predicted_esi")),
                "suggestion": _clean(pred.get("predicted_patient_suggestion_category")),
                "probabilities": {
                    "esi_1": _clean(pred.get("pred_prob_esi_1")),
                    "esi_2": _clean(pred.get("pred_prob_esi_2")),
                    "esi_3": _clean(pred.get("pred_prob_esi_3")),
                },
                "hpi_preview": _shorten(row.get("HPI", "")),
                "situation": _clean(response.get("situation")),
                "sbar_summary": _clean(response.get("sbar_summary")),
                "feature_counts": x_collected.get("feature_counts", {}),
            }
        )
    return gallery
