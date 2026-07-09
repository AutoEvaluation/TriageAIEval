#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
RPLT_EVAL_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", PROJECT_DIR / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()

DEFAULT_INPUT_MATRIX = RPLT_EVAL_ARTIFACT_ROOT / "merge_llm_nlp" / "output_cedis" / "model_input_for_tree.csv"
DEFAULT_MODEL_DIR = PROJECT_DIR / "models" / "agent_no_pain_race_5class"
DEFAULT_OUT_DIR = PROJECT_DIR / "outputs" / "predictions" / "agent_no_pain_race_5class"

Y_COL = "acuity"
RAW_ESI_COL = "acuity"
VALID_CLASSES = [1, 2, 3, 4, 5]
ID_COLS = ["subject_id", "hadm_id"]

# rPLT evaluation feature configuration for the no-pain-race agent branch.
XCC_COLS = [
    "age",
    "sex_at_birth",
    "hypertension",
    "diabetes",
    "cc_abdominal_pain",
    "cc_chest_pain",
    "cc_dyspnea",
    "cc_dizziness_lightheadedness",
    "cc_nausea_vomiting",
    "cc_back_pain",
    "cc_headache",
    "cc_confusion_ams",
    "cc_fever",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the rPLT no-pain-race agent over the 10k model input matrix "
            "and write predicted ESI."
        )
    )
    parser.add_argument("--input-matrix", type=Path, default=DEFAULT_INPUT_MATRIX)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--output-name", default="predictions.csv")
    parser.add_argument("--target-col", default=Y_COL)
    parser.add_argument("--labels", default="1,2,3,4,5")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--allow-missing-outcome",
        action="store_true",
        help="Keep rows with missing/invalid acuity_new4. They will be predicted but not evaluable.",
    )
    return parser.parse_args()


def ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {name}: {missing}")


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def clip_and_round_esi(values: np.ndarray, labels: list[int]) -> np.ndarray:
    return np.clip(np.rint(values), min(labels), max(labels)).astype(int)


def softmax(values: np.ndarray, axis: int = 1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


def corrected_probabilities_proximity(
    corrected_expected_esi: np.ndarray,
    labels: list[int],
) -> pd.DataFrame:
    raw_scores = np.column_stack(
        [-np.abs(corrected_expected_esi - label) for label in labels]
    )
    probs = softmax(raw_scores, axis=1)
    return pd.DataFrame(
        probs,
        columns=[f"corrA_prob_class_{label}" for label in labels],
    )


def corrected_probabilities_ordinal(
    corrected_expected_esi: np.ndarray,
    labels: list[int],
) -> pd.DataFrame:
    z = corrected_expected_esi.astype(float)
    score_cols = []
    for idx, label in enumerate(labels):
        if idx == 0:
            score_cols.append(-z)
        elif idx == len(labels) - 1:
            score_cols.append(z)
        else:
            score_cols.append(-np.abs(z - label))
    raw_scores = np.column_stack(score_cols)
    probs = softmax(raw_scores, axis=1)
    return pd.DataFrame(
        probs,
        columns=[f"corrB_prob_class_{label}" for label in labels],
    )


def load_stage2_bundle(path: Path) -> tuple[Any, list[str], dict[str, Any]]:
    bundle = joblib.load(path)
    if isinstance(bundle, dict):
        model = bundle.get("model")
        feature_names = list(bundle.get("feature_names", []))
        metadata = dict(bundle)
        metadata.pop("model", None)
    else:
        model = bundle
        feature_names = list(getattr(bundle, "feature_names_in_", []))
        metadata = {}
    if model is None:
        raise ValueError(f"Stage2 bundle has no model: {path}")
    if not feature_names:
        raise ValueError(f"Stage2 bundle has no feature_names: {path}")
    return model, feature_names, metadata


def patch_sklearn_compatibility(estimator: Any) -> None:
    """
    Patch minimal sklearn 1.7 -> 1.8 pickle incompatibilities in memory only.

    The no-pain-race model files are not modified. This handles the observed
    SimpleImputer `_fill_dtype` attribute added after the model was serialized.
    """
    seen: set[int] = set()

    def visit(obj: Any) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))

        if obj.__class__.__name__ == "SimpleImputer" and not hasattr(obj, "_fill_dtype"):
            setattr(obj, "_fill_dtype", getattr(obj, "_fit_dtype", None))

        for attr in ("steps", "transformers", "transformers_", "estimators", "estimators_"):
            value = getattr(obj, attr, None)
            if not value:
                continue
            for item in value:
                if isinstance(item, tuple):
                    for part in item:
                        visit(part)
                else:
                    visit(item)

        named_steps = getattr(obj, "named_steps", None)
        if named_steps:
            for child in named_steps.values():
                visit(child)

        transformer_list = getattr(obj, "transformer_list", None)
        if transformer_list:
            for _, child in transformer_list:
                visit(child)

    visit(estimator)


def normalize_truth_columns(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    out = df.copy()
    if RAW_ESI_COL in out.columns:
        out["true_esi"] = pd.to_numeric(out[RAW_ESI_COL], errors="coerce").astype("Int64")
    else:
        out["true_esi"] = pd.NA

    if "acuity_new4" in out.columns:
        out["true_esi_agent4"] = pd.to_numeric(out["acuity_new4"], errors="coerce").astype("Int64")
    elif RAW_ESI_COL in out.columns:
        true_raw = pd.to_numeric(out[RAW_ESI_COL], errors="coerce")
        out["true_esi_agent4"] = true_raw.replace({5: 4}).astype("Int64")
    else:
        out["true_esi_agent4"] = pd.NA

    if target_col in out.columns:
        out["target_esi"] = pd.to_numeric(out[target_col], errors="coerce").astype("Int64")
    else:
        out["target_esi"] = pd.NA

    return out


def main() -> int:
    args = parse_args()
    labels = parse_int_list(args.labels)
    input_matrix = args.input_matrix
    model_dir = args.model_dir
    stage1_path = model_dir / "stage1_xcc_logistic.joblib"
    stage2_path = model_dir / "chatbot_tree.joblib"

    if not input_matrix.exists():
        raise SystemExit(f"Input matrix not found: {input_matrix}")
    if not stage1_path.exists():
        raise SystemExit(f"Stage1 model not found: {stage1_path}")
    if not stage2_path.exists():
        raise SystemExit(f"Stage2 model not found: {stage2_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.out_dir / args.output_name
    summary_json = args.out_dir / "prediction_summary.json"

    print(f"Loading input matrix: {input_matrix}")
    df = pd.read_csv(input_matrix, low_memory=False)
    df = pd.concat(
        [pd.Series(np.arange(len(df), dtype=int), name="case_index"), df.reset_index(drop=True)],
        axis=1,
    )
    if args.limit is not None:
        df = df.head(args.limit).copy()

    df = normalize_truth_columns(df, args.target_col)
    ensure_columns(df, ID_COLS, "ID columns")
    ensure_columns(df, XCC_COLS, "no-pain-race X_cc")

    if not args.allow_missing_outcome:
        invalid_truth = ~df["target_esi"].isin(labels)
        if invalid_truth.any():
            examples = df.loc[
                invalid_truth,
                ["case_index", *ID_COLS, "true_esi", "true_esi_agent4", "target_esi"],
            ].head()
            raise SystemExit(f"Invalid target_esi rows found:\n{examples}")

    print(f"Loading stage1 model: {stage1_path}")
    stage1_pipe = joblib.load(stage1_path)
    patch_sklearn_compatibility(stage1_pipe)

    print(f"Loading stage2 model: {stage2_path}")
    stage2_tree, stage2_features, stage2_metadata = load_stage2_bundle(stage2_path)
    patch_sklearn_compatibility(stage2_tree)
    ensure_columns(df, stage2_features, "stage2 X_u features")

    metadata_labels = stage2_metadata.get("valid_classes")
    if metadata_labels:
        labels = [int(label) for label in metadata_labels]

    Xcc = df[XCC_COLS].copy()
    baseline_proba_raw = stage1_pipe.predict_proba(Xcc)
    if hasattr(stage1_pipe, "named_steps") and "model" in stage1_pipe.named_steps:
        stage1_classes = stage1_pipe.named_steps["model"].classes_.astype(int)
    else:
        stage1_classes = stage1_pipe.classes_.astype(int)
    baseline_pred = stage1_pipe.predict(Xcc).astype(int)

    baseline_prob_df = pd.DataFrame(
        baseline_proba_raw,
        columns=[f"baseline_prob_class_{label}" for label in stage1_classes],
        index=df.index,
    )
    for label in labels:
        col = f"baseline_prob_class_{label}"
        if col not in baseline_prob_df.columns:
            baseline_prob_df[col] = 0.0
    baseline_prob_df = baseline_prob_df[[f"baseline_prob_class_{label}" for label in labels]]

    baseline_expected_esi = baseline_proba_raw @ stage1_classes.astype(float)

    Xu = df[stage2_features].copy().fillna(0)
    predicted_residual = stage2_tree.predict(Xu)
    corrected_expected_esi = baseline_expected_esi + predicted_residual
    corrected_pred = clip_and_round_esi(corrected_expected_esi, labels)

    corr_prob_a = corrected_probabilities_proximity(corrected_expected_esi, labels)
    corr_prob_b = corrected_probabilities_ordinal(corrected_expected_esi, labels)

    pred_out = pd.DataFrame(
        {
            "case_index": df["case_index"].astype(int),
            "subject_id": df["subject_id"].astype(str),
            "hadm_id": df["hadm_id"].astype(str),
            "true_esi": df["true_esi"],
            "true_esi_agent4": df["true_esi_agent4"],
            "target_esi": df["target_esi"],
            "predicted_esi": corrected_pred,
            "baseline_pred": baseline_pred,
            "baseline_expected_esi": baseline_expected_esi,
            "predicted_residual": predicted_residual,
            "corrected_expected_esi": corrected_expected_esi,
            "prediction_model": "agent_no_pain_race_5class",
        }
    )
    pred_out = pd.concat(
        [
            pred_out.reset_index(drop=True),
            baseline_prob_df.reset_index(drop=True),
            corr_prob_a.reset_index(drop=True),
            corr_prob_b.reset_index(drop=True),
        ],
        axis=1,
    )

    pred_out.to_csv(output_csv, index=False)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_matrix": str(input_matrix),
        "model_dir": str(model_dir),
        "stage1_model": str(stage1_path),
        "stage2_model": str(stage2_path),
        "output_csv": str(output_csv),
        "n_rows": int(len(pred_out)),
        "agent_variant": "no_pain_race",
        "target": args.target_col,
        "valid_classes": labels,
        "xcc_cols": XCC_COLS,
        "n_stage2_features": int(len(stage2_features)),
        "true_esi_distribution": {
            str(k): int(v)
            for k, v in pred_out["true_esi"].value_counts(dropna=False).sort_index().items()
        },
        "true_esi_agent4_distribution": {
            str(k): int(v)
            for k, v in pred_out["true_esi_agent4"].value_counts(dropna=False).sort_index().items()
        },
        "target_esi_distribution": {
            str(k): int(v)
            for k, v in pred_out["target_esi"].value_counts(dropna=False).sort_index().items()
        },
        "predicted_esi_distribution": {
            str(k): int(v)
            for k, v in pred_out["predicted_esi"].value_counts(dropna=False).sort_index().items()
        },
        "note": "Agent is a raw 5-class model: original ESI 4 and 5 are not collapsed.",
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(f"Wrote predictions: {output_csv}")
    print(f"Wrote summary: {summary_json}")
    print(pred_out.head().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
