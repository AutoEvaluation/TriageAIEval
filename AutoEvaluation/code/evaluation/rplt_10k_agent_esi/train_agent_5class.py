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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_DIR = Path(__file__).resolve().parent
RPLT_EVAL_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", PROJECT_DIR / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()

DEFAULT_INPUT_MATRIX = RPLT_EVAL_ARTIFACT_ROOT / "merge_llm_nlp" / "output_cedis" / "model_input_for_tree.csv"
DEFAULT_KEPT_XU_FILE = RPLT_EVAL_ARTIFACT_ROOT / "merge_llm_nlp" / "output_cedis" / "kept_xu_features.csv"
DEFAULT_OUT_DIR = PROJECT_DIR / "models" / "agent_no_pain_race_5class"

Y_COL = "acuity"
VALID_CLASSES = [1, 2, 3, 4, 5]
ID_COLS = ["subject_id", "hadm_id"]
RANDOM_STATE = 42
TEST_SIZE = 0.20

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
            "Train a raw 5-class ESI Agent using the same two-stage structure as "
            "the rPLT two-stage agent: Stage 1 X_cc logistic regression plus Stage 2 residual tree."
        )
    )
    parser.add_argument("--input-matrix", type=Path, default=DEFAULT_INPUT_MATRIX)
    parser.add_argument("--kept-xu-file", type=Path, default=DEFAULT_KEPT_XU_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-k", nargs="+", type=int, default=[-1, 30, 50, 80, 120])
    parser.add_argument("--max-depth", nargs="+", type=int, default=[3, 4, 5, 6])
    parser.add_argument("--min-leaf", nargs="+", type=int, default=[2, 5, 10, 20, 50])
    parser.add_argument("--selection-tolerance", type=float, default=0.01)
    return parser.parse_args()


def ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {name}: {missing}")


def read_kept_xu_columns(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing kept X_u feature file: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "feature_name" in df.columns:
        return [str(value).strip() for value in df["feature_name"].dropna()]
    return [str(value).strip() for value in df.iloc[:, 0].dropna()]


def clip_and_round_esi(values: np.ndarray, labels: list[int] = VALID_CLASSES) -> np.ndarray:
    return np.clip(np.rint(values), min(labels), max(labels)).astype(int)


def build_stage1_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_features = [col for col in X.columns if col == "age"]
    categorical_features = [col for col in X.columns if col == "sex_at_birth"]
    binary_features = [col for col in X.columns if col not in numeric_features + categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "bin",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0))]),
                binary_features,
            ),
        ],
        remainder="drop",
    )
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def stage1_fit_predict(
    Xcc_train: pd.DataFrame,
    Xcc_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    pipe = build_stage1_pipeline(Xcc_train)
    pipe.fit(Xcc_train, y_train)
    proba = pipe.predict_proba(Xcc_test)
    classes = pipe.named_steps["model"].classes_.astype(int)
    pred = pipe.predict(Xcc_test).astype(int)
    prob_df = pd.DataFrame(proba, columns=[f"baseline_prob_class_{label}" for label in classes])
    return (
        pipe,
        {
            "accuracy_vs_truth": float(accuracy_score(y_test, pred)),
            "macro_f1_vs_truth": float(
                f1_score(y_test, pred, labels=VALID_CLASSES, average="macro", zero_division=0)
            ),
        },
        prob_df,
        proba @ classes.astype(float),
        pred,
    )


def expected_esi(pipe: Pipeline, Xcc: pd.DataFrame) -> np.ndarray:
    proba = pipe.predict_proba(Xcc)
    classes = pipe.named_steps["model"].classes_.astype(int)
    return proba @ classes.astype(float)


def rank_features_for_residual(X_u: pd.DataFrame, residual: np.ndarray) -> list[str]:
    scores: dict[str, float] = {}
    y_std = np.std(residual)
    for col in X_u.columns:
        x = X_u[col].astype(float).values
        x_std = np.std(x)
        if x_std == 0 or y_std == 0:
            scores[col] = 0.0
            continue
        corr = np.corrcoef(x, residual)[0, 1]
        scores[col] = 0.0 if np.isnan(corr) else abs(float(corr))
    return sorted(scores, key=lambda col: (scores[col], X_u[col].sum()), reverse=True)


def resolve_feature_subset(ranked_features: list[str], top_k: int) -> tuple[list[str], int]:
    if top_k < 0 or top_k >= len(ranked_features):
        return list(ranked_features), len(ranked_features)
    return ranked_features[:top_k], int(top_k)


def score_tree(
    reg: DecisionTreeRegressor,
    X_test: pd.DataFrame,
    baseline_expected_test: np.ndarray,
    y_test: pd.Series,
) -> dict[str, float]:
    pred_residual = reg.predict(X_test)
    corrected_expected = baseline_expected_test + pred_residual
    corrected_pred = clip_and_round_esi(corrected_expected)
    return {
        "accuracy_vs_truth": float(accuracy_score(y_test, corrected_pred)),
        "macro_f1_vs_truth": float(
            f1_score(y_test, corrected_pred, labels=VALID_CLASSES, average="macro", zero_division=0)
        ),
        "rmse_residual_pred": float(np.sqrt(np.mean(pred_residual**2))),
    }


def search_candidate_trees(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_residual_train: np.ndarray,
    baseline_expected_test: np.ndarray,
    y_test: pd.Series,
    ranked_features: list[str],
    top_k_values: list[int],
    max_depth_values: list[int],
    min_leaf_values: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for top_k in top_k_values:
        feature_names, resolved_top_k = resolve_feature_subset(ranked_features, top_k)
        for max_depth in max_depth_values:
            for min_leaf in min_leaf_values:
                reg = DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_leaf=min_leaf,
                    random_state=RANDOM_STATE,
                )
                reg.fit(X_train[feature_names], y_residual_train)
                metrics = score_tree(reg, X_test[feature_names], baseline_expected_test, y_test)
                rows.append(
                    {
                        "training_target": "raw_5class_residual",
                        "feature_view": "X_u_no_overlap",
                        "top_k": int(resolved_top_k),
                        "max_depth": int(max_depth),
                        "min_samples_leaf": int(min_leaf),
                        "n_leaves": int(reg.get_n_leaves()),
                        "n_split_features": int(np.count_nonzero(reg.feature_importances_)),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def choose_correction_candidate(search_df: pd.DataFrame, tolerance: float) -> pd.Series:
    best = float(search_df["macro_f1_vs_truth"].max())
    candidates = search_df.loc[search_df["macro_f1_vs_truth"] >= best - tolerance].copy()
    candidates = candidates.sort_values(
        [
            "macro_f1_vs_truth",
            "accuracy_vs_truth",
            "max_depth",
            "n_leaves",
            "n_split_features",
            "min_samples_leaf",
        ],
        ascending=[False, False, True, True, True, False],
    )
    chosen = candidates.iloc[0]
    chosen.attrs["tolerance"] = tolerance
    return chosen


def confusion_table(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    names = [f"ESI {label}" for label in VALID_CLASSES]
    matrix = confusion_matrix(y_true, y_pred, labels=VALID_CLASSES)
    return pd.DataFrame(matrix, index=names, columns=names)


def load_training_data(input_matrix: Path, kept_xu_file: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    if not input_matrix.exists():
        raise FileNotFoundError(f"Input matrix not found: {input_matrix}")
    df = pd.read_csv(input_matrix, low_memory=False)
    ensure_columns(df, [Y_COL, *ID_COLS], "input columns")
    ensure_columns(df, XCC_COLS, "X_cc")

    df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce")
    df = df[df[Y_COL].isin(VALID_CLASSES)].copy()
    df[Y_COL] = df[Y_COL].astype(int)

    xcc_cols = [col for col in XCC_COLS if col in df.columns]
    kept_xu_cols = read_kept_xu_columns(kept_xu_file)
    xu_cols = [col for col in kept_xu_cols if col in df.columns and col not in xcc_cols and col != Y_COL]
    if not xu_cols:
        raise ValueError("No X_u columns found after applying kept feature list.")

    ids = df[ID_COLS].copy()
    X_cc = df[xcc_cols].copy()
    X_u = df[xu_cols].copy().fillna(0)
    y = df[Y_COL].copy()
    return df, y, ids, X_cc, X_u, xcc_cols, xu_cols


def fit_final_models(
    X_cc: pd.DataFrame,
    X_u: pd.DataFrame,
    y: pd.Series,
    selected_config: pd.Series,
    ranked_features: list[str],
) -> tuple[Pipeline, DecisionTreeRegressor, list[str], np.ndarray, np.ndarray, np.ndarray]:
    stage1 = build_stage1_pipeline(X_cc)
    stage1.fit(X_cc, y)
    baseline_expected = expected_esi(stage1, X_cc)
    residual = y.astype(float).values - baseline_expected
    feature_names, _ = resolve_feature_subset(ranked_features, int(selected_config["top_k"]))
    tree = DecisionTreeRegressor(
        max_depth=int(selected_config["max_depth"]),
        min_samples_leaf=int(selected_config["min_samples_leaf"]),
        random_state=RANDOM_STATE,
    )
    tree.fit(X_u[feature_names], residual)
    predicted_residual = tree.predict(X_u[feature_names])
    corrected_expected = baseline_expected + predicted_residual
    corrected_pred = clip_and_round_esi(corrected_expected)
    return stage1, tree, feature_names, predicted_residual, corrected_expected, corrected_pred


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df, y, ids, X_cc, X_u, xcc_cols, xu_cols = load_training_data(args.input_matrix, args.kept_xu_file)

    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    Xcc_train = X_cc.iloc[idx_train].reset_index(drop=True)
    Xcc_test = X_cc.iloc[idx_test].reset_index(drop=True)
    Xu_train = X_u.iloc[idx_train].reset_index(drop=True)
    Xu_test = X_u.iloc[idx_test].reset_index(drop=True)
    y_train = y.iloc[idx_train].reset_index(drop=True)
    y_test = y.iloc[idx_test].reset_index(drop=True)
    ids_test = ids.iloc[idx_test].reset_index(drop=True)

    stage1_holdout, baseline_metrics, baseline_prob_test, baseline_expected_test, baseline_pred_test = stage1_fit_predict(
        Xcc_train, Xcc_test, y_train, y_test
    )
    baseline_expected_train = expected_esi(stage1_holdout, Xcc_train)
    residual_train = y_train.astype(float).values - baseline_expected_train
    ranked_features = rank_features_for_residual(Xu_train, residual_train)

    search_df = search_candidate_trees(
        X_train=Xu_train,
        X_test=Xu_test,
        y_residual_train=residual_train,
        baseline_expected_test=baseline_expected_test,
        y_test=y_test,
        ranked_features=ranked_features,
        top_k_values=args.top_k,
        max_depth_values=args.max_depth,
        min_leaf_values=args.min_leaf,
    )
    search_df.to_csv(args.out_dir / "tree_search_results.csv", index=False)
    selected_config = choose_correction_candidate(search_df, args.selection_tolerance)

    feature_names, _ = resolve_feature_subset(ranked_features, int(selected_config["top_k"]))
    holdout_tree = DecisionTreeRegressor(
        max_depth=int(selected_config["max_depth"]),
        min_samples_leaf=int(selected_config["min_samples_leaf"]),
        random_state=RANDOM_STATE,
    )
    holdout_tree.fit(Xu_train[feature_names], residual_train)
    pred_residual_test = holdout_tree.predict(Xu_test[feature_names])
    corrected_expected_test = baseline_expected_test + pred_residual_test
    corrected_pred_test = clip_and_round_esi(corrected_expected_test)
    correction_metrics = {
        "accuracy_vs_truth": float(accuracy_score(y_test, corrected_pred_test)),
        "macro_f1_vs_truth": float(
            f1_score(y_test, corrected_pred_test, labels=VALID_CLASSES, average="macro", zero_division=0)
        ),
        "rmse_residual_pred": float(np.sqrt(np.mean(pred_residual_test**2))),
    }

    final_stage1, final_tree, final_features, final_residual, final_expected, final_pred = fit_final_models(
        X_cc=X_cc,
        X_u=X_u,
        y=y,
        selected_config=selected_config,
        ranked_features=ranked_features,
    )

    joblib.dump(final_stage1, args.out_dir / "stage1_xcc_logistic.joblib")
    joblib.dump(
        {
            "model": final_tree,
            "feature_names": final_features,
            "training_target": "raw_5class_residual",
            "target_col": Y_COL,
            "valid_classes": VALID_CLASSES,
            "metrics": correction_metrics,
            "selected_config": {
                "top_k": int(selected_config["top_k"]),
                "max_depth": int(selected_config["max_depth"]),
                "min_samples_leaf": int(selected_config["min_samples_leaf"]),
                "n_leaves": int(final_tree.get_n_leaves()),
                "n_split_features": int(np.count_nonzero(final_tree.feature_importances_)),
            },
            "bundle_type": "agent_5class_correction_tree",
        },
        args.out_dir / "chatbot_tree.joblib",
    )

    holdout_pred = ids_test.copy()
    holdout_pred["true_esi"] = y_test
    holdout_pred["baseline_pred"] = baseline_pred_test
    holdout_pred["baseline_expected_esi"] = baseline_expected_test
    holdout_pred["predicted_residual"] = pred_residual_test
    holdout_pred["corrected_expected_esi"] = corrected_expected_test
    holdout_pred["corrected_pred"] = corrected_pred_test
    holdout_pred = pd.concat([holdout_pred, baseline_prob_test], axis=1)
    holdout_pred.to_csv(args.out_dir / "holdout_prediction_outputs.csv", index=False)

    final_pred_df = ids.copy()
    final_pred_df["true_esi"] = y.values
    final_pred_df["predicted_residual"] = final_residual
    final_pred_df["corrected_expected_esi"] = final_expected
    final_pred_df["corrected_pred"] = final_pred
    final_pred_df.to_csv(args.out_dir / "in_sample_final_predictions.csv", index=False)

    confusion_table(y_test, baseline_pred_test).to_csv(args.out_dir / "holdout_baseline_confusion_vs_truth.csv")
    confusion_table(y_test, corrected_pred_test).to_csv(args.out_dir / "holdout_correction_confusion_vs_truth.csv")
    confusion_table(y, final_pred).to_csv(args.out_dir / "in_sample_final_confusion_vs_truth.csv")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_matrix": str(args.input_matrix),
        "kept_xu_file": str(args.kept_xu_file),
        "out_dir": str(args.out_dir),
        "target_col": Y_COL,
        "valid_classes": VALID_CLASSES,
        "n_rows": int(len(df)),
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "n_xcc_features": int(len(xcc_cols)),
        "n_xu_features": int(len(xu_cols)),
        "n_selected_xu_features": int(len(final_features)),
        "baseline_holdout_metrics": baseline_metrics,
        "correction_holdout_metrics": correction_metrics,
        "selected_config": {
            "top_k": int(selected_config["top_k"]),
            "max_depth": int(selected_config["max_depth"]),
            "min_samples_leaf": int(selected_config["min_samples_leaf"]),
            "n_leaves": int(final_tree.get_n_leaves()),
            "n_split_features": int(np.count_nonzero(final_tree.feature_importances_)),
        },
        "model_files": {
            "stage1_model": str(args.out_dir / "stage1_xcc_logistic.joblib"),
            "stage2_model": str(args.out_dir / "chatbot_tree.joblib"),
        },
        "note": (
            "This model uses raw acuity as a 5-class target, so ESI 4 and ESI 5 "
            "are not collapsed."
        ),
    }
    with (args.out_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(f"Wrote 5-class models: {args.out_dir}")
    print(json.dumps(summary["class_distribution"], indent=2))
    print(f"Holdout correction macro-F1: {correction_metrics['macro_f1_vs_truth']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
