#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
SIMULATION_ROOT = EXPERIMENT_ROOT.parent

DEFAULT_RPLT_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", EXPERIMENT_ROOT / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()
DEFAULT_MODEL_INPUT_CSV = (
    DEFAULT_RPLT_ARTIFACT_ROOT / "data" / "processed" / "model_input_for_tree_40cases_v2.csv"
)
DEFAULT_RAW_CASE_CSV = DEFAULT_RPLT_ARTIFACT_ROOT / "data" / "cases_40final.csv"
DEFAULT_RARE_AGENT_SCRIPT = (
    SIMULATION_ROOT / "rare_cases" / "scripts" / "run_rare_cases_agent_pipeline.py"
)
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x" / "repeat_01"

ID_COLS = ["subject_id", "hadm_id"]


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def csv_row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def csv_is_complete(paths: list[Path], expected_rows: int | None = None) -> bool:
    path = first_existing(paths)
    if path is None:
        return False
    if expected_rows is None:
        return True
    try:
        return csv_row_count(path) >= expected_rows
    except OSError:
        return False


def load_resume_csv(paths: list[Path], description: str) -> pd.DataFrame:
    path = first_existing(paths)
    if path is None:
        raise FileNotFoundError(f"Could not find existing {description}: {paths}")
    print(f"[rPLT] Resume: loading existing {description}: {path}", flush=True)
    return pd.read_csv(path, dtype=str, low_memory=False).fillna("")


def normalize_rplt_output_names(output_root: Path) -> None:
    paths = sorted(
        [path for path in output_root.rglob("*") if "Agent" in path.name],
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in paths:
        target = path.with_name(path.name.replace("Agent", "rPLT"))
        if target.exists():
            continue
        path.rename(target)


def model_input_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "model_input_for_tree_rPLT.csv",
        output_root / "model_input_for_tree_Agent.csv",
    ]


def prediction_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv",
        output_root / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv",
    ]


def suggestion_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv",
        output_root / "patient_suggestion_Agent" / "patient_suggestions_Agent.csv",
    ]


def non_conversation_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "conversation_rPLT" / "non_conversation_xcc_rPLT.csv",
        output_root / "conversation_Agent" / "non_conversation_xcc_Agent.csv",
    ]


def conversation_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "conversation_rPLT" / "conversation_log_rPLT.csv",
        output_root / "conversation_Agent" / "conversation_log_Agent.csv",
    ]


def sbar_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "sbar_rPLT" / "phase8v2_sbar_summaries_rPLT.csv",
        output_root / "sbar_Agent" / "phase8v2_sbar_summaries_Agent.csv",
    ]


def final_table_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "final_tables_rPLT" / "final_case_table_rPLT.csv",
        output_root / "final_tables_Agent" / "final_case_table_Agent.csv",
    ]


def diagnosis_review_paths(output_root: Path) -> list[Path]:
    return [
        output_root / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv",
        output_root / "diagnosis_Agent" / "final_case_table_for_review_Agent.csv",
    ]


def load_model_input(args: argparse.Namespace, expected_rows: int | None) -> pd.DataFrame:
    if args.resume and csv_is_complete(model_input_paths(args.output_root), expected_rows):
        model_df = load_resume_csv(model_input_paths(args.output_root), "model input")
    else:
        model_df = pd.read_csv(args.model_input_csv, dtype=str, low_memory=False).fillna("")
        if args.limit is not None:
            model_df = model_df.iloc[: args.limit].copy()
        missing = [col for col in ID_COLS + ["acuity_new4"] if col not in model_df.columns]
        if missing:
            raise RuntimeError(f"Model input CSV is missing required columns: {missing}")
        args.output_root.mkdir(parents=True, exist_ok=True)
        out_path = args.output_root / "model_input_for_tree_Agent.csv"
        model_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[rPLT] Saved repeat model input: {out_path}", flush=True)
    for col in ID_COLS:
        model_df[col] = model_df[col].map(clean)
    return model_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one 40-case rPLT no_pain_race repeat through prediction, "
            "patient suggestion, conversation, SBAR, and diagnosis stages."
        )
    )
    parser.add_argument("--model-input-csv", type=Path, default=None)
    parser.add_argument("--raw-case-csv", type=Path, default=None)
    parser.add_argument("--phase8-root", type=Path, default=DEFAULT_RPLT_ARTIFACT_ROOT)
    parser.add_argument("--rare-agent-script", type=Path, default=DEFAULT_RARE_AGENT_SCRIPT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--stop-after",
        choices=["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"],
        default="diagnosis",
    )
    parser.add_argument("--suggestion-fallback-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--llm-request-interval-seconds", type=float, default=8.0)
    parser.add_argument("--rate-limit-cooldown-seconds", type=float, default=90.0)
    parser.add_argument("--llm-max-retries", type=int, default=8)
    parser.add_argument(
        "--no-normalize-output-names",
        action="store_true",
        help="Leave compatibility output names containing Agent instead of renaming them to rPLT.",
    )
    args = parser.parse_args()
    if args.model_input_csv is None:
        args.model_input_csv = (
            args.phase8_root / "data" / "processed" / "model_input_for_tree_40cases_v2.csv"
        )
    if args.raw_case_csv is None:
        args.raw_case_csv = args.phase8_root / "data" / "cases_40final.csv"
    return args


def should_stop(args: argparse.Namespace, stage: str) -> bool:
    order = ["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"]
    return order.index(stage) >= order.index(args.stop_after)


def requires_llm(args: argparse.Namespace) -> bool:
    if args.stop_after in {"prepare", "predict"}:
        return False
    if args.stop_after == "suggest" and args.suggestion_fallback_only:
        return False
    return True


def validate_args(args: argparse.Namespace) -> None:
    if not args.model_input_csv.exists():
        raise FileNotFoundError(f"Model input CSV not found: {args.model_input_csv}")
    if not args.raw_case_csv.exists():
        raise FileNotFoundError(f"Raw case CSV not found: {args.raw_case_csv}")
    if not args.rare_agent_script.exists():
        raise FileNotFoundError(f"Reusable rPLT helper script not found: {args.rare_agent_script}")
    if not (args.phase8_root / "models" / "no_pain_race").exists():
        raise FileNotFoundError(f"no_pain_race model directory not found under {args.phase8_root}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")


def validate_llm_environment(args: argparse.Namespace, helper_mod: Any) -> None:
    if not requires_llm(args):
        return
    missing = []
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        missing.append("OPENAI_API_KEY")
    if not (
        os.environ.get("OPENAI_CHAT_ENDPOINT", "").strip()
        or os.environ.get("OPENAI_ENDPOINT", "").strip()
        or os.environ.get("OPENAI_BASE_URL", "").strip()
        or os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
    ):
        missing.append("OPENAI_ENDPOINT or OPENAI_CHAT_ENDPOINT or OPENAI_BASE_URL or AZURE_OPENAI_ENDPOINT")
    if not helper_mod.get_model_name(args):
        missing.append("OPEN_CHAT_MODEL or ED_TRIAGE_MODEL or OPENAI_MODEL or --llm-model")
    if missing:
        raise RuntimeError("rPLT LLM stages require API configuration. Missing: " + "; ".join(missing))


def main() -> int:
    args = parse_args()
    validate_args(args)
    helper_mod = load_module(args.rare_agent_script, "rplt_conversation_helper")
    if not args.dry_run:
        validate_llm_environment(args, helper_mod)

    expected_rows = args.limit
    if expected_rows is None:
        with args.model_input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            expected_rows = max(sum(1 for _ in handle) - 1, 0)

    print(f"[rPLT] model_input_csv={args.model_input_csv}", flush=True)
    print(f"[rPLT] raw_case_csv={args.raw_case_csv}", flush=True)
    print(f"[rPLT] output_root={args.output_root}", flush=True)
    print(f"[rPLT] stop_after={args.stop_after}", flush=True)

    if args.dry_run:
        print("[rPLT] Dry run only; no stage will be executed.", flush=True)
        return 0

    model_df = load_model_input(args, expected_rows)
    if should_stop(args, "prepare"):
        if not args.no_normalize_output_names:
            normalize_rplt_output_names(args.output_root)
        return 0

    if args.resume and csv_is_complete(prediction_paths(args.output_root), len(model_df)):
        pred_df = load_resume_csv(prediction_paths(args.output_root), "predictions")
    else:
        print("[rPLT] Stage 2/6: no_pain_race predictions", flush=True)
        pred_df = helper_mod.run_predictions(model_df, args.phase8_root, args.output_root)
    if should_stop(args, "predict"):
        if not args.no_normalize_output_names:
            normalize_rplt_output_names(args.output_root)
        return 0

    model = helper_mod.get_model_name(args)
    throttle = helper_mod.ChatThrottle(
        request_interval_seconds=max(0.0, args.llm_request_interval_seconds),
        rate_limit_cooldown_seconds=max(1.0, args.rate_limit_cooldown_seconds),
        max_retries=max(1, args.llm_max_retries),
    )

    if args.resume and csv_is_complete(suggestion_paths(args.output_root), len(pred_df)):
        suggestions_df = load_resume_csv(suggestion_paths(args.output_root), "patient suggestions")
        suggestion_client = None
    else:
        print("[rPLT] Stage 3/6: patient-facing suggestions", flush=True)
        suggestion_client = None if args.suggestion_fallback_only else helper_mod.build_client()
        suggestions_df = helper_mod.run_patient_suggestions(
            pred_df,
            model_df,
            args.output_root,
            suggestion_client,
            model,
            throttle,
        )
    if should_stop(args, "suggest"):
        if not args.no_normalize_output_names:
            normalize_rplt_output_names(args.output_root)
        return 0

    client = suggestion_client or helper_mod.build_client()
    if (
        args.resume
        and csv_is_complete(non_conversation_paths(args.output_root), len(suggestions_df))
        and csv_is_complete(conversation_paths(args.output_root), len(suggestions_df))
    ):
        non_conv_df = load_resume_csv(non_conversation_paths(args.output_root), "non-conversation text")
        conv_df = load_resume_csv(conversation_paths(args.output_root), "conversation logs")
    else:
        print("[rPLT] Stage 4/6: conversation logs", flush=True)
        non_conv_df, conv_df = helper_mod.run_conversation_outputs(
            phase8_root=args.phase8_root,
            cases_csv=args.raw_case_csv,
            model_df=model_df,
            suggestions_df=suggestions_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )
    if should_stop(args, "conversation"):
        if not args.no_normalize_output_names:
            normalize_rplt_output_names(args.output_root)
        return 0

    if args.resume and csv_is_complete(sbar_paths(args.output_root), len(suggestions_df)):
        sbar_df = load_resume_csv(sbar_paths(args.output_root), "SBAR summaries")
    else:
        print("[rPLT] Stage 5/6: SBAR summaries", flush=True)
        sbar_df = helper_mod.run_sbar_outputs(
            phase8_root=args.phase8_root,
            suggestions_df=suggestions_df,
            non_conv_df=non_conv_df,
            conv_df=conv_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )

    if args.resume and csv_is_complete(final_table_paths(args.output_root), len(suggestions_df)):
        final_table_df = load_resume_csv(final_table_paths(args.output_root), "final case table")
    else:
        final_table_df = helper_mod.build_final_case_table(
            suggestions_df,
            conv_df,
            sbar_df,
            args.output_root,
        )
    if should_stop(args, "sbar"):
        if not args.no_normalize_output_names:
            normalize_rplt_output_names(args.output_root)
        return 0

    if args.resume and csv_is_complete(diagnosis_review_paths(args.output_root), len(final_table_df)):
        load_resume_csv(diagnosis_review_paths(args.output_root), "diagnosis review table")
    else:
        print("[rPLT] Stage 6/6: main and differential diagnoses", flush=True)
        helper_mod.run_diagnosis_outputs(
            phase8_root=args.phase8_root,
            final_table_df=final_table_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )

    if not args.no_normalize_output_names:
        normalize_rplt_output_names(args.output_root)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("[rPLT] FATAL ERROR", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
