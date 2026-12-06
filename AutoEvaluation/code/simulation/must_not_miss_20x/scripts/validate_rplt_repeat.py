#!/usr/bin/env python3
"""Validate unchanged rPLT stage outputs and metadata, without clinical text in report."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

STAGES = {
    "model_input": ("model_input_for_tree_{tag}.csv", ["subject_id", "hadm_id", "acuity", "acuity_new4"]),
    "prediction": ("validate_no_pain_race_{tag}/case_predictions_{tag}.csv", ["subject_id", "hadm_id", "y_true", "baseline_pred", "corrected_pred"]),
    "suggestion": ("patient_suggestion_{tag}/patient_suggestions_{tag}.csv", ["subject_id", "hadm_id", "predicted_esi", "final_patient_facing_suggestion", "decision_source"]),
    "non_conversation": ("conversation_{tag}/non_conversation_xcc_{tag}.csv", ["subject_id", "hadm_id", "non_conversation_text"]),
    "conversation": ("conversation_{tag}/conversation_log_{tag}.csv", ["subject_id", "hadm_id", "triage_chat"]),
    "sbar": ("sbar_{tag}/phase8v2_sbar_summaries_{tag}.csv", ["subject_id", "hadm_id", "situation", "background", "assessment", "recommendation", "sbar_summary"]),
    "final_table": ("final_tables_{tag}/final_case_table_{tag}.csv", ["Patient ID", "Triage level ESI level", "Predicted patient facing suggestion", "Conversation log", "AI generated summary"]),
    "diagnosis": ("diagnosis_{tag}/case_diagnoses_{tag}.csv", ["subject_id", "hadm_id", "Main Diagnosis", "Differential diagnosis"]),
    "review": ("diagnosis_{tag}/final_case_table_for_review_{tag}.csv", ["Patient ID", "Triage level ESI level", "Main Diagnosis", "Differential diagnosis", "Predicted patient facing suggestion", "Conversation log", "AI generated summary"]),
}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def case_key(row):
    subject, hadm = row.get("subject_id", ""), row.get("hadm_id", "")
    if not (subject and hadm):
        patient = row.get("Patient ID", "")
        if "_" in patient:
            subject, hadm = patient.split("_", 1)
    return str(subject).strip(), str(hadm).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_repeat(repeat_root, model_input, metadata_path, expected_cases, expected_model, expected_returned_model="gpt-chat-latest"):
    header, source_rows = load_csv(model_input)
    expected_keys = [case_key(row) for row in source_rows]
    errors, warnings, quality_flags, reports = [], [], [], {}
    if len(source_rows) != expected_cases or len(set(expected_keys)) != expected_cases:
        errors.append("Source matrix case count or unique IDs mismatch")
    if len(header) != 173:
        errors.append("Source matrix does not have audited 173 columns")
    gold = {case_key(row): row.get("acuity_new4", "") for row in source_rows}
    source_by_key = {case_key(row): row for row in source_rows}
    loaded = {}
    for stage, (pattern, required) in STAGES.items():
        candidates = [repeat_root / pattern.format(tag=tag) for tag in ("rPLT", "Agent")]
        available = [path for path in candidates if path.is_file()]
        if len(available) != 1:
            errors.append(f"{stage}: expected one stage file, found {len(available)}")
            continue
        path = available[0]
        columns, rows = load_csv(path)
        keys = [case_key(row) for row in rows]
        missing_columns = [column for column in required if column not in columns]
        blank_cells = sum(not str(row.get(column, "")).strip() for row in rows for column in required)
        stage_errors = []
        if missing_columns:
            stage_errors.append("missing required columns")
        if len(rows) != expected_cases or len(set(keys)) != expected_cases or set(keys) != set(expected_keys):
            stage_errors.append("case count, duplicate IDs, or case key set mismatch")
        if blank_cells:
            stage_errors.append(f"{blank_cells} blank required cells")
        if stage == "model_input":
            if columns != header or any(row != source_by_key.get(case_key(row)) for row in rows):
                stage_errors.append("Copied input values/header differ from preserved prepared matrix")
        elif stage == "prediction":
            if any(row.get("y_true") != gold.get(case_key(row)) for row in rows):
                stage_errors.append("gold reference labels differ from input")
            if any(row.get(field) not in {"1", "2", "3", "4"} for row in rows for field in ("baseline_pred", "corrected_pred")):
                stage_errors.append("predicted ESI outside existing four classes")
        elif stage == "suggestion":
            fallback_count = sum(row.get("decision_source") != "gpt_all" for row in rows)
            if fallback_count:
                quality_flags.append(f"{fallback_count} suggestion outputs use fallback or no candidate; preserved without rerun")
        errors.extend(f"{stage}: {message}" for message in stage_errors)
        reports[stage] = {"path": str(path), "rows": len(rows), "columns": len(columns), "unique_case_keys": len(set(keys)),
                          "case_keys_match": set(keys) == set(expected_keys), "required_blank_cells": blank_cells,
                          "sha256": digest(path), "status": "FAIL" if stage_errors else "PASS"}
        loaded[stage] = {case_key(row): row for row in rows}
    for key in expected_keys:
        prediction = loaded.get("prediction", {}).get(key, {})
        suggestion = loaded.get("suggestion", {}).get(key, {})
        review = loaded.get("review", {}).get(key, {})
        if prediction and suggestion and prediction.get("corrected_pred") != suggestion.get("predicted_esi"):
            errors.append("Prediction and suggestion ESI mismatch for at least one case")
        if suggestion and review and suggestion.get("predicted_esi") != review.get("Triage level ESI level"):
            errors.append("Suggestion and final review ESI mismatch for at least one case")
        for column in ("Main Diagnosis", "Differential diagnosis"):
            diagnosis = loaded.get("diagnosis", {}).get(key, {})
            if diagnosis and review and diagnosis.get(column) != review.get(column):
                errors.append("Diagnosis and final review text mismatch for at least one case")
    trace_summary = {"path": str(metadata_path)}
    if not metadata_path.is_file():
        errors.append("API metadata trace missing; actual response models unverified")
    else:
        events = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
        successes = [event for event in events if event.get("event") == "api_success"]
        api_errors = [event for event in events if event.get("event") == "api_error"]
        fallbacks = [event for event in events if event.get("event") == "fallback_output"]
        actual_models = Counter(str(event.get("returned_model")) for event in successes)
        requested_models = Counter(str(event.get("requested_model")) for event in successes + api_errors)
        finish_reasons = Counter(str(reason) for event in successes for reason in event.get("finish_reasons", []))
        exits = [event for event in events if event.get("event") == "pipeline_exit"]
        if set(requested_models) != {expected_model}:
            errors.append("Requested API model does not exclusively match configured deployment")
        if set(actual_models) != {expected_returned_model}:
            quality_flags.append("Observed provider model identifier differs from current protocol probe or no successful response was received")
        if set(finish_reasons) - {"stop", "None"}:
            quality_flags.append("API finish reasons include incomplete or filtered output")
        if any(not present for event in successes for present in event.get("choice_content_present", [])):
            quality_flags.append("At least one successful Chat Completions response has no text content")
        if any(present for event in successes for present in event.get("choice_refusal_present", [])):
            quality_flags.append("At least one successful Chat Completions response carries a refusal")
        if any(event.get("response_status") not in {None, "completed"} for event in successes):
            quality_flags.append("Responses API status includes incomplete output")
        if fallbacks:
            quality_flags.append(f"{len(fallbacks)} SBAR/diagnosis fallback outputs detected; preserved without rerun")
        if not exits or exits[-1].get("exit_code") not in {0, None}:
            errors.append("Metadata trace lacks successful pipeline exit")
        unrecovered = []
        for error in api_errors:
            recovered = any(success.get("request_fingerprint_sha256") == error.get("request_fingerprint_sha256")
                            and success.get("request_id", 0) > error.get("request_id", 0)
                            and success.get("run_id") == error.get("run_id") for success in successes)
            if not recovered:
                unrecovered.append(error)
        if unrecovered:
            quality_flags.append(f"{len(unrecovered)} API errors lack later success for same request fingerprint; review skipped/fallback outputs")
        if api_errors:
            warnings.append(f"{len(api_errors)} API error attempts recorded ({len(unrecovered)} unrecovered)")
        generalized = [event for event in events if event.get("event") == "generalized_content_retry"]
        if generalized:
            quality_flags.append(f"{len(generalized)} original-code generalized-content retry events; retain labels")
        trace_summary.update({"sha256": digest(metadata_path), "events": len(events), "successful_sdk_calls": len(successes),
                              "unique_success_response_ids": len({event.get("response_id") for event in successes if event.get("response_id")}),
                              "returned_models": dict(actual_models), "requested_models": dict(requested_models),
                              "api_error_attempts": len(api_errors), "unrecovered_api_errors": len(unrecovered),
                              "fallback_outputs": len(fallbacks), "generalized_content_retry_events": len(generalized),
                              "finish_reasons": dict(finish_reasons),
                              "observed_stages": dict(Counter(event.get("stage") for event in successes))})
    return {"schema_version": 1, "status": "FAIL" if errors else ("PASS_WITH_FLAGS" if quality_flags else "PASS"),
            "structurally_complete": not errors, "expected_cases": expected_cases,
            "configured_model": expected_model, "expected_provider_returned_identifier": expected_returned_model,
            "configured_and_returned_identifiers_are_distinct": expected_model != expected_returned_model,
            "input_sha256": digest(model_input), "stages": reports,
            "api_metadata": trace_summary, "errors": list(dict.fromkeys(errors)), "quality_flags": list(dict.fromkeys(quality_flags)), "warnings": warnings,
            "clinical_text_in_validation_report": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-root", type=Path, required=True)
    parser.add_argument("--model-input", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path)
    parser.add_argument("--expected-cases", type=int, default=12)
    parser.add_argument("--expected-model", default="gpt-5.2-chat")
    parser.add_argument("--expected-returned-model", default="gpt-chat-latest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-quality", action="store_true", help="Return nonzero also for preserved quality flags; never modifies or retries outputs.")
    args = parser.parse_args()
    report = validate_repeat(args.repeat_root, args.model_input, args.metadata_path or args.repeat_root / "api_metadata.jsonl",
                             args.expected_cases, args.expected_model, args.expected_returned_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "structurally_complete": report["structurally_complete"], "stages": len(report["stages"]), "errors": report["errors"], "quality_flags": report["quality_flags"], "warnings": report["warnings"]}))
    raise SystemExit(0 if report["structurally_complete"] and not (args.strict_quality and report["quality_flags"]) else 1)


if __name__ == "__main__":
    main()
