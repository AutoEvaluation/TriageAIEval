#!/usr/bin/env python3
"""Gate complete repeats, run unchanged offline scorers, and collect safe evidence.

This program makes no API requests and never modifies simulation outputs. Clinical
disagreements, provider aliases, and original-code fallback outputs are retained.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import subprocess
import sys


RPLT_STAGES = {
    "model_input_for_tree_rPLT.csv": ["subject_id", "hadm_id", "acuity", "acuity_new4"],
    "validate_no_pain_race_rPLT/case_predictions_rPLT.csv": ["subject_id", "hadm_id", "y_true", "baseline_pred", "corrected_pred"],
    "patient_suggestion_rPLT/patient_suggestions_rPLT.csv": ["subject_id", "hadm_id", "predicted_esi", "final_patient_facing_suggestion", "decision_source"],
    "conversation_rPLT/non_conversation_xcc_rPLT.csv": ["subject_id", "hadm_id", "non_conversation_text"],
    "conversation_rPLT/conversation_log_rPLT.csv": ["subject_id", "hadm_id", "triage_chat"],
    "sbar_rPLT/phase8v2_sbar_summaries_rPLT.csv": ["subject_id", "hadm_id", "situation", "background", "assessment", "recommendation", "sbar_summary"],
    "final_tables_rPLT/final_case_table_rPLT.csv": ["Patient ID", "Triage level ESI level", "Predicted patient facing suggestion", "Conversation log", "AI generated summary"],
    "diagnosis_rPLT/case_diagnoses_rPLT.csv": ["subject_id", "hadm_id", "Main Diagnosis", "Differential diagnosis"],
    "diagnosis_rPLT/final_case_table_for_review_rPLT.csv": ["Patient ID", "Triage level ESI level", "Main Diagnosis", "Differential diagnosis", "Predicted patient facing suggestion", "Conversation log", "AI generated summary"],
}
METRICS_NOTE = (
    "Majority fractions and Bio_ClinicalBERT cosine similarities describe consistency "
    "between repeated outputs for the same case; they do not measure diagnostic "
    "accuracy, gold-ESI accuracy, undertriage, or must-not-miss diagnosis detection."
)


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    return "" if value is None else str(value).strip()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.chmod(0o600)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def key(row):
    subject, hadm = clean(row.get("subject_id")), clean(row.get("hadm_id"))
    if not (subject and hadm):
        subject, hadm = clean(row.get("Subject ID")), clean(row.get("HADM ID"))
    if not (subject and hadm):
        patient = clean(row.get("Patient ID"))
        if "_" in patient:
            subject, hadm = patient.split("_", 1)
    return subject, hadm


def summary_file(path):
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def validate_plt(root, expected, requested):
    errors, flags, files, selected = [], [], [], []
    grouped = {}
    for path in sorted(root.glob("*.json")):
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            errors.append("Unreadable PLT session JSON")
            continue
        if not isinstance(session, dict) or not session.get("case_metadata"):
            continue
        case = key(session.get("case_metadata") or {})
        if all(case):
            grouped.setdefault(case, []).append((session, path))
    if set(grouped) != expected:
        errors.append("PLT session cohort keys do not exactly match the 12 input cases")
    for case, candidates in grouped.items():
        completed = [(s, p) for s, p in candidates if s.get("status") == "completed" and s.get("final_result")]
        chosen = completed or candidates
        session, path = sorted(chosen, key=lambda item: clean(item[0].get("ended_at")) or clean(item[0].get("started_at")))[-1]
        final = session.get("final_result") or {}
        generated = final.get("generated_summary") or {}
        if session.get("status") != "completed" or not final:
            errors.append("At least one selected PLT session is incomplete")
        if final.get("esi_level") not in (1, 2, 3, 4, 5):
            errors.append("Selected PLT final ESI is missing or invalid")
        required_text = [final.get("suggestion_category"), generated.get("primary_diagnosis"), generated.get("summary")]
        differentials = generated.get("differential_diagnoses")
        if any(not clean(value) for value in required_text) or not isinstance(differentials, list) or not differentials or any(not clean(x) for x in differentials):
            errors.append("Selected PLT final output has a missing required field")
        if not session.get("transcript"):
            errors.append("Selected PLT transcript is missing")
        md = path.with_suffix(".md")
        if not md.is_file() or not md.stat().st_size:
            errors.append("Selected PLT Markdown is missing or empty")
        else:
            files.append(summary_file(md))
        files.append(summary_file(path))
        records = (session.get("turn_records") or []) + (session.get("patient_turn_records") or [])
        actual = sorted({clean((record.get("response") or {}).get("model")) for record in records if clean((record.get("response") or {}).get("model"))})
        warning_count = len(session.get("validation_warnings") or [])
        fallback_count = sum(bool(record.get("error")) for record in records)
        if warning_count:
            flags.append("PLT accepted validation warnings retained")
        if fallback_count:
            flags.append("PLT patient/agent fallback records retained")
        if clean((session.get("config") or {}).get("model")) != requested:
            flags.append("PLT requested-model metadata differs from the experiment protocol")
        if any(model != requested for model in actual):
            flags.append("PLT provider returned-model alias differs from the requested deployment; retained")
        selected.append({"subject_id": case[0], "hadm_id": case[1], "json_path": str(path),
                         "markdown_path": str(md), "observed_returned_models": actual,
                         "validation_warning_count": warning_count, "fallback_record_count": fallback_count,
                         "selected_from_sessions": len(candidates)})
    return {"errors": sorted(set(errors)), "flags": sorted(set(flags)), "files": files,
            "selected_sessions": selected, "selected_cases": len(selected),
            "quality_warning_count": sum(s["validation_warning_count"] for s in selected),
            "session_fallback_record_count": sum(s["fallback_record_count"] for s in selected)}


def validate_rplt(root, expected, matrix_columns, matrix_by_key):
    errors, flags, files, stages, loaded = [], [], [], {}, {}
    for relative, required in RPLT_STAGES.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"Missing rPLT stage file: {relative}")
            continue
        columns, rows = csv_rows(path)
        keys = [key(row) for row in rows]
        if len(rows) != len(expected) or len(set(keys)) != len(expected) or set(keys) != expected:
            errors.append(f"rPLT stage row count or cohort keys differ: {relative}")
        if not set(required).issubset(columns) or any(not clean(row.get(field)) for row in rows for field in required):
            errors.append(f"rPLT stage has missing required fields: {relative}")
        if relative == "model_input_for_tree_rPLT.csv":
            if columns != matrix_columns or any(row != matrix_by_key.get(key(row)) for row in rows):
                errors.append("rPLT copied input differs from the preserved model input")
        if relative.startswith("patient_suggestion_"):
            count = sum(row.get("decision_source") != "gpt_all" for row in rows)
            if count:
                flags.append(f"{count} rPLT suggestion fallback/no-candidate outputs retained")
        stages[relative] = {"rows": len(rows), "columns": len(columns), "unique_case_keys": len(set(keys))}
        loaded[relative] = {key(row): row for row in rows}
        files.append(summary_file(path))
    prediction = loaded.get("validate_no_pain_race_rPLT/case_predictions_rPLT.csv", {})
    suggestion = loaded.get("patient_suggestion_rPLT/patient_suggestions_rPLT.csv", {})
    diagnosis = loaded.get("diagnosis_rPLT/case_diagnoses_rPLT.csv", {})
    review = loaded.get("diagnosis_rPLT/final_case_table_for_review_rPLT.csv", {})
    for case in expected:
        p, s, d, r = prediction.get(case, {}), suggestion.get(case, {}), diagnosis.get(case, {}), review.get(case, {})
        if p and (p.get("corrected_pred") not in {"1", "2", "3", "4"} or p.get("y_true") != matrix_by_key[case].get("acuity_new4")):
            errors.append("rPLT prediction schema or reference ESI metadata mismatch")
        if p and s and p.get("corrected_pred") != s.get("predicted_esi"):
            errors.append("rPLT ESI differs between prediction and suggestion stages")
        if s and r and s.get("predicted_esi") != r.get("Triage level ESI level"):
            errors.append("rPLT ESI differs between suggestion and review stages")
        if d and r and any(d.get(field) != r.get(field) for field in ("Main Diagnosis", "Differential diagnosis")):
            errors.append("rPLT diagnosis differs between diagnosis and review stages")
    return {"errors": sorted(set(errors)), "flags": sorted(set(flags)), "files": files, "stages": stages}


def trace_evidence(path):
    events, flags = [], []
    if not path.is_file():
        return {"path": str(path), "missing": True, "flags": ["API metadata trace missing"], "responses": {}}
    malformed = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
                else:
                    malformed += 1
            except json.JSONDecodeError:
                malformed += 1
    successes = [e for e in events if e.get("event") == "api_success"]
    errors = [e for e in events if e.get("event") == "api_error"]
    responses = {}
    missing_ids = 0
    for index, event in enumerate(successes):
        identity = clean(event.get("response_id"))
        if not identity:
            missing_ids += 1
            identity = "missing-response-id:" + ":".join([clean(event.get("run_id")), clean(event.get("request_id")), str(index)])
        if identity not in responses:
            responses[identity] = {"requested_models": set(), "returned_models": set(), "usage": {}}
        response = responses[identity]
        for field in ("requested_model", "returned_model"):
            if clean(event.get(field)):
                response[field + "s"].add(clean(event[field]))
        for field, value in (event.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                response["usage"][field] = value
    http = [e for e in events if e.get("event") == "http_response_metadata"]
    counts = Counter(clean(e.get("event")) for e in events)
    fallbacks = Counter(clean(e.get("function")) for e in events if e.get("event") == "fallback_output")
    suggestion_sources = Counter(clean(e.get("source")) for e in events if e.get("event") == "suggestion_source")
    reasons = Counter(clean(reason) for event in successes for reason in event.get("finish_reasons", []))
    nontext = sum(any(not x for x in event.get("choice_content_present", [])) for event in successes)
    refusals = sum(any(event.get("choice_refusal_present", [])) for event in successes)
    incomplete = sum(event.get("response_status") not in (None, "completed") for event in successes)
    exits = [e for e in events if e.get("event") == "pipeline_exit"]
    if malformed:
        flags.append("Malformed metadata lines retained as an evidence limitation")
    if missing_ids:
        flags.append("Successful SDK events without response_id cannot be deduplicated with certainty")
    if not successes:
        flags.append("No successful API response identity observed")
    if fallbacks:
        flags.append("Original-code SBAR/diagnosis fallback outputs retained")
    if counts["generalized_content_retry"]:
        flags.append("Original-code generalized-content retries retained")
    if counts["empty_optional_additional_questions"]:
        flags.append("Empty optional additional questions retained")
    if set(reasons) - {"stop", "", "None"} or nontext or refusals or incomplete:
        flags.append("API metadata includes incomplete, filtered, refused, or nontext responses; completed outputs retained")
    if errors:
        flags.append("API error attempts observed; original completed outcomes retained")
    if not exits or exits[-1].get("exit_code") not in (0, None):
        flags.append("Metadata trace lacks a final successful pipeline exit")
    observers = sorted({int(e.get("observer_version", 1)) for e in events if e.get("event") == "pipeline_start"})
    requested = Counter(model for response in responses.values() for model in response["requested_models"])
    returned = Counter(model for response in responses.values() for model in response["returned_models"])
    usage_totals = Counter()
    for response in responses.values():
        usage = response["usage"]
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            alias = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens"}.get(field)
            value = usage.get(field, usage.get(alias) if alias else None)
            if isinstance(value, (int, float)):
                usage_totals[field] += value
    return {**summary_file(path), "missing": False, "events": len(events), "malformed_lines": malformed,
            "event_counts": dict(counts), "observer_versions": observers,
            "successful_sdk_events": len(successes), "unique_success_responses": len(responses),
            "duplicate_success_events_removed": len(successes) - len(responses),
            "success_events_without_response_id": missing_ids,
            "requested_models_unique_responses": dict(requested), "returned_models_unique_responses": dict(returned),
            "usage_tokens_unique_responses": dict(usage_totals),
            "api_error_events": len(errors), "sdk_429_error_events": sum(e.get("status_code") == 429 for e in errors),
            "http_response_events": len(http), "http_429_responses": sum(e.get("status_code") == 429 for e in http),
            "http_status_counts": dict(Counter(str(e.get("status_code")) for e in http)),
            "fallback_events_by_function": dict(fallbacks), "suggestion_sources": dict(suggestion_sources),
            "generalized_content_retry_events": counts["generalized_content_retry"],
            "empty_optional_additional_questions": counts["empty_optional_additional_questions"],
            "finish_reason_sdk_events": dict(reasons), "successful_nontext_sdk_events": nontext,
            "successful_refusal_sdk_events": refusals, "incomplete_response_status_sdk_events": incomplete,
            "flags": sorted(set(flags)), "responses": responses}


def aggregate_model_evidence(exp, manifest, pipelines, preflight):
    result = {"schema_version": 1, "created_utc": now(), "report_models": {}, "pipelines": {},
              "quality_policy": "Preserve all structurally complete outcomes, including PASS_WITH_FLAGS and fallbacks; no outcome exclusion.",
              "metrics_semantics": METRICS_NOTE,
              "identity_limit": "Requested deployment and provider-returned identifiers are recorded separately; aliases do not establish an immutable identical backend snapshot.",
              "rate_limit_limitations": "HTTP429 counts cover only observer-v2 HTTP events. SDK429 counts are exception events and may be nested; do not add them to HTTP429 or interpret them as all provider throttles.",
              "clinical_text_in_evidence": False}
    existing = exp / "model_evidence.json"
    if existing.is_file():
        previous = json.loads(existing.read_text())
        for field in ("report_models", "pipelines"):
            result[field].update(previous.get(field) or {})
    for pipeline in pipelines:
        traces, responses, flags = [], {}, []
        for repeat in range(1, 21):
            trace = trace_evidence(exp / f"runs/{pipeline}_20x/repeat_{repeat:02d}/api_metadata.jsonl")
            for identity, response in trace.pop("responses").items():
                if identity not in responses:
                    responses[identity] = response
                else:
                    for field in ("requested_models", "returned_models"):
                        responses[identity][field].update(response[field])
                    responses[identity]["usage"].update(response["usage"])
            trace["repeat"] = repeat
            traces.append(trace)
            flags.extend(trace["flags"])
        requested = Counter(model for r in responses.values() for model in r["requested_models"])
        returned = Counter(model for r in responses.values() for model in r["returned_models"])
        deployment = manifest["user_authorized_models"][pipeline]
        if set(requested) != {deployment}:
            flags.append("Requested models in observed responses differ from the configured deployment or evidence is incomplete")
        if set(returned) != {deployment}:
            flags.append("Provider-returned model identifiers differ from the requested deployment; preserve aliases in report")
        if set(returned) != {manifest.get("provider_identifiers_from_probes", {}).get(pipeline)}:
            flags.append("Provider-returned identifiers differ from the initial protocol probe or evidence is incomplete")
        for repeat in preflight[pipeline]["repeats"]:
            flags.extend(repeat["flags"])
        counters = ("api_error_events", "sdk_429_error_events", "http_429_responses", "http_response_events",
                    "generalized_content_retry_events", "empty_optional_additional_questions")
        result["report_models"][pipeline] = {"deployment": deployment, "returned_models": sorted(returned)}
        result["pipelines"][pipeline] = {
            "status": "PASS_WITH_FLAGS" if flags else "PASS", "structurally_complete": preflight[pipeline]["structurally_complete"],
            "requested_models_unique_responses": dict(requested), "returned_models_unique_responses": dict(returned),
            "unique_success_responses": len(responses),
            "successful_sdk_events": sum(t.get("successful_sdk_events", 0) for t in traces),
            "duplicate_success_events_removed": sum(t.get("successful_sdk_events", 0) for t in traces) - len(responses),
            **{field: sum(t.get(field, 0) for t in traces) for field in counters},
            "fallback_events_by_function": dict(sum((Counter(t.get("fallback_events_by_function") or {}) for t in traces), Counter())),
            "suggestion_sources": dict(sum((Counter(t.get("suggestion_sources") or {}) for t in traces), Counter())),
            "flags": sorted(set(flags)), "traces": traces,
        }
    return result


def validate_score_files(scores, expected, pipeline):
    repeat_path, case_path, pair_path = [scores / name for name in (
        "repeat_level_outputs.csv", "case_stability_scores.csv", "diagnosis_pairwise_similarity.csv")]
    summary_path = scores / "overall_stability_summary.json"
    for path in (repeat_path, case_path, pair_path, summary_path):
        if not path.is_file():
            raise ValueError(f"Missing score artifact: {path.name}")
    _, repeats = csv_rows(repeat_path)
    _, cases = csv_rows(case_path)
    _, pairs = csv_rows(pair_path)
    summary = json.loads(summary_path.read_text())
    expected_rows = {(repeat, *case) for repeat in range(1, 21) for case in expected}
    actual_rows = [(int(row["repeat"]), *key(row)) for row in repeats]
    if len(actual_rows) != 240 or len(set(actual_rows)) != 240 or set(actual_rows) != expected_rows:
        raise ValueError("Scorer repeat-level output is not exactly the 12x20 cohort")
    fields = ["primary_diagnosis", "differential_diagnoses", "generated_summary", "predicted_esi", "suggestion_category"] if pipeline == "PLT" else ["Main Diagnosis", "Differential diagnosis", "AI generated summary", "corrected_pred", "final_patient_facing_suggestion", "Conversation log"]
    if any(not clean(row.get(field)) for row in repeats for field in fields):
        raise ValueError("Scorer repeat-level output has missing required report fields")
    if pipeline == "PLT" and any(row.get("status") != "completed" for row in repeats):
        raise ValueError("Scorer selected an unfinished PLT session")
    if len(cases) != 12 or {key(row) for row in cases} != expected or any(int(row["n_repeats_observed"]) != 20 for row in cases):
        raise ValueError("Case scores are not 12 unique cohort cases each with N20")
    expected_pairs = {(*case, a, b) for case in expected for a, b in combinations(range(1, 21), 2)}
    actual_pairs = [(*key(row), int(row["repeat_a"]), int(row["repeat_b"])) for row in pairs]
    if len(actual_pairs) != 2280 or len(set(actual_pairs)) != 2280 or set(actual_pairs) != expected_pairs:
        raise ValueError("Diagnosis similarities are not exactly 12*C(20,2) unique expected pairs")
    if any(not math.isfinite(float(row[field])) or not -1.00001 <= float(row[field]) <= 1.00001 for row in pairs for field in ("primary_dx_cosine", "all_dx_cosine")):
        raise ValueError("Diagnosis cosine includes nonfinite/out-of-range values")
    if summary.get("pipeline") != pipeline or any(summary.get(field) != target for field, target in {
        "n_repeat_rows": 240, "n_cases": 12, "repeat_min": 1, "repeat_max": 20}.items()):
        raise ValueError("Overall score summary counts/range/pipeline mismatch")
    return {"status": "PASS", "repeat_rows": 240, "cases": 12, "repeats_per_case": 20,
            "diagnosis_pairs": 2280, "metrics_semantics": METRICS_NOTE,
            "files": [summary_file(path) for path in (repeat_path, case_path, pair_path, summary_path)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--pipeline", choices=["all", "PLT", "rPLT"], default="all")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--recompute-scores", action="store_true", help="Explicitly permit rescoring; original simulation outputs remain untouched")
    args = parser.parse_args()
    lock_path = args.experiment.resolve() / "status/finalize_scores.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Separate afterok jobs can finish together. Serialize the small shared
    # evidence/state files and offline scoring so neither branch loses metadata.
    with lock_path.open("a", encoding="utf-8") as lock:
        lock_path.chmod(0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return finalize(args)


def finalize(args):
    exp = args.experiment.resolve()
    manifest = json.loads((exp / "experiment_manifest.json").read_text())
    if manifest.get("cohort_size") != 12 or manifest.get("repeats_per_pipeline") != 20:
        raise ValueError("This finalizer is scoped to the authorized 12case20repeat experiment")
    raw, matrix = Path(manifest["raw_cases"]), Path(manifest["model_input"])
    for path, digest_field in ((raw, "raw_cases_sha256"), (matrix, "model_input_sha256")):
        if sha(path) != manifest[digest_field]:
            raise ValueError("Preserved experiment input hash mismatch")
    _, raw_rows = csv_rows(raw)
    matrix_columns, matrix_rows = csv_rows(matrix)
    expected = {key(row) for row in raw_rows}
    if len(raw_rows) != 12 or len(expected) != 12 or any(not all(case) for case in expected):
        raise ValueError("Source cohort is not 12 unique complete case keys")
    matrix_by_key = {key(row): row for row in matrix_rows}
    if len(matrix_rows) != 12 or set(matrix_by_key) != expected:
        raise ValueError("Prepared rPLT matrix cohort mismatch")
    pipelines = ["PLT", "rPLT"] if args.pipeline == "all" else [args.pipeline]
    preflight = {}
    for pipeline in pipelines:
        repeats = []
        for repeat in range(1, 21):
            root = exp / f"runs/{pipeline}_20x/repeat_{repeat:02d}"
            result = validate_plt(root, expected, manifest["user_authorized_models"][pipeline]) if pipeline == "PLT" else validate_rplt(root, expected, matrix_columns, matrix_by_key)
            result["repeat"] = repeat
            repeats.append(result)
        preflight[pipeline] = {"structurally_complete": not any(r["errors"] for r in repeats), "repeats": repeats}
    structural_path = exp / "status/finalize_scores_structural_validation.json"
    previous_structural = json.loads(structural_path.read_text()) if structural_path.is_file() else {}
    merged_preflight = previous_structural.get("pipelines") or {}
    merged_preflight.update(preflight)
    write_json(structural_path, {"created_utc": now(), "pipelines": merged_preflight, "clinical_text_in_report": False})
    evidence = aggregate_model_evidence(exp, manifest, pipelines, preflight)
    write_json(exp / "model_evidence.json", evidence)
    if any(not p["structurally_complete"] for p in preflight.values()):
        print(json.dumps({"status": "INCOMPLETE", "structural_validation": str(structural_path), "model_evidence": str(exp / "model_evidence.json")}))
        return 1
    if args.validate_only:
        print(json.dumps({"status": "STRUCTURALLY_COMPLETE", "scoring_invoked": False, "model_evidence": str(exp / "model_evidence.json")}))
        return 0
    embedding = args.embedding_model or Path(os.environ.get("TRIAGE_BERT_PATH", ""))
    if not embedding.is_dir():
        raise ValueError("Pass --embedding-model or set TRIAGE_BERT_PATH to a local Bio_ClinicalBERT directory")
    scorer_dir = Path(__file__).resolve().parents[2] / "rare_disease_20x/scripts"
    state_path = exp / "status/finalize_scores_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"schema_version": 1, "pipelines": {}}
    for pipeline in pipelines:
        scorer = scorer_dir / ("compute_plt_stability_scores.py" if pipeline == "PLT" else "compute_rplt_stability_scores.py")
        source_files = [item for repeat in preflight[pipeline]["repeats"] for item in repeat["files"]]
        fingerprint_data = {"raw_sha256": sha(raw), "matrix_sha256": sha(matrix), "scorer_sha256": sha(scorer),
                            "diagnosis_similarity_sha256": sha(scorer_dir / "diagnosis_similarity.py"),
                            "embedding_model_path": str(embedding), "source_files": sorted(source_files, key=lambda item: item["path"])}
        fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
        scores = exp / f"scores/{pipeline}_20x"
        previous = state["pipelines"].get(pipeline, {})
        if previous.get("status") == "COMPLETE" and previous.get("source_fingerprint_sha256") == fingerprint and not args.recompute_scores:
            score_validation = validate_score_files(scores, expected, pipeline)
            state["pipelines"][pipeline]["last_revalidated_utc"] = now()
            state["pipelines"][pipeline]["validation"] = score_validation
            write_json(state_path, state)
            continue
        if (previous or any(scores.glob("*"))) and not args.recompute_scores:
            raise ValueError(f"{pipeline} scoring state/output already exists or inputs changed; inspect before explicit --recompute-scores")
        command = [args.python, str(scorer), "--output-root", str(exp / f"runs/{pipeline}_20x"),
                   "--scores-dir", str(scores), "--repeat-start", "1", "--repeat-end", "20", "--embedding-model", str(embedding)]
        record = {"status": "RUNNING", "started_utc": now(), "source_fingerprint_sha256": fingerprint,
                  "source_fingerprint_inputs": fingerprint_data, "command": command,
                  "scorer_invocations": previous.get("scorer_invocations", 0) + 1}
        state["pipelines"][pipeline] = record
        write_json(state_path, state)
        log_path = exp / f"logs/finalize_scores_{pipeline}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"})
        with log_path.open("w", encoding="utf-8") as log:
            log_path.chmod(0o600)
            rc = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=scorer_dir)
        record.update({"finished_utc": now(), "exit_code": rc, "log": summary_file(log_path)})
        if rc:
            record["status"] = "FAILED"
            write_json(state_path, state)
            raise RuntimeError(f"{pipeline} offline scorer failed; see protected scorer log")
        try:
            record["validation"] = validate_score_files(scores, expected, pipeline)
        except Exception:
            record["status"] = "FAILED_VALIDATION"
            write_json(state_path, state)
            raise
        record["status"] = "COMPLETE"
        write_json(state_path, state)
    complete_pipelines = sorted(p for p, record in state["pipelines"].items() if record.get("status") == "COMPLETE")
    write_json(exp / "status/finalize_scores_summary.json", {
        "created_utc": now(), "status": "COMPLETE", "pipelines": complete_pipelines,
        "per_pipeline": {p: state["pipelines"][p]["validation"] for p in complete_pipelines},
        "model_evidence": str(exp / "model_evidence.json"), "metrics_semantics": METRICS_NOTE,
        "quality_policy": evidence["quality_policy"], "clinical_text_in_report": False})
    print(json.dumps({"status": "COMPLETE", "pipelines": pipelines, "per_pipeline_rows": 240,
                      "per_pipeline_cases": 12, "per_pipeline_pairs": 2280, "model_evidence": str(exp / "model_evidence.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
