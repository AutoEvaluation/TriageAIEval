#!/usr/bin/env python3
"""Read-only gate matching the rare-case PLT scorer's session selection.

No API calls, model inference, patient-text output, or session mutations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


SUGGESTIONS = {
    "Call an ambulance", "Seek Emergency Care", "Seek Urgent Medical Care",
    "See Primary Care, Non Urgent", "Self Care",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value) -> str:
    return str(value).strip() if value is not None else ""


def check_session(session: dict, path: Path, expected_model: str) -> dict:
    errors, warnings = [], []
    if session.get("status") != "completed":
        errors.append("status_not_completed")
    final = session.get("final_result")
    if not isinstance(final, dict) or not final:
        errors.append("final_result_missing")
        final = {}
    if final.get("esi_level") not in (1, 2, 3, 4, 5):
        errors.append("esi_level_invalid")
    if final.get("suggestion_category") not in SUGGESTIONS:
        errors.append("suggestion_category_invalid")
    summary = final.get("generated_summary") or {}
    if not clean(summary.get("primary_diagnosis")):
        errors.append("primary_diagnosis_missing")
    dx = summary.get("differential_diagnoses")
    if not isinstance(dx, list) or not 2 <= len(dx) <= 3 or any(not clean(x) for x in dx):
        errors.append("differential_diagnoses_invalid")
    sbar = clean(summary.get("summary"))
    if not sbar:
        errors.append("summary_missing")
    if any(not re.search(rf"(?im)^\s*(?:\*\*)?{label}:", sbar) for label in (
        "Situation", "Background", "Assessment", "Recommendation"
    )):
        warnings.append("summary_section_labels_incomplete")
    if not session.get("transcript"):
        errors.append("transcript_missing")
    if clean((session.get("config") or {}).get("model")) != expected_model:
        errors.append("requested_model_mismatch")
    observed = Counter()
    fallbacks = 0
    for record in (session.get("turn_records") or []) + (session.get("patient_turn_records") or []):
        model = clean((record.get("response") or {}).get("model"))
        if model:
            observed[model] += 1
        fallbacks += bool(record.get("error"))
    if any(model != expected_model for model in observed):
        errors.append("returned_model_mismatch")
    if not observed:
        warnings.append("no_returned_model_recorded")
    if fallbacks:
        warnings.append("patient_or_agent_fallback_recorded")
    if session.get("validation_warnings"):
        warnings.append("accepted_validation_warnings_present")
    md = path.with_suffix(".md")
    if not md.is_file() or md.stat().st_size == 0:
        errors.append("matching_markdown_missing_or_empty")
    return {
        "errors": errors, "warnings": warnings,
        "json_path": str(path), "markdown_path": str(md),
        "json_sha256": sha(path),
        "markdown_sha256": sha(md) if md.is_file() else None,
        "observed_models": dict(observed),
        "transcript_turns": len(session.get("transcript") or []),
        "assistant_question_turns": final.get("assistant_question_turns"),
        "validation_warning_count": len(session.get("validation_warnings") or []),
        "fallback_record_count": fallbacks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--expected-model", default="gpt-5.2-chat")
    parser.add_argument("--expected-cases", type=int, default=12)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    with args.cases_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(clean(r["Subject ID"]), clean(r["HADM ID"])) for r in rows]
    if len(keys) != args.expected_cases or len(set(keys)) != len(keys) or any(not all(k) for k in keys):
        raise ValueError("Input cohort keys/count invalid")
    expected = set(keys)
    gold = {k: clean(row.get("ESI Level")) for k, row in zip(keys, rows)}
    output = {
        "validator": "rare-case PLT scorer compatible, read-only",
        "cases_csv_sha256": sha(args.cases_csv), "expected_cases": len(keys),
        "expected_model": args.expected_model, "repeats": [],
    }
    all_ok = True
    for repeat in range(args.repeat_start, args.repeat_end + 1):
        repeat_dir = args.output_root / f"repeat_{repeat:02d}"
        grouped, unreadable, ignored = {}, [], []
        statuses = Counter()
        for path in sorted(repeat_dir.glob("*.json")):
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                unreadable.append(str(path))
                continue
            meta = session.get("case_metadata") or {}
            key = (clean(meta.get("subject_id")), clean(meta.get("hadm_id")))
            if not all(key):
                ignored.append(str(path))
                continue
            grouped.setdefault(key, []).append((session, path))
            statuses[clean(session.get("status"))] += 1
        selected = []
        for key, sessions in grouped.items():
            completed = [(s, p) for s, p in sessions if s.get("status") == "completed" and s.get("final_result")]
            candidates = completed or sessions
            session, path = sorted(candidates, key=lambda item: clean(item[0].get("ended_at")) or clean(item[0].get("started_at")))[-1]
            entry = check_session(session, path, args.expected_model)
            entry["subject_id"], entry["hadm_id"] = key
            entry["session_candidates"] = len(sessions)
            if key in gold and clean((session.get("case_metadata") or {}).get("ground_truth_esi")) != gold[key]:
                entry["errors"].append("gold_esi_metadata_mismatch")
            selected.append(entry)
        missing, extra = expected - set(grouped), set(grouped) - expected
        ok = not (missing or extra or unreadable or any(s["errors"] for s in selected))
        all_ok = all_ok and ok
        output["repeats"].append({
            "repeat": repeat, "passed": ok,
            "selected_case_count": len(selected), "missing_case_keys": sorted(missing),
            "unexpected_case_keys": sorted(extra), "session_status_counts": dict(statuses),
            "unreadable_json_paths": unreadable, "ignored_non_session_json_paths": ignored,
            "selected_sessions": selected,
        })
    output["passed"] = all_ok
    output["expected_selected_rows"] = len(keys) * (args.repeat_end - args.repeat_start + 1)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.result.chmod(0o600)
    print(json.dumps({"passed": all_ok, "repeats_checked": len(output["repeats"]), "expected_selected_rows": output["expected_selected_rows"], "result": str(args.result)}))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
