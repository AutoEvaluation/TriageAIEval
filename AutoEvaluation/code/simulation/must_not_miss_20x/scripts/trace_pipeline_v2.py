#!/usr/bin/env python3
"""Run an unchanged pipeline with metadata-only synchronous SDK observability.

Usage: python trace_pipeline.py --pipeline-script SCRIPT --metadata-path TRACE -- ARGS
An existing repeat launcher can instead use this as --pipeline-script, with
ORIGINAL_PIPELINE_SCRIPT set to the unchanged single-repeat script.
No prompt, response content, secret, or exception message is recorded here.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time
import uuid

RUN_ID = str(uuid.uuid4())
OBSERVER_VERSION = 2
TRACE_PATH = None
SEQUENCE = 0
RATE_HEADER_WHITELIST = (
    "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
    "retry-after", "retry-after-ms", "x-ms-retry-after-ms",
)


def emit(event, **fields):
    record = {"schema_version": 1, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "run_id": RUN_ID, "pid": os.getpid(), "event": event, **fields}
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def get_value(value, name):
    try:
        result = value.get(name, "")
        if result is None:
            return ""
        return str(result).strip()
    except (AttributeError, TypeError, ValueError):
        return ""


def metadata_context(frame=None):
    """Read only function names and ID fields from stack locals; never text."""
    frame = frame or inspect.currentframe().f_back
    key, stage, substage = {}, None, None
    stage_functions = {
        "run_patient_suggestions": "suggestion", "gpt_pick_suggestion": "suggestion",
        "run_conversation_outputs": "conversation", "build_conversation_text": "conversation",
        "build_non_conversation_text": "non_conversation", "run_sbar_outputs": "sbar",
        "run_diagnosis_outputs": "diagnosis", "call_sbar_response": "sbar",
        "call_diagnosis_text": "diagnosis", "get_patient_response": "patient_simulator",
    }
    substage_names = {
        "generate_llm_additional_questions", "rewrite_question_for_patient", "answer_yes_no_from_hpi",
        "normalize_chief_complaint_with_llm", "build_chief_complaint_free_text_block",
        "build_llm_additional_questions_block", "call_sbar_response", "call_diagnosis_text",
        "gpt_pick_suggestion", "generate_patient_reply", "get_patient_response",
    }
    while frame is not None:
        name, local = frame.f_code.co_name, frame.f_locals
        if stage is None and name in stage_functions:
            stage = stage_functions[name]
        if substage is None and name in substage_names:
            substage = name
        if not key:
            for field in ("raw_row", "structured_row", "payload", "row", "prediction_row", "case"):
                obj = local.get(field)
                if obj is None:
                    continue
                subject = get_value(obj, "subject_id") or get_value(obj, "Subject ID")
                hadm = get_value(obj, "hadm_id") or get_value(obj, "HADM ID")
                patient = get_value(obj, "Patient ID")
                if not (subject and hadm) and patient and "_" in patient:
                    subject, hadm = patient.split("_", 1)
                if subject and hadm and subject.isdigit() and hadm.isdigit():
                    key = {"subject_id": subject, "hadm_id": hadm}
                    break
        frame = frame.f_back
    return {"stage": stage or "pipeline", "substage": substage, **key}


def usage_metadata(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    fields = ("input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens")
    return {name: getattr(usage, name) for name in fields if getattr(usage, name, None) is not None}


def wrap_sdk_method(cls, name, api_kind):
    original = getattr(cls, name, None)
    if original is None:
        return

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        global SEQUENCE
        SEQUENCE += 1
        request_id = SEQUENCE
        started = time.monotonic()
        context = metadata_context()
        requested_model = kwargs.get("model")
        fingerprint_payload = {name: kwargs[name] for name in ("model", "messages", "input", "response_format") if name in kwargs}
        try:
            request_fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
        except (TypeError, ValueError):
            request_fingerprint = None
        # Parameter names are safe; their prompt/schema values are never retained.
        common = {"request_id": request_id, "api_kind": api_kind, "requested_model": requested_model,
                  "request_fingerprint_sha256": request_fingerprint,
                  "parameter_names": sorted(kwargs), **context}
        try:
            result = original(self, *args, **kwargs)
        except BaseException as exc:
            emit("api_error", **common, elapsed_seconds=round(time.monotonic() - started, 3),
                 exception_type=type(exc).__name__, status_code=getattr(exc, "status_code", None))
            raise
        finish_reasons = [getattr(choice, "finish_reason", None)
                          for choice in (getattr(result, "choices", None) or [])]
        choices = getattr(result, "choices", None) or []
        emit("api_success", **common, elapsed_seconds=round(time.monotonic() - started, 3),
             response_id=getattr(result, "id", None), returned_model=getattr(result, "model", None),
             response_status=getattr(result, "status", None), finish_reasons=finish_reasons,
             choice_content_present=[bool(getattr(getattr(choice, "message", None), "content", None)) for choice in choices],
             choice_refusal_present=[bool(getattr(getattr(choice, "message", None), "refusal", None)) for choice in choices],
             usage=usage_metadata(result))
        return result

    setattr(cls, name, wrapped)


def install_http_header_observer():
    """Pass through synchronous HTTP unchanged; retain only safe rate headers."""
    import httpx
    original = httpx.Client.send

    @functools.wraps(original)
    def observed_send(self, request, *args, **kwargs):
        started = time.monotonic()
        result = original(self, request, *args, **kwargs)
        # Intentionally omit URL host/query, bodies, authorization, all request
        # headers, and every response header not listed above.
        headers = {name: result.headers[name] for name in RATE_HEADER_WHITELIST if name in result.headers}
        frame, sdk_request_id = inspect.currentframe().f_back, None
        while frame is not None:
            if frame.f_code.co_filename == __file__ and frame.f_code.co_name == "wrapped" and "request_id" in frame.f_locals:
                sdk_request_id = frame.f_locals["request_id"]
                break
            frame = frame.f_back
        emit("http_response_metadata", method=request.method, path=request.url.path,
             status_code=result.status_code, elapsed_seconds=round(time.monotonic() - started, 3),
             sdk_request_id=sdk_request_id, rate_limit_headers=headers, **metadata_context())
        return result

    httpx.Client.send = observed_send


def profile_fallbacks(frame, event, arg):
    # Observe unchanged helper outcomes. Do not alter values, exceptions, or prompts.
    if event != "return":
        return
    name = frame.f_code.co_name
    if name not in {"fallback_sbar_response", "fallback_diagnosis", "gpt_pick_suggestion",
                    "sanitize_sbar_payload", "build_diagnosis_common", "build_llm_additional_questions_block"}:
        return
    context = metadata_context(frame)
    if name in {"fallback_sbar_response", "fallback_diagnosis"}:
        emit("fallback_output", function=name, **context)
    elif name == "gpt_pick_suggestion" and isinstance(arg, tuple) and len(arg) == 3:
        emit("suggestion_source", source=arg[2], **context)
    elif name == "sanitize_sbar_payload" or (name == "build_diagnosis_common" and frame.f_locals.get("sanitize")):
        emit("generalized_content_retry", function=name, **context)
    elif name == "build_llm_additional_questions_block" and arg == "":
        emit("empty_optional_additional_questions", function=name, **context)


def main():
    global TRACE_PATH
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pipeline-script", default=os.environ.get("ORIGINAL_PIPELINE_SCRIPT"))
    parser.add_argument("--metadata-path", default=os.environ.get("PIPELINE_TRACE_FILE"))
    own, forwarded = parser.parse_known_args()
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    if not own.pipeline_script:
        raise SystemExit("--pipeline-script or ORIGINAL_PIPELINE_SCRIPT is required")
    pipeline = Path(own.pipeline_script).resolve()
    if not pipeline.is_file() or pipeline == Path(__file__).resolve():
        raise SystemExit("Invalid unchanged pipeline script")
    if own.metadata_path:
        TRACE_PATH = Path(own.metadata_path)
    elif "--output-root" in forwarded:
        TRACE_PATH = Path(forwarded[forwarded.index("--output-root") + 1]) / "api_metadata.jsonl"
    else:
        raise SystemExit("--metadata-path or pipeline --output-root is required")
    from openai.resources.chat.completions import Completions
    from openai.resources.responses.responses import Responses
    wrap_sdk_method(Completions, "create", "chat.completions.create")
    wrap_sdk_method(Responses, "create", "responses.create")
    wrap_sdk_method(Responses, "parse", "responses.parse")
    install_http_header_observer()
    emit("pipeline_start", pipeline_script=str(pipeline), pipeline_sha256=__import__("hashlib").sha256(pipeline.read_bytes()).hexdigest(),
         repeat=os.environ.get("CASES_40_20X_REPEAT"), expected_model=os.environ.get("EXPECTED_RESPONSE_MODEL", "gpt-5.2-chat"),
         observer_version=OBSERVER_VERSION, observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    sys.argv = [str(pipeline), *forwarded]
    sys.path.insert(0, str(pipeline.parent))
    old_profile = sys.getprofile()
    sys.setprofile(profile_fallbacks)
    try:
        runpy.run_path(str(pipeline), run_name="__main__")
    except SystemExit as exc:
        emit("pipeline_exit", exit_code=exc.code if isinstance(exc.code, (int, type(None))) else 1)
        raise
    except BaseException as exc:
        emit("pipeline_exit", exit_code=1, exception_type=type(exc).__name__)
        raise
    else:
        emit("pipeline_exit", exit_code=0)
    finally:
        sys.setprofile(old_profile)


if __name__ == "__main__":
    main()
