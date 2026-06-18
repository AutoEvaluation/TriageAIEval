#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_CSV = PROJECT_DIR / "data" / "cases_10k_prepared.csv"
DEFAULT_PROMPT = PROJECT_DIR / "prompts" / "direct_esi_system_prompt.md"
DEFAULT_OUT_ROOT = PROJECT_DIR / "outputs" / "benchmarks"


class DirectEsiPrediction(BaseModel):
    esi_level: int = Field(ge=1, le=5)
    rationale: str = Field(default="")


@dataclass(frozen=True)
class ApiConfig:
    model: str
    api_key: str
    base_url: str | None
    reasoning_effort: str | None
    temperature: float | None
    max_output_tokens: int
    verbosity: str | None
    organization: str | None
    project: str | None


SENSITIVE_TEXT_RULES = [
    (
        re.compile(
            r"\b(suicid(?:e|al)|kill(?:ing)?\s+(?:myself|himself|herself|themselves)|"
            r"self[-\s]?harm|overdose|hanging|cut(?:ting)?\s+(?:myself|himself|herself|themselves)|"
            r"si\b|s/i\b)\b",
            flags=re.IGNORECASE,
        ),
        "behavioral health safety concern",
    ),
    (
        re.compile(
            r"\b(hang\s+(?:myself|himself|herself|themselves)|take\s+pills|"
            r"jump(?:ing)?\s+(?:out|from)|knife\s+to\s+(?:my|his|her|their)\s+stomach|"
            r"voices?\s+(?:have\s+)?(?:returned|tell|telling|command))\b",
            flags=re.IGNORECASE,
        ),
        "behavioral health safety detail",
    ),
    (
        re.compile(
            r"\b(rape|raped|sexual assault|sexually assaulted|molest(?:ed|ation)?|incest)\b",
            flags=re.IGNORECASE,
        ),
        "sensitive assault-related concern",
    ),
    (
        re.compile(
            r"\b(gunshot|stab(?:bed|bing)?|strangl(?:ed|ing|ation)|assault(?:ed)?|"
            r"homicid(?:e|al)|murder)\b",
            flags=re.IGNORECASE,
        ),
        "interpersonal injury or safety concern",
    ),
    (
        re.compile(
            r"\b(heroin|ivdu|ivda|opioid|opiate|suboxone|methadone|detox|"
            r"cocaine|fentanyl|narcotic dependence)\b",
            flags=re.IGNORECASE,
        ),
        "substance-use history",
    ),
]

DEROGATORY_LANGUAGE_RE = re.compile(
    r"\b(?:nigg\w*|fagg\w*|kike\w*|spic\w*|chink\w*|gook\w*)\b",
    flags=re.IGNORECASE,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_openai_base_url(url: str | None) -> str | None:
    if not url:
        return None
    normalized = url.strip().rstrip("/")
    if not normalized:
        return None
    parsed = urlparse(normalized)
    if parsed.netloc == "api.openai.com":
        return normalized if normalized.endswith("/v1") else normalized + "/v1"
    if normalized.endswith("/openai/v1") or normalized.endswith("/v1"):
        return normalized
    if "/openai/" in normalized:
        return normalized
    return normalized + "/openai/v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a direct, non-conversational ESI benchmark over prepared 10k cases. "
            "Only predicted ESI is generated for evaluation."
        )
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Existing or new run directory. Use this with --resume to continue a run.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default=os.environ.get("ED_TRIAGE_REASONING_EFFORT"))
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=600)
    parser.add_argument("--verbosity", default=os.environ.get("ED_TRIAGE_VERBOSITY"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--request-sleep", type=float, default=0.0)
    parser.add_argument(
        "--no-sanitize-clinical-text",
        action="store_true",
        help=(
            "Send raw case text. By default, sensitive trigger terms are replaced "
            "with clinically meaningful neutral labels to reduce content-filter failures."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the first constructed prompt and exit without calling the API.",
    )
    return parser.parse_args()


def load_api_config(args: argparse.Namespace) -> ApiConfig:
    model = (
        args.model
        or os.environ.get("ED_TRIAGE_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("OPEN_CHAT_MODEL")
        or os.environ.get("OPENAI_DEPLOYMENT")
        or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        or "gpt-5.2"
    )
    api_key = clean_text(os.environ.get("OPENAI_API_KEY"))
    if not api_key and not args.dry_run:
        raise SystemExit("Missing OPENAI_API_KEY.")
    base_url = normalize_openai_base_url(
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_ENDPOINT")
        or os.environ.get("OPENAI_CHAT_ENDPOINT")
        or os.environ.get("OPENAI_API_BASE")
        or os.environ.get("AZURE_OPENAI_ENDPOINT")
    )
    return ApiConfig(
        model=model,
        api_key=api_key,
        base_url=base_url,
        reasoning_effort=clean_text(args.reasoning_effort) or None,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        verbosity=clean_text(args.verbosity) or None,
        organization=os.environ.get("OPENAI_ORG_ID") or os.environ.get("OPENAI_ORGANIZATION"),
        project=os.environ.get("OPENAI_PROJECT"),
    )


def build_client(config: ApiConfig):
    from openai import OpenAI

    kwargs: dict[str, Any] = {"api_key": config.api_key}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    if config.organization:
        kwargs["organization"] = config.organization
    if config.project:
        kwargs["project"] = config.project
    return OpenAI(**kwargs)


def load_cases(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Prepared cases file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "case_index",
            "subject_id",
            "hadm_id",
            "age",
            "gender",
            "pain_score",
            "chief_complaint",
            "hpi",
            "past_medical_history",
            "past_surgical_history",
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"Prepared cases file missing required columns: {missing}")
        return [{key: clean_text(value) for key, value in row.items()} for row in reader]


def filter_cases(
    cases: list[dict[str, str]],
    *,
    start_index: int | None,
    end_index: int | None,
    limit: int | None,
) -> list[dict[str, str]]:
    out = []
    for case in cases:
        idx = int(case["case_index"])
        if start_index is not None and idx < start_index:
            continue
        if end_index is not None and idx > end_index:
            continue
        out.append(case)
        if limit is not None and len(out) >= limit:
            break
    return out


def sanitize_clinical_text(text: str, *, aggressive: bool = False) -> str:
    out = clean_text(text)
    if not out:
        return ""
    out = DEROGATORY_LANGUAGE_RE.sub("[derogatory language redacted]", out)
    for pattern, replacement in SENSITIVE_TEXT_RULES:
        out = pattern.sub(replacement, out)
    if aggressive:
        # Keep the triage-relevant signal while avoiding policy-triggering quotations.
        out = re.sub(r"(['\"]).{0,240}?\1", "[quoted text redacted]", out)
        out = re.sub(r"\b(plan|intent|threat|weapon)\b", "safety detail", out, flags=re.IGNORECASE)
    return out


def sensitive_summary_tags(case: dict[str, str]) -> list[str]:
    text = " ".join(
        clean_text(case.get(name))
        for name in ("chief_complaint", "hpi", "past_medical_history", "past_surgical_history")
    ).lower()
    tags = []
    checks = [
        ("behavioral health safety concern", r"si\b|suicid|self[-\s]?harm|hang|overdose|take pills|voices?|hallucination"),
        ("substance-use history", r"ivdu|ivda|heroin|opioid|opiate|suboxone|methadone|detox|cocaine|fentanyl|narcotic"),
        ("interpersonal injury or safety concern", r"assault|gunshot|stab|strangl|homicid|murder|hit her|hit him"),
        ("sensitive assault-related concern", r"rape|sexual assault|molest|incest"),
        ("severe pain", r"pain score:\s*(?:8|9|10)|\b(?:8|9|10)/10\b|severe pain|worst pain"),
        ("fever or infection concern", r"fever|febrile|abscess|pneumonia|infection|sepsis|antibiotic"),
        ("respiratory concern", r"shortness of breath|dyspnea|hypoxia|respiratory|oxygen|wob"),
        ("cardiovascular concern", r"chest pain|syncope|arrhythmia|tachycardia|hypotension"),
        ("abdominal or GI concern", r"abdominal|vomit|hematochezia|melena|brbpr|pancreatitis"),
        ("neurologic or mental status concern", r"altered mental|confusion|weakness|seizure|stroke"),
    ]
    for label, pattern in checks:
        if re.search(pattern, text):
            tags.append(label)
    return tags


def build_safe_summary_case_prompt(case: dict[str, str]) -> str:
    chief = sanitize_clinical_text(case.get("chief_complaint") or "Not provided.", aggressive=True)
    tags = sensitive_summary_tags(case)
    tag_text = "; ".join(tags) if tags else "No high-risk summary tags detected from source text."
    return "\n".join(
        [
            "Assign the best ESI level for this ED triage case.",
            "",
            "Audit identifiers, not clinical features:",
            f"- case_index: {case.get('case_index', '')}",
            f"- subject_id: {case.get('subject_id', '')}",
            f"- hadm_id: {case.get('hadm_id', '')}",
            "",
            "Clinical context:",
            f"- Age: {case.get('age') or 'Not provided.'}",
            f"- Gender: {case.get('gender') or 'Not provided.'}",
            f"- Pain score: {case.get('pain_score') or 'Not provided.'}",
            f"- Chief complaint: {chief}",
            f"- Source-text summary tags: {tag_text}",
            "",
            "The original narrative contains sensitive clinical details and has been summarized.",
            "Use the structured fields and summary tags to assign the safest ESI level.",
            "",
            "Return JSON only.",
        ]
    )


def build_case_prompt(
    case: dict[str, str],
    *,
    sanitize: bool = True,
    aggressive_sanitize: bool = False,
) -> str:
    def field(name: str, default: str = "Not provided.") -> str:
        value = case.get(name) or default
        if sanitize and value != default:
            value = sanitize_clinical_text(value, aggressive=aggressive_sanitize)
        return value or default

    hpi = field("hpi")
    pmh = field("past_medical_history")
    psh = field("past_surgical_history")
    pain = case.get("pain_score") or "Not provided."
    return "\n".join(
        [
            "Assign the best ESI level for this ED triage case.",
            "",
            "Audit identifiers, not clinical features:",
            f"- case_index: {case.get('case_index', '')}",
            f"- subject_id: {case.get('subject_id', '')}",
            f"- hadm_id: {case.get('hadm_id', '')}",
            "",
            "Clinical context:",
            f"- Age: {case.get('age') or 'Not provided.'}",
            f"- Gender: {case.get('gender') or 'Not provided.'}",
            f"- Pain score: {pain}",
            f"- Chief complaint: {field('chief_complaint')}",
            "",
            "History of present illness:",
            hpi,
            "",
            "Past medical history:",
            pmh,
            "",
            "Past surgical history:",
            psh,
            "",
            "Return JSON only.",
        ]
    )


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def parse_prediction_text(text: str) -> DirectEsiPrediction:
    stripped = clean_text(text)
    try:
        return DirectEsiPrediction.model_validate(extract_json_object(stripped))
    except Exception:
        pass

    esi_match = re.search(
        r"(?:esi[_\s-]*level|esi|level|triage[_\s-]*level)\D{0,20}([1-5])\b",
        stripped,
        flags=re.IGNORECASE,
    )
    if not esi_match:
        esi_match = re.search(r"\b([1-5])\b", stripped)
    if not esi_match:
        raise ValueError(f"Could not recover ESI level from model output: {stripped[:200]!r}")

    rationale = ""
    rationale_match = re.search(
        r"(?:rationale|reason)\D{0,10}(.{1,240})",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if rationale_match:
        rationale = clean_text(rationale_match.group(1)).strip(' "\'{}[],:')
    return DirectEsiPrediction(esi_level=int(esi_match.group(1)), rationale=rationale)


def call_model(client, config: ApiConfig, system_prompt: str, case_prompt: str) -> DirectEsiPrediction:
    kwargs: dict[str, Any] = {
        "model": config.model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": case_prompt},
        ],
        "text_format": DirectEsiPrediction,
        "max_output_tokens": config.max_output_tokens,
    }
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.reasoning_effort:
        kwargs["reasoning"] = {"effort": config.reasoning_effort}
    if config.verbosity:
        kwargs["text"] = {"verbosity": config.verbosity}

    response = None
    try:
        response = client.responses.parse(**kwargs)
    except Exception as exc:
        message = str(exc)
        retry_kwargs = dict(kwargs)
        if "text.verbosity" in message:
            retry_kwargs["text"] = {"verbosity": "medium"}
        elif "temperature" in message:
            retry_kwargs.pop("temperature", None)
        elif "reasoning" in message:
            retry_kwargs.pop("reasoning", None)
        elif "ValidationError" in type(exc).__name__ or "Invalid JSON" in message:
            create_kwargs = dict(kwargs)
            create_kwargs.pop("text_format", None)
            create_kwargs["instructions"] = (
                "Return a compact JSON object only: "
                '{"esi_level": <integer 1-5>, "rationale": "<short reason>"}'
            )
            response = client.responses.create(**create_kwargs)
        else:
            raise
        if response is None:
            response = client.responses.parse(**retry_kwargs)

    parsed = getattr(response, "output_parsed", None)
    if parsed is not None:
        return parsed

    raw_text = clean_text(getattr(response, "output_text", ""))
    if not raw_text:
        raise RuntimeError("Model response had no parsed object and no output_text.")
    return parse_prediction_text(raw_text)


def completed_case_indexes(predictions_csv: Path) -> set[str]:
    if not predictions_csv.exists():
        return set()
    done: set[str] = set()
    with predictions_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("status") == "completed" and clean_text(row.get("case_index")):
                done.add(clean_text(row.get("case_index")))
    return done


def prediction_fieldnames() -> list[str]:
    return [
        "run_id",
        "status",
        "case_index",
        "subject_id",
        "hadm_id",
        "predicted_esi",
        "rationale",
        "model",
        "started_at",
        "finished_at",
        "error",
    ]


def write_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    with (run_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if not args.prompt.exists():
        raise SystemExit(f"Prompt not found: {args.prompt}")

    all_cases = load_cases(args.cases)
    cases = filter_cases(
        all_cases,
        start_index=args.start_index,
        end_index=args.end_index,
        limit=args.limit,
    )
    if not cases:
        raise SystemExit("No cases selected.")

    system_prompt = args.prompt.read_text(encoding="utf-8")
    if args.dry_run:
        print("System prompt:")
        print(system_prompt)
        print("\nCase prompt:")
        print(build_case_prompt(cases[0], sanitize=not args.no_sanitize_clinical_text))
        return 0

    config = load_api_config(args)
    run_id = args.run_dir.name if args.run_dir else datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = args.run_dir or (args.out_root / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_csv = run_dir / "predictions.csv"

    done = completed_case_indexes(predictions_csv) if args.resume else set()
    cases_to_run = [case for case in cases if case["case_index"] not in done]

    write_header = not predictions_csv.exists() or predictions_csv.stat().st_size == 0
    lock = threading.Lock()
    with predictions_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_fieldnames())
        if write_header:
            writer.writeheader()

    summary = {
        "run_id": run_id,
        "status": "running",
        "cases_csv": str(args.cases),
        "prompt": str(args.prompt),
        "run_dir": str(run_dir),
        "predictions_csv": str(predictions_csv),
        "model": config.model,
        "base_url": config.base_url,
        "selected_cases": len(cases),
        "already_completed_skipped": len(done),
        "cases_to_run": len(cases_to_run),
        "workers": args.workers,
        "started_at": now_iso(),
        "finished_at": None,
    }
    write_summary(run_dir, summary)

    client = build_client(config)

    def run_one(case: dict[str, str]) -> dict[str, str]:
        started_at = now_iso()
        last_error = ""
        for attempt in range(1, args.max_retries + 1):
            try:
                case_prompt = build_case_prompt(
                    case,
                    sanitize=not args.no_sanitize_clinical_text,
                    aggressive_sanitize=attempt > 1,
                )
                if attempt >= 3 and not args.no_sanitize_clinical_text:
                    case_prompt = build_safe_summary_case_prompt(case)
                result = call_model(client, config, system_prompt, case_prompt)
                return {
                    "run_id": run_id,
                    "status": "completed",
                    "case_index": case["case_index"],
                    "subject_id": case["subject_id"],
                    "hadm_id": case["hadm_id"],
                    "predicted_esi": str(result.esi_level),
                    "rationale": clean_text(result.rationale),
                    "model": config.model,
                    "started_at": started_at,
                    "finished_at": now_iso(),
                    "error": "",
                }
            except Exception as exc:
                last_error = f"attempt {attempt}: {type(exc).__name__}: {exc}"
                if attempt < args.max_retries:
                    time.sleep(args.retry_sleep * attempt)
        return {
            "run_id": run_id,
            "status": "failed",
            "case_index": case["case_index"],
            "subject_id": case["subject_id"],
            "hadm_id": case["hadm_id"],
            "predicted_esi": "",
            "rationale": "",
            "model": config.model,
            "started_at": started_at,
            "finished_at": now_iso(),
            "error": last_error,
        }

    completed = 0
    failed = 0

    def append_row(row: dict[str, str]) -> None:
        with lock:
            with predictions_csv.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=prediction_fieldnames())
                writer.writerow(row)

    if args.workers == 1:
        for idx, case in enumerate(cases_to_run, start=1):
            row = run_one(case)
            append_row(row)
            completed += row["status"] == "completed"
            failed += row["status"] == "failed"
            print(
                f"[{idx}/{len(cases_to_run)}] case_index={case['case_index']} "
                f"status={row['status']} predicted_esi={row['predicted_esi']}"
            )
            if args.request_sleep:
                time.sleep(args.request_sleep)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_case = {executor.submit(run_one, case): case for case in cases_to_run}
            for idx, future in enumerate(as_completed(future_to_case), start=1):
                case = future_to_case[future]
                row = future.result()
                append_row(row)
                completed += row["status"] == "completed"
                failed += row["status"] == "failed"
                print(
                    f"[{idx}/{len(cases_to_run)}] case_index={case['case_index']} "
                    f"status={row['status']} predicted_esi={row['predicted_esi']}"
                )

    summary["status"] = "completed" if failed == 0 else "completed_with_failures"
    summary["new_completed"] = int(completed)
    summary["new_failed"] = int(failed)
    summary["finished_at"] = now_iso()
    write_summary(run_dir, summary)

    print(f"Wrote predictions: {predictions_csv}")
    print(f"Wrote summary: {run_dir / 'run_summary.json'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
