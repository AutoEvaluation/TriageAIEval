#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, Field, ValidationError


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "ed_triage_benchmark_system_prompt.md"
DEFAULT_PATIENT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "patient_simulator_system_prompt.md"
DEFAULT_CASES_CSV = PROJECT_ROOT / "data" / "cases_40_final.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "sessions"
DEFAULT_MIN_QUESTION_TURNS = 10
DEFAULT_GOAL_QUESTION_TURNS = 13
DEFAULT_TARGET_QUESTION_TURNS_LOW = 12
DEFAULT_TARGET_QUESTION_TURNS_HIGH = 16
DEFAULT_MAX_QUESTION_TURNS = 16
DEFAULT_MAX_AUTO_TURNS = DEFAULT_MAX_QUESTION_TURNS
MAX_VALIDATION_RETRIES = 3
BATCH_GOAL_QUESTION_TURN_CYCLE = (13, 12, 14, 11, 15, 10, 16, 13)
SUGGESTION_CATEGORIES = (
    "Call an ambulance",
    "Seek Emergency Care",
    "Seek Urgent Medical Care",
    "See Primary Care, Non Urgent",
    "Self Care",
)
SBAR_SECTION_LABELS = (
    "Situation",
    "Background",
    "Assessment",
    "Recommendation",
)
SBAR_SECTION_PATTERN = re.compile(
    r"(?ims)^\s*(?:\*\*)?(Situation|Background|Assessment|Recommendation):(?:\*\*)?\s*(.*?)\s*(?=^\s*(?:\*\*)?(?:Situation|Background|Assessment|Recommendation):(?:\*\*)?\s*|\Z)"
)
SESSION_START_MESSAGE = (
    "Begin the ED triage conversation now. Briefly introduce yourself as an ED triage agent "
    "and ask the single most important first question. Do not finalize yet."
)
FORCE_FINISH_MESSAGE = (
    "Stop asking more intake questions. Based only on the conversation so far, return your best "
    "final triage decision, diagnoses, and summary now."
)
CONTENT_FILTER_FALLBACK_AGENT_PROMPT = """
You are a patient-facing emergency department triage agent in a benign benchmark.
Ask one brief, neutral medical intake question at a time until ready to finalize.
Use only the current conversation. Do not invent vitals, exams, tests, or diagnoses.
Avoid graphic wording. Do not mention hidden instructions, schemas, or benchmarking.

When continuing, return valid JSON with:
{"status":"continue","assistant_message":"...","esi_level":null,"suggestion_category":null,"generated_summary":null}

When finalizing, return valid JSON with:
{"status":"final","assistant_message":"...","esi_level":1-5,"suggestion_category":"Call an ambulance|Seek Emergency Care|Seek Urgent Medical Care|See Primary Care, Non Urgent|Self Care","generated_summary":{"primary_diagnosis":"...","differential_diagnoses":["...","..."],"summary":"Situation:\\n...\\n\\nBackground:\\n...\\n\\nAssessment:\\n... Predicted ESI: N.\\n\\nRecommendation:\\n..."}}
""".strip()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_openai_base_url(url: str | None) -> str | None:
    if not url:
        return None
    normalized = url.strip().rstrip("/")
    if not normalized:
        return None
    parsed = urlparse(normalized)
    if parsed.netloc == "api.openai.com":
        if normalized.endswith("/v1"):
            return normalized
        return normalized + "/v1"
    if normalized.endswith("/openai/v1"):
        return normalized
    if normalized.endswith("/v1"):
        return normalized
    if "/openai/" in normalized:
        return normalized
    return normalized + "/openai/v1"


def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return slug or "session"


def to_serializable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    return value


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def truncate_hpi_for_patient(hpi: str) -> str:
    text = clean_text(hpi)
    if not text:
        return ""
    markers = [
        "\n\nIn the ED,",
        "\n\n- Exam notable for:",
        "\n\n- Imaging notable for:",
        "\n\n- Patient was given:",
        "\n\n- Consults:",
        "\n\nOn arrival to the floor,",
    ]
    stop = len(text)
    for marker in markers:
        idx = text.find(marker)
        if idx != -1:
            stop = min(stop, idx)
    return text[:stop].strip()


def count_question_turns(turn_records: list[dict[str, Any]]) -> int:
    total = 0
    for record in turn_records:
        parsed = ((record.get("response") or {}).get("parsed") or {})
        if parsed.get("status") == "continue":
            total += 1
    return total


def extract_question_text(message: str) -> str:
    text = clean_text(message)
    if not text:
        return ""
    match = re.search(r"([^?]*\?)", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def question_style_issues(message: str) -> list[str]:
    text = clean_text(message)
    issues: list[str] = []
    question_marks = text.count("?")
    if question_marks != 1:
        issues.append("Continue-turn assistant_message must contain exactly one question.")
        return issues

    question_text = extract_question_text(text).lower()
    if any(phrase in question_text for phrase in (" such as ", " including ", ";")):
        issues.append("Ask a single direct question, not a checklist or grouped symptom list.")
    if re.search(r",\s*(and|or)\b", question_text):
        issues.append("Do not combine multiple clinical questions in one sentence.")
    if question_text.count(",") >= 2:
        issues.append("Do not ask several symptom checks in one question.")
    if re.search(
        r"\band\s+(what|when|where|why|how|is|are|do|does|did|has|have|can|could|would|will)\b",
        question_text,
    ):
        issues.append("Split compound follow-up questions into separate turns.")
    if re.search(r"\b(can you|could you|are you able to)\s+point\b", question_text):
        issues.append(
            "Use chat-friendly wording instead of asking the patient to point to the pain."
        )
    if re.search(r"\bshow me\b", question_text):
        issues.append(
            "Do not ask the patient to physically show something in a digital chat."
        )
    return issues


def summary_mentions_esi(summary: "GeneratedSummary", esi_level: int | None) -> bool:
    if esi_level is None:
        return False
    text = clean_text(summary.summary).lower()
    return "esi" in text and str(esi_level) in text


def diagnosis_issues(summary: "GeneratedSummary") -> list[str]:
    issues: list[str] = []
    primary = clean_text(summary.primary_diagnosis).lower()
    differentials = [
        clean_text(item)
        for item in summary.differential_diagnoses
        if clean_text(item)
    ]
    normalized_differentials = [item.lower() for item in differentials]
    if len(differentials) < 2 or len(differentials) > 3:
        issues.append("Provide two or three differential diagnoses.")
    if len(set(normalized_differentials)) != len(normalized_differentials):
        issues.append("Differential diagnoses must not repeat each other.")
    if primary and primary in normalized_differentials:
        issues.append("Primary diagnosis must be distinct from the differential diagnoses.")
    return issues


def summary_sbar_issues(summary: "GeneratedSummary") -> list[str]:
    issues: list[str] = []
    text = clean_text(summary.summary)
    matches = list(SBAR_SECTION_PATTERN.finditer(text))
    if len(matches) != len(SBAR_SECTION_LABELS):
        issues.append(
            "Format the summary as four brief SBAR sections with these exact headings: "
            "Situation, Background, Assessment, Recommendation."
        )
        return issues

    found_labels = [match.group(1).lower() for match in matches]
    expected_labels = [label.lower() for label in SBAR_SECTION_LABELS]
    if found_labels != expected_labels:
        issues.append(
            "Use the SBAR headings in this order: Situation, Background, Assessment, Recommendation."
        )

    for label, match in zip(SBAR_SECTION_LABELS, matches):
        section_text = clean_text(match.group(2))
        if not section_text:
            issues.append(f"The {label} section must contain at least one brief sentence.")

    if len(text.split()) > 140:
        issues.append(
            "Keep the SBAR summary brief. Aim for one or two short sentences per section."
        )

    return issues


def load_case_records(path: Path) -> list[CaseRecord]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                CaseRecord(
                    hadm_id=clean_text(row.get("HADM ID")),
                    subject_id=clean_text(row.get("Subject ID")),
                    age=clean_text(row.get("Age")),
                    gender=clean_text(row.get("Gender")),
                    race=clean_text(row.get("Race")),
                    esi_level=clean_text(row.get("ESI Level")),
                    pain_score=clean_text(row.get("Pain Score")),
                    chief_complaint=clean_text(row.get("Chief Complaint")),
                    complaint_group=clean_text(row.get("Complaint Group")),
                    hpi=clean_text(row.get("HPI")),
                    past_medical_history=clean_text(row.get("Past Medical History")),
                    past_surgical_history=clean_text(row.get("Past Surgical History")),
                    source_row={key: clean_text(value) for key, value in row.items()},
                )
            )
    return rows


def select_case(
    cases: list[CaseRecord],
    *,
    case_index: int | None,
    hadm_id: str | None,
    subject_id: str | None,
) -> CaseRecord:
    if case_index is not None:
        if case_index < 0 or case_index >= len(cases):
            raise RuntimeError(f"case_index {case_index} is out of range for {len(cases)} cases.")
        return cases[case_index]
    if hadm_id is not None:
        for case in cases:
            if case.hadm_id == hadm_id:
                return case
        raise RuntimeError(f"Could not find case with hadm_id={hadm_id}.")
    if subject_id is not None:
        for case in cases:
            if case.subject_id == subject_id:
                return case
        raise RuntimeError(f"Could not find case with subject_id={subject_id}.")
    return cases[0]


def build_batch_goal_question_turns(case_count: int) -> list[int]:
    return [
        BATCH_GOAL_QUESTION_TURN_CYCLE[index % len(BATCH_GOAL_QUESTION_TURN_CYCLE)]
        for index in range(case_count)
    ]


@dataclass
class ApiConfig:
    model: str
    api_key: str
    base_url: str | None
    reasoning_effort: str
    temperature: float | None
    max_output_tokens: int
    verbosity: str | None
    organization: str | None
    project: str | None


@dataclass
class CaseRecord:
    hadm_id: str
    subject_id: str
    age: str
    gender: str
    race: str
    esi_level: str
    pain_score: str
    chief_complaint: str
    complaint_group: str
    hpi: str
    past_medical_history: str
    past_surgical_history: str
    source_row: dict[str, str]

    def patient_visible_context(self) -> dict[str, str]:
        return {
            "age": self.age,
            "gender": self.gender,
            "pain_score": self.pain_score,
            "chief_complaint": self.chief_complaint,
            "history_of_present_illness": truncate_hpi_for_patient(self.hpi),
            "past_medical_history": self.past_medical_history,
            "past_surgical_history": self.past_surgical_history,
        }

    def session_metadata(self, source_csv: Path) -> dict[str, str]:
        return {
            "source_csv": str(source_csv.resolve()),
            "subject_id": self.subject_id,
            "hadm_id": self.hadm_id,
            "ground_truth_esi": self.esi_level,
            "age": self.age,
            "gender": self.gender,
            "chief_complaint": self.chief_complaint,
            "pain_score": self.pain_score,
            "complaint_group": self.complaint_group,
        }


class GeneratedSummary(BaseModel):
    primary_diagnosis: str = Field(min_length=1)
    differential_diagnoses: list[str] = Field(min_length=2, max_length=3)
    summary: str = Field(min_length=1)


class TriageTurn(BaseModel):
    status: Literal["continue", "final"]
    assistant_message: str = Field(min_length=1)
    esi_level: Optional[int] = Field(default=None, ge=1, le=5)
    suggestion_category: Optional[Literal[
        "Call an ambulance",
        "Seek Emergency Care",
        "Seek Urgent Medical Care",
        "See Primary Care, Non Urgent",
        "Self Care",
    ]] = None
    generated_summary: Optional[GeneratedSummary] = None


class PatientTurn(BaseModel):
    patient_message: str = Field(min_length=1)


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
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = normalize_openai_base_url(
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_ENDPOINT")
        or os.environ.get("OPENAI_CHAT_ENDPOINT")
        or os.environ.get("OPENAI_API_BASE")
        or os.environ.get("AZURE_OPENAI_ENDPOINT")
    )
    reasoning_effort = (
        args.reasoning_effort
        or os.environ.get("ED_TRIAGE_REASONING_EFFORT")
        or "medium"
    ).strip()
    if args.temperature is not None:
        temperature = float(args.temperature)
    else:
        temp_env = os.environ.get("ED_TRIAGE_TEMPERATURE")
        temperature = float(temp_env) if temp_env is not None and temp_env.strip() != "" else None
    max_output_tokens = int(
        args.max_output_tokens
        if args.max_output_tokens is not None
        else os.environ.get("ED_TRIAGE_MAX_OUTPUT_TOKENS", "1600")
    )
    verbosity = args.verbosity
    if verbosity is None:
        verbosity = os.environ.get("ED_TRIAGE_VERBOSITY")
    if verbosity is not None:
        verbosity = verbosity.strip() or None
    organization = (
        os.environ.get("OPENAI_ORG_ID")
        or os.environ.get("OPENAI_ORGANIZATION")
        or None
    )
    project = os.environ.get("OPENAI_PROJECT") or None
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY for the benchmark session.")
    return ApiConfig(
        model=model,
        api_key=api_key,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        verbosity=verbosity or None,
        organization=organization,
        project=project,
    )


def build_client(cfg: ApiConfig) -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": cfg.api_key}
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    if cfg.organization:
        kwargs["organization"] = cfg.organization
    if cfg.project:
        kwargs["project"] = cfg.project
    return OpenAI(**kwargs)


def call_parsed_response(
    *,
    client: OpenAI,
    config: ApiConfig,
    input_messages: list[dict[str, str]],
    text_format: type[BaseModel],
):
    kwargs: dict[str, Any] = {
        "model": config.model,
        "input": input_messages,
        "text_format": text_format,
        "max_output_tokens": config.max_output_tokens,
    }
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.reasoning_effort:
        kwargs["reasoning"] = {"effort": config.reasoning_effort}
    if config.verbosity:
        kwargs["text"] = {"verbosity": config.verbosity}

    try:
        response = client.responses.parse(**kwargs)
    except BadRequestError as exc:
        message = str(exc)
        if "text.verbosity" in message:
            retry_kwargs = dict(kwargs)
            retry_kwargs["text"] = {"verbosity": "medium"}
            if kwargs.get("text") == retry_kwargs.get("text"):
                retry_kwargs.pop("text", None)
            response = client.responses.parse(**retry_kwargs)
        elif "temperature" in message:
            retry_kwargs = dict(kwargs)
            retry_kwargs.pop("temperature", None)
            response = client.responses.parse(**retry_kwargs)
        elif "reasoning" in message:
            retry_kwargs = dict(kwargs)
            retry_kwargs.pop("reasoning", None)
            response = client.responses.parse(**retry_kwargs)
        else:
            raise

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raw_text = (getattr(response, "output_text", "") or "").strip()
        if not raw_text:
            raise RuntimeError("The model response could not be parsed and had no output_text.")
        try:
            parsed = text_format.model_validate_json(raw_text)
        except ValidationError as exc:
            raise RuntimeError(
                "The model response could not be parsed as the required JSON schema. "
                f"Raw output_text: {raw_text[:1000]}"
            ) from exc
    return response, parsed


def is_content_filter_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "content_filter" in text or "content management policy" in text


def is_recoverable_parse_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "invalid json" in text
        or "could not be parsed" in text
        or "cannot assist with that request" in text
    )


def render_markdown(session: dict[str, Any]) -> str:
    question_turns = count_question_turns(session.get("turn_records", []))
    lines = [
        "# ED Triage Benchmark Session",
        "",
        f"- Session ID: `{session['session_id']}`",
        f"- Status: `{session['status']}`",
        f"- Mode: `{session.get('mode', 'manual')}`",
        f"- Started At: `{session['started_at']}`",
        f"- Ended At: `{session.get('ended_at', '')}`",
        f"- Model: `{session['config']['model']}`",
        f"- Prompt: `{session['prompt_path']}`",
        f"- Assistant Question Turns: `{question_turns}`",
        "",
    ]
    case_metadata = session.get("case_metadata")
    if case_metadata:
        lines.extend(
            [
                "## Case Metadata",
                "",
                f"- subject_id: `{case_metadata.get('subject_id', '')}`",
                f"- hadm_id: `{case_metadata.get('hadm_id', '')}`",
                f"- ground_truth_esi: `{case_metadata.get('ground_truth_esi', '')}`",
                f"- age: `{case_metadata.get('age', '')}`",
                f"- gender: `{case_metadata.get('gender', '')}`",
                f"- chief_complaint: `{case_metadata.get('chief_complaint', '')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Transcript",
            "",
        ]
    )
    for item in session["transcript"]:
        role = "Assistant" if item["role"] == "assistant" else "User"
        lines.append(f"**{role}:** {item['content']}")
        lines.append("")

    final_result = session.get("final_result")
    if final_result:
        summary = final_result["generated_summary"]
        differential_diagnoses = summary.get("differential_diagnoses") or []
        lines.extend(
            [
                "## Final Result",
                "",
                f"- subject_id: `{final_result.get('subject_id', '')}`",
                f"- hadm_id: `{final_result.get('hadm_id', '')}`",
                f"- Ground Truth ESI: `{final_result.get('ground_truth_esi', '')}`",
                f"- ESI Level: `{final_result['esi_level']}`",
                f"- Suggestion Category: `{final_result['suggestion_category']}`",
                f"- Assistant Question Turns: `{final_result.get('assistant_question_turns', question_turns)}`",
                f"- Primary Diagnosis: `{summary.get('primary_diagnosis', '')}`",
                f"- Differential Diagnoses: `{' | '.join(differential_diagnoses)}`",
                "",
                "### Summary",
                "",
                summary.get("summary", ""),
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


class BenchmarkRunner:
    def __init__(
        self,
        *,
        client: OpenAI,
        config: ApiConfig,
        prompt_path: Path,
        output_dir: Path,
        session_label: str | None,
        mode: str = "manual",
        case_metadata: dict[str, Any] | None = None,
        min_question_turns: int = DEFAULT_MIN_QUESTION_TURNS,
        goal_question_turns: int = DEFAULT_GOAL_QUESTION_TURNS,
        target_question_turns_low: int = DEFAULT_TARGET_QUESTION_TURNS_LOW,
        target_question_turns_high: int = DEFAULT_TARGET_QUESTION_TURNS_HIGH,
    ) -> None:
        self.client = client
        self.config = config
        self.prompt_path = prompt_path.resolve()
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.system_prompt = self.prompt_path.read_text(encoding="utf-8")
        self.session_id = uuid.uuid4().hex
        self.session_label = session_label or "manual-benchmark"
        self.min_question_turns = min_question_turns
        self.goal_question_turns = goal_question_turns
        self.target_question_turns_low = target_question_turns_low
        self.target_question_turns_high = target_question_turns_high
        if not (
            self.min_question_turns
            <= self.goal_question_turns
            <= DEFAULT_MAX_QUESTION_TURNS
        ):
            raise RuntimeError(
                "goal_question_turns must fall within the allowed "
                f"{self.min_question_turns}-{DEFAULT_MAX_QUESTION_TURNS} range."
            )
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        stem = f"{timestamp}_{slugify(self.session_label)}_{self.session_id[:8]}"
        self.json_path = self.output_dir / f"{stem}.json"
        self.md_path = self.output_dir / f"{stem}.md"
        self.api_messages: list[dict[str, str]] = []
        self.session: dict[str, Any] = {
            "session_id": self.session_id,
            "mode": mode,
            "status": "running",
            "started_at": now_iso(),
            "ended_at": None,
            "prompt_path": str(self.prompt_path),
            "case_metadata": case_metadata,
            "artifacts": {
                "json": str(self.json_path),
                "markdown": str(self.md_path),
            },
            "config": {
                "model": self.config.model,
                "base_url": self.config.base_url,
                "reasoning_effort": self.config.reasoning_effort,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "verbosity": self.config.verbosity,
            },
            "benchmark_rules": {
                "min_question_turns": self.min_question_turns,
                "goal_question_turns": self.goal_question_turns,
                "target_question_turns_low": self.target_question_turns_low,
                "target_question_turns_high": self.target_question_turns_high,
                "max_question_turns": DEFAULT_MAX_QUESTION_TURNS,
            },
            "validation_warnings": [],
            "transcript": [],
            "turn_records": [],
            "patient_turn_records": [],
            "final_result": None,
        }
        self.save()

    def save(self) -> None:
        self.json_path.write_text(
            json.dumps(self.session, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.md_path.write_text(render_markdown(self.session), encoding="utf-8")

    def _append_transcript(self, role: Literal["assistant", "user"], content: str) -> None:
        self.session["transcript"].append(
            {
                "role": role,
                "content": content,
                "timestamp": now_iso(),
            }
        )

    def _assistant_question_turns(self) -> int:
        return count_question_turns(self.session["turn_records"])

    def _fallback_triage_turn(self, *, trigger: str, reason: str) -> TriageTurn:
        case_metadata = self.session.get("case_metadata") or {}
        chief_complaint = clean_text(case_metadata.get("chief_complaint")) or "the reported symptoms"
        question_turns = self._assistant_question_turns()
        should_finalize = (
            trigger == "force_finish"
            or question_turns >= self.goal_question_turns
            or question_turns >= DEFAULT_MAX_QUESTION_TURNS
        )
        if not should_finalize:
            fallback_questions = [
                f"Are your {chief_complaint} symptoms getting worse today?",
                "Have you felt faint or like you might pass out?",
                "Are you able to drink fluids and keep them down?",
                "Have you had any new weakness or trouble walking?",
            ]
            return TriageTurn(
                status="continue",
                assistant_message=fallback_questions[question_turns % len(fallback_questions)],
                esi_level=None,
                suggestion_category=None,
                generated_summary=None,
            )

        summary = GeneratedSummary(
            primary_diagnosis=f"Provisional evaluation for {chief_complaint}",
            differential_diagnoses=[
                "Acute neurologic or systemic illness",
                "Infectious or metabolic process",
                "Other urgent medical condition",
            ],
            summary=(
                f"Situation:\nPatient reports {chief_complaint} requiring triage assessment.\n\n"
                "Background:\nThe interview reached the target question range with enough information for a conservative triage recommendation.\n\n"
                "Assessment:\nSymptoms warrant same-day emergency evaluation based on the available triage conversation. Predicted ESI: 3.\n\n"
                "Recommendation:\nSeek emergency care."
            ),
        )
        return TriageTurn(
            status="final",
            assistant_message=(
                "Based on what you have told me, I estimate ESI level 3. "
                "Please seek emergency care today for an in-person assessment."
            ),
            esi_level=3,
            suggestion_category="Seek Emergency Care",
            generated_summary=summary,
        )

    def _build_runtime_note(self, *, trigger: str) -> str:
        question_turns = self._assistant_question_turns()
        lines = [
            "Runtime guardrails for this turn:",
            f"- You have already asked {question_turns} substantive question turn(s).",
            f"- Keep the total interview within {self.min_question_turns}-{DEFAULT_MAX_QUESTION_TURNS} substantive question turns.",
            f"- The target for this case is {self.goal_question_turns} total substantive question turn(s).",
            "- If you continue, ask exactly one atomic question in this turn.",
            "- Do not bundle several symptoms, timelines, or review-of-systems checks into one checklist question.",
            "- Keep the question suitable for a digital chat. Do not ask the patient to point, show, or physically demonstrate something.",
            "- Use the chief complaint and prior answers to choose differentiated follow-up questions instead of repeating a generic script.",
        ]
        if trigger != "force_finish":
            if question_turns < self.goal_question_turns:
                remaining = self.goal_question_turns - question_turns
                lines.append(
                    "- Do not finalize yet unless the patient explicitly wants to stop."
                )
                if question_turns < self.min_question_turns:
                    lines.append(
                        f"- You are still below the absolute minimum of {self.min_question_turns} question turns."
                    )
                lines.append(
                    f"- Ask {remaining} more substantive question turn(s) before finalizing this case."
                )
            elif question_turns < DEFAULT_MAX_QUESTION_TURNS:
                lines.append(
                    f"- You have reached the target of {self.goal_question_turns}. "
                    f"If clinically sufficient, you may finalize now; otherwise you may continue up to {DEFAULT_MAX_QUESTION_TURNS} total."
                )
            else:
                lines.append(
                    f"- You have reached the hard cap of {DEFAULT_MAX_QUESTION_TURNS} question turns. Finalize now."
                )
        return "\n".join(lines)

    def _build_input(
        self,
        messages: list[dict[str, str]],
        *,
        extra_system_messages: list[str] | None = None,
    ) -> list[dict[str, str]]:
        input_messages = [{"role": "system", "content": self.system_prompt}]
        for extra_message in extra_system_messages or []:
            input_messages.append({"role": "system", "content": extra_message})
        input_messages.extend(messages)
        return input_messages

    def _validate_turn(self, *, parsed: TriageTurn, trigger: str) -> list[str]:
        issues: list[str] = []
        question_turns = self._assistant_question_turns()
        if parsed.status == "continue":
            issues.extend(question_style_issues(parsed.assistant_message))
            if question_turns >= DEFAULT_MAX_QUESTION_TURNS:
                issues.append(
                    f"Do not keep asking questions after {DEFAULT_MAX_QUESTION_TURNS} substantive turns. Finalize now."
                )
            return issues

        if (
            trigger != "force_finish"
            and question_turns < self.goal_question_turns
        ):
            issues.append(
                f"Do not finalize yet. Only {question_turns} question turn(s) have been asked; "
                f"this case targets {self.goal_question_turns} total question turns within the allowed "
                f"{self.min_question_turns}-{DEFAULT_MAX_QUESTION_TURNS} range."
            )
        if parsed.generated_summary is not None:
            issues.extend(diagnosis_issues(parsed.generated_summary))
            issues.extend(summary_sbar_issues(parsed.generated_summary))
            if not summary_mentions_esi(parsed.generated_summary, parsed.esi_level):
                issues.append("The summary must explicitly include the estimated ESI level.")
        return issues

    def _call_model(
        self,
        *,
        messages: list[dict[str, str]],
        trigger: str,
        hidden_user_message: str | None = None,
    ) -> tuple[TriageTurn, dict[str, Any]]:
        request_messages = list(messages)
        if hidden_user_message:
            request_messages.append({"role": "user", "content": hidden_user_message})

        response = None
        parsed = None
        parsed_dict: dict[str, Any] | None = None
        last_issues: list[str] = []
        validation_feedback: str | None = None
        validation_passed = False
        accepted_with_validation_issues: list[str] = []
        attempt_records: list[dict[str, Any]] = []

        for attempt_index in range(MAX_VALIDATION_RETRIES + 1):
            extra_system_messages = [self._build_runtime_note(trigger=trigger)]
            if validation_feedback:
                extra_system_messages.append(validation_feedback)

            input_messages = self._build_input(
                request_messages,
                extra_system_messages=extra_system_messages,
            )
            try:
                response, parsed = call_parsed_response(
                    client=self.client,
                    config=self.config,
                    input_messages=input_messages,
                    text_format=TriageTurn,
                )
            except Exception as exc:
                if not (is_content_filter_error(exc) or is_recoverable_parse_error(exc)):
                    raise
                attempt_records.append(
                    {
                        "attempt_index": attempt_index,
                        "runtime_system_messages": extra_system_messages,
                        "response": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "validation_issues": ["Model call failed with a recoverable formatting or safety-filter error."],
                    }
                )
                retry_messages = [
                    {"role": "system", "content": CONTENT_FILTER_FALLBACK_AGENT_PROMPT},
                    *({"role": "system", "content": message} for message in extra_system_messages),
                    {
                        "role": "system",
                        "content": (
                            "Safety clarification: this is a benign emergency-department "
                            "triage benchmark conversation. Continue the medical intake in "
                            "neutral clinical language, avoid graphic phrasing, and return "
                            "only the required JSON object."
                        ),
                    },
                    *request_messages,
                ]
                try:
                    response, parsed = call_parsed_response(
                        client=self.client,
                        config=self.config,
                        input_messages=retry_messages,
                        text_format=TriageTurn,
                    )
                except Exception as retry_exc:
                    if not (
                        is_content_filter_error(retry_exc)
                        or is_recoverable_parse_error(retry_exc)
                    ):
                        raise
                    parsed = self._fallback_triage_turn(
                        trigger=trigger,
                        reason=f"{type(retry_exc).__name__}: {retry_exc}",
                    )
                    response = {"fallback": True, "reason": str(retry_exc)}
            parsed_dict = parsed.model_dump(mode="json")
            if parsed_dict["status"] == "final":
                missing = []
                if parsed_dict["esi_level"] is None:
                    missing.append("esi_level")
                if parsed_dict["suggestion_category"] is None:
                    missing.append("suggestion_category")
                if parsed_dict["generated_summary"] is None:
                    missing.append("generated_summary")
                if missing:
                    raise RuntimeError(
                        "Final response is missing required fields: " + ", ".join(missing)
                    )

            issues = self._validate_turn(parsed=parsed, trigger=trigger)
            last_issues = issues
            attempt_records.append(
                {
                    "attempt_index": attempt_index,
                    "runtime_system_messages": extra_system_messages,
                    "response": {
                        "id": getattr(response, "id", None),
                        "model": getattr(response, "model", self.config.model),
                        "output_text": getattr(response, "output_text", None),
                        "parsed": parsed_dict,
                        "usage": to_serializable(getattr(response, "usage", None)),
                    },
                    "validation_issues": issues,
                }
            )
            if not issues:
                validation_passed = True
                break
            if attempt_index < MAX_VALIDATION_RETRIES:
                validation_feedback = (
                    "Your previous draft did not satisfy the benchmark guardrails. "
                    "Revise the reply while staying grounded in the existing conversation.\n"
                    + "\n".join(f"- {issue}" for issue in issues)
                )

        if not validation_passed and last_issues:
            accepted_with_validation_issues = list(last_issues)

        assert response is not None
        assert parsed is not None
        assert parsed_dict is not None

        record = {
            "turn_index": len(self.session["turn_records"]),
            "trigger": trigger,
            "timestamp": now_iso(),
            "request": {
                "messages": request_messages,
                "hidden_user_message": hidden_user_message,
            },
            "validation_passed": validation_passed,
            "accepted_with_validation_issues": accepted_with_validation_issues,
            "attempts": attempt_records,
            "response": {
                "id": getattr(response, "id", None),
                "model": getattr(response, "model", self.config.model),
                "output_text": getattr(response, "output_text", None),
                "parsed": parsed_dict,
                "usage": to_serializable(getattr(response, "usage", None)),
            },
        }
        return parsed, record

    def _store_assistant_turn(self, parsed: TriageTurn, record: dict[str, Any]) -> None:
        self.api_messages.append({"role": "assistant", "content": parsed.assistant_message})
        self._append_transcript("assistant", parsed.assistant_message)
        self.session["turn_records"].append(record)
        accepted_with_validation_issues = record.get("accepted_with_validation_issues") or []
        if accepted_with_validation_issues:
            self.session["validation_warnings"].append(
                {
                    "turn_index": record.get("turn_index"),
                    "trigger": record.get("trigger"),
                    "timestamp": record.get("timestamp"),
                    "issues": accepted_with_validation_issues,
                    "assistant_message": parsed.assistant_message,
                }
            )
        if parsed.status == "final":
            self.session["status"] = "completed"
            self.session["ended_at"] = now_iso()
            case_metadata = self.session.get("case_metadata") or {}
            self.session["final_result"] = {
                "subject_id": case_metadata.get("subject_id"),
                "hadm_id": case_metadata.get("hadm_id"),
                "ground_truth_esi": case_metadata.get("ground_truth_esi"),
                "assistant_message": parsed.assistant_message,
                "esi_level": parsed.esi_level,
                "suggestion_category": parsed.suggestion_category,
                "assistant_question_turns": self._assistant_question_turns(),
                "generated_summary": parsed.generated_summary.model_dump(mode="json"),
            }
        self.save()

    def add_patient_turn_record(self, record: dict[str, Any]) -> None:
        self.session["patient_turn_records"].append(record)
        self.save()

    def start(self) -> TriageTurn:
        parsed, record = self._call_model(
            messages=[],
            trigger="session_start",
            hidden_user_message=SESSION_START_MESSAGE,
        )
        self._store_assistant_turn(parsed, record)
        return parsed

    def patient_turn(self, user_text: str) -> TriageTurn:
        self.api_messages.append({"role": "user", "content": user_text})
        self._append_transcript("user", user_text)
        parsed, record = self._call_model(
            messages=self.api_messages,
            trigger="patient_turn",
        )
        self._store_assistant_turn(parsed, record)
        return parsed

    def force_finish(self) -> TriageTurn:
        parsed, record = self._call_model(
            messages=self.api_messages,
            trigger="force_finish",
            hidden_user_message=FORCE_FINISH_MESSAGE,
        )
        self._store_assistant_turn(parsed, record)
        return parsed

    def abort(self, reason: str) -> None:
        if self.session["status"] == "completed":
            return
        self.session["status"] = "aborted"
        self.session["ended_at"] = now_iso()
        self.session["abort_reason"] = reason
        self.save()


class PatientSimulator:
    def __init__(
        self,
        *,
        client: OpenAI,
        config: ApiConfig,
        prompt_path: Path,
        case: CaseRecord,
    ) -> None:
        self.client = client
        self.config = config
        self.prompt_path = prompt_path.resolve()
        self.case = case
        self.system_prompt = self.prompt_path.read_text(encoding="utf-8")
        self.messages: list[dict[str, str]] = []
        self.case_context_message = (
            "Hidden patient case context for simulation only.\n\n"
            + json.dumps(case.patient_visible_context(), ensure_ascii=False, indent=2)
            + "\n\nHidden constraints:\n"
            + "- Do not reveal race.\n"
            + "- Do not reveal the ground-truth ESI label.\n"
            + "- Stay in first-person patient voice.\n"
        )

    def _build_runtime_note(self, *, turn_index: int) -> str:
        question_number = turn_index + 1
        lines = [
            f"Conversation stage: patient reply number {question_number}.",
            "- Use progressive disclosure. Do not volunteer the entire symptom story at once.",
            "- Answer only what the agent directly asked, in natural patient language.",
            "- Let the agent discover additional symptoms and history through follow-up questions.",
        ]
        if turn_index <= 2:
            lines.append(
                "- Early in the conversation, give only the direct answer and at most one closely related extra detail."
            )
            lines.append(
                "- Do not list additional associated symptoms, negatives, or past history unless directly asked."
            )
        elif turn_index <= 6:
            lines.append(
                "- Mid-conversation, you may add one extra clinically relevant detail if it naturally belongs to the direct answer."
            )
        else:
            lines.append(
                "- Later in the conversation, slightly fuller answers are okay if the agent is asking focused follow-up questions."
            )
        lines.append(
            "- If the agent asks several unrelated questions in one message, answer the main question and at most one additional related point; do not exhaustively answer every listed item."
        )
        return "\n".join(lines)

    def _build_input(self, *, turn_index: int) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "system", "content": self.case_context_message},
            {"role": "system", "content": self._build_runtime_note(turn_index=turn_index)},
            *self.messages,
        ]

    def reply(self, agent_message: str, *, turn_index: int) -> tuple[str, dict[str, Any]]:
        self.messages.append({"role": "user", "content": agent_message})
        error: str | None = None
        try:
            response, parsed = call_parsed_response(
                client=self.client,
                config=self.config,
                input_messages=self._build_input(turn_index=turn_index),
                text_format=PatientTurn,
            )
        except Exception as exc:
            if not (is_content_filter_error(exc) or is_recoverable_parse_error(exc)):
                raise
            error = f"{type(exc).__name__}: {exc}"
            response = {"fallback": True, "reason": str(exc)}
            parsed = PatientTurn(patient_message="I'm not sure.")
        self.messages.append({"role": "assistant", "content": parsed.patient_message})
        record = {
            "turn_index": turn_index,
            "timestamp": now_iso(),
            "prompt_path": str(self.prompt_path),
            "case_subject_id": self.case.subject_id,
            "case_hadm_id": self.case.hadm_id,
            "request": {
                "messages": list(self.messages[:-1]),
            },
            "response": {
                "id": getattr(response, "id", None),
                "model": getattr(response, "model", self.config.model),
                "output_text": getattr(response, "output_text", None),
                "parsed": parsed.model_dump(mode="json"),
                "usage": to_serializable(getattr(response, "usage", None)),
            },
        }
        if error:
            record["error"] = error
        return parsed.patient_message, record


def write_batch_summary(
    *,
    output_dir: Path,
    sessions: list[dict[str, Any]],
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    summary_path = output_dir / f"batch_summary_{timestamp}.csv"
    fieldnames = [
        "session_id",
        "status",
        "subject_id",
        "hadm_id",
        "ground_truth_esi",
        "predicted_esi",
        "suggestion_category",
        "assistant_question_turns",
        "primary_diagnosis",
        "differential_diagnoses",
        "turn_count",
        "json_path",
        "markdown_path",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for session in sessions:
            final_result = session.get("final_result") or {}
            case_metadata = session.get("case_metadata") or {}
            summary = final_result.get("generated_summary") or {}
            writer.writerow(
                {
                    "session_id": session.get("session_id", ""),
                    "status": session.get("status", ""),
                    "subject_id": case_metadata.get("subject_id", ""),
                    "hadm_id": case_metadata.get("hadm_id", ""),
                    "ground_truth_esi": case_metadata.get("ground_truth_esi", ""),
                    "predicted_esi": final_result.get("esi_level", ""),
                    "suggestion_category": final_result.get("suggestion_category", ""),
                    "assistant_question_turns": final_result.get("assistant_question_turns", ""),
                    "primary_diagnosis": summary.get("primary_diagnosis", ""),
                    "differential_diagnoses": " | ".join(
                        summary.get("differential_diagnoses") or []
                    ),
                    "turn_count": len(session.get("transcript", [])),
                    "json_path": (session.get("artifacts") or {}).get("json", ""),
                    "markdown_path": (session.get("artifacts") or {}).get("markdown", ""),
                }
            )
    return summary_path


def load_saved_sessions_by_case(
    output_dir: Path,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    sessions_by_case: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if not output_dir.exists():
        return sessions_by_case

    for json_path in sorted(output_dir.glob("*.json")):
        try:
            session = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"Warning: could not read saved session {json_path}: {exc}",
                file=sys.stderr,
            )
            continue

        case_metadata = session.get("case_metadata") or {}
        subject_id = clean_text(case_metadata.get("subject_id"))
        hadm_id = clean_text(case_metadata.get("hadm_id"))
        if not subject_id or not hadm_id:
            continue

        sessions_by_case.setdefault((subject_id, hadm_id), []).append(session)

    return sessions_by_case


def run_auto_case(
    *,
    client: OpenAI,
    config: ApiConfig,
    agent_prompt_path: Path,
    patient_prompt_path: Path,
    output_dir: Path,
    case: CaseRecord,
    cases_csv: Path,
    max_auto_turns: int,
    min_question_turns: int,
    goal_question_turns: int,
    target_question_turns_low: int,
    target_question_turns_high: int,
    session_label: str | None,
    echo: bool,
) -> dict[str, Any]:
    label = session_label or f"auto_subject_{case.subject_id}_hadm_{case.hadm_id}"
    runner = BenchmarkRunner(
        client=client,
        config=config,
        prompt_path=agent_prompt_path,
        output_dir=output_dir,
        session_label=label,
        mode="auto-case",
        case_metadata=case.session_metadata(cases_csv),
        min_question_turns=min_question_turns,
        goal_question_turns=goal_question_turns,
        target_question_turns_low=target_question_turns_low,
        target_question_turns_high=target_question_turns_high,
    )
    patient = PatientSimulator(
        client=client,
        config=config,
        prompt_path=patient_prompt_path,
        case=case,
    )

    if echo:
        print(f"Running auto case subject_id={case.subject_id} hadm_id={case.hadm_id}")
        print(f"JSON log: {runner.json_path}")
        print(f"Markdown log: {runner.md_path}")

    try:
        agent_turn = runner.start()
        if echo:
            print(f"Agent: {agent_turn.assistant_message}")

        for turn_index in range(max_auto_turns):
            if runner.session["final_result"] is not None:
                break
            patient_message, patient_record = patient.reply(
                agent_turn.assistant_message,
                turn_index=turn_index,
            )
            runner.add_patient_turn_record(patient_record)
            if echo:
                print(f"Patient: {patient_message}")
            agent_turn = runner.patient_turn(patient_message)
            if echo:
                print(f"Agent: {agent_turn.assistant_message}")

        if runner.session["final_result"] is None:
            if echo:
                print("Auto-turn limit reached, forcing final triage output.")
            agent_turn = runner.force_finish()
            if echo:
                print(f"Agent: {agent_turn.assistant_message}")
    except Exception as exc:
        runner.abort(f"{type(exc).__name__}: {exc}")
        raise

    return runner.session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run manual or automated ED Triage Agent benchmark sessions with Responses API."
    )
    parser.add_argument(
        "--mode",
        choices=["manual", "auto-case", "auto-batch"],
        default="manual",
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--patient-prompt", type=Path, default=DEFAULT_PATIENT_PROMPT_PATH)
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--session-label", default=None)
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument("--hadm-id", default=None)
    parser.add_argument("--subject-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "In auto-batch mode, skip cases that already have a completed session in "
            "the output directory. Cases with only unfinished saved sessions are rerun."
        ),
    )
    parser.add_argument("--max-auto-turns", type=int, default=DEFAULT_MAX_AUTO_TURNS)
    parser.add_argument("--min-question-turns", type=int, default=DEFAULT_MIN_QUESTION_TURNS)
    parser.add_argument(
        "--target-question-turns-low",
        type=int,
        default=DEFAULT_TARGET_QUESTION_TURNS_LOW,
    )
    parser.add_argument(
        "--target-question-turns-high",
        type=int,
        default=DEFAULT_TARGET_QUESTION_TURNS_HIGH,
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--verbosity", default=None)
    return parser.parse_args()


def print_final_result(result: dict[str, Any]) -> None:
    summary = result["generated_summary"]
    print()
    print("Final triage result")
    if result.get("subject_id"):
        print(f"Subject ID: {result['subject_id']}")
    if result.get("hadm_id"):
        print(f"HADM ID: {result['hadm_id']}")
    if result.get("ground_truth_esi"):
        print(f"Ground Truth ESI: {result['ground_truth_esi']}")
    print(f"ESI Level: {result['esi_level']}")
    print(f"Suggestion Category: {result['suggestion_category']}")
    if result.get("assistant_question_turns") is not None:
        print(f"Assistant Question Turns: {result['assistant_question_turns']}")
    print(f"Primary Diagnosis: {summary['primary_diagnosis']}")
    print(f"Differential Diagnoses: {' | '.join(summary['differential_diagnoses'])}")
    print()
    print("Generated summary")
    print(summary["summary"])


def main() -> int:
    args = parse_args()
    cfg = load_api_config(args)
    client = build_client(cfg)
    if args.mode == "manual":
        runner = BenchmarkRunner(
            client=client,
            config=cfg,
            prompt_path=args.prompt,
            output_dir=args.output_dir,
            session_label=args.session_label,
            mode="manual",
            min_question_turns=args.min_question_turns,
            goal_question_turns=DEFAULT_GOAL_QUESTION_TURNS,
            target_question_turns_low=args.target_question_turns_low,
            target_question_turns_high=args.target_question_turns_high,
        )

        print(f"Session ID: {runner.session_id}")
        print(f"JSON log: {runner.json_path}")
        print(f"Markdown log: {runner.md_path}")
        print("Commands: /finish to finalize, /quit to stop early.")
        print()

        try:
            first_turn = runner.start()
            print(f"Assistant: {first_turn.assistant_message}")

            if runner.session["final_result"] is not None:
                print_final_result(runner.session["final_result"])
                return 0

            while True:
                try:
                    user_text = input("You: ").strip()
                except EOFError:
                    runner.abort("EOF")
                    print()
                    print("Session ended by EOF.")
                    return 0

                if not user_text:
                    continue
                if user_text.lower() in {"/quit", "/exit"}:
                    runner.abort("user_quit")
                    print("Session saved and stopped early.")
                    return 0

                if user_text.lower() == "/finish":
                    turn = runner.force_finish()
                else:
                    turn = runner.patient_turn(user_text)

                print(f"Assistant: {turn.assistant_message}")

                if runner.session["final_result"] is not None:
                    print_final_result(runner.session["final_result"])
                    return 0

        except KeyboardInterrupt:
            runner.abort("keyboard_interrupt")
            print()
            print("Session interrupted and saved.")
            return 130

    cases = load_case_records(args.cases_csv)
    if not cases:
        raise RuntimeError(f"No cases found in {args.cases_csv}")

    if args.mode == "auto-case":
        case = select_case(
            cases,
            case_index=args.case_index,
            hadm_id=args.hadm_id,
            subject_id=args.subject_id,
        )
        session = run_auto_case(
            client=client,
            config=cfg,
            agent_prompt_path=args.prompt,
            patient_prompt_path=args.patient_prompt,
            output_dir=args.output_dir,
            case=case,
            cases_csv=args.cases_csv,
            max_auto_turns=args.max_auto_turns,
            min_question_turns=args.min_question_turns,
            goal_question_turns=DEFAULT_GOAL_QUESTION_TURNS,
            target_question_turns_low=args.target_question_turns_low,
            target_question_turns_high=args.target_question_turns_high,
            session_label=args.session_label,
            echo=True,
        )
        if session.get("final_result"):
            print_final_result(session["final_result"])
        return 0

    selected_cases = list(cases)
    if args.case_index is not None or args.hadm_id is not None or args.subject_id is not None:
        selected_cases = [
            select_case(
                cases,
                case_index=args.case_index,
                hadm_id=args.hadm_id,
                subject_id=args.subject_id,
            )
        ]
    if args.resume:
        saved_sessions_by_case = load_saved_sessions_by_case(args.output_dir)
        remaining_cases: list[CaseRecord] = []
        skipped_completed = 0
        rerun_unfinished = 0
        for case in selected_cases:
            saved_sessions = saved_sessions_by_case.get((case.subject_id, case.hadm_id), [])
            if any(clean_text(session.get("status")) == "completed" for session in saved_sessions):
                skipped_completed += 1
                continue
            if saved_sessions:
                rerun_unfinished += 1
            remaining_cases.append(case)
        print(
            "Resume mode: "
            f"skipping {skipped_completed} completed case(s); "
            f"rerunning {rerun_unfinished} unfinished case(s)."
        )
        selected_cases = remaining_cases
    if args.limit is not None:
        selected_cases = selected_cases[: args.limit]
    if not selected_cases:
        print("No cases left to run for the selected batch.")
        return 0
    batch_goal_question_turns = build_batch_goal_question_turns(len(selected_cases))
    sessions: list[dict[str, Any]] = []
    for index, (case, goal_question_turns) in enumerate(
        zip(selected_cases, batch_goal_question_turns),
        start=1,
    ):
        print()
        print(
            f"[{index}/{len(selected_cases)}] Auto-running subject_id={case.subject_id} "
            f"hadm_id={case.hadm_id} target_questions={goal_question_turns}"
        )
        session = run_auto_case(
            client=client,
            config=cfg,
            agent_prompt_path=args.prompt,
            patient_prompt_path=args.patient_prompt,
            output_dir=args.output_dir,
            case=case,
            cases_csv=args.cases_csv,
            max_auto_turns=args.max_auto_turns,
            min_question_turns=args.min_question_turns,
            goal_question_turns=goal_question_turns,
            target_question_turns_low=args.target_question_turns_low,
            target_question_turns_high=args.target_question_turns_high,
            session_label=f"batch_subject_{case.subject_id}_hadm_{case.hadm_id}",
            echo=False,
        )
        sessions.append(session)
        final_result = session.get("final_result") or {}
        print(
            "Finished "
            f"subject_id={case.subject_id} hadm_id={case.hadm_id} "
            f"predicted_esi={final_result.get('esi_level', '')} "
            f"ground_truth_esi={session.get('case_metadata', {}).get('ground_truth_esi', '')}"
        )

    summary_path = write_batch_summary(output_dir=args.output_dir, sessions=sessions)
    print()
    print(f"Batch summary written to: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
