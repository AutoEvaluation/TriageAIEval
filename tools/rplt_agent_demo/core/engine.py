from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .artifacts import load_phase7_tree_bundle
from .model_adapter import Phase4RandomForestAdapter
from .summary_adapter import TemplateSummaryAdapter


MISSING_SENTINEL = -1.0
DETAIL_SUFFIXES = (
    "_laterality",
    "_duration",
    "_intensity",
    "_severity",
    "_frequency",
    "_count",
)

YES_NO_OPTIONS = [
    {"label": "Yes", "value": "yes"},
    {"label": "No", "value": "no"},
    {"label": "Not sure", "value": "unknown"},
]

SEX_OPTIONS = [
    {"label": "Female", "value": "female"},
    {"label": "Male", "value": "male"},
    {"label": "Prefer not to say", "value": "unknown"},
]

PREGNANCY_OPTIONS = [
    {"label": "Yes", "value": "yes"},
    {"label": "No", "value": "no"},
    {"label": "Not sure", "value": "unknown"},
]

DETAIL_UNKNOWN_OPTIONS = [
    {"label": "I don't have this symptom", "value": "not_present"},
    {"label": "Not sure", "value": "unknown"},
]

DURATION_OPTIONS = [
    {"label": "Minutes", "value": "minutes"},
    {"label": "Hours", "value": "hours"},
    {"label": "Days", "value": "days"},
    {"label": "Weeks", "value": "weeks"},
    {"label": "Months or longer", "value": "months_or_longer"},
    *DETAIL_UNKNOWN_OPTIONS,
]

LATERALITY_OPTIONS = [
    {"label": "Left", "value": "left"},
    {"label": "Right", "value": "right"},
    {"label": "Both sides", "value": "bilateral"},
    {"label": "Midline", "value": "midline"},
    *DETAIL_UNKNOWN_OPTIONS,
]

SEVERITY_OPTIONS = [
    {"label": "Mild", "value": "mild"},
    {"label": "Moderate", "value": "moderate"},
    {"label": "Severe", "value": "severe"},
    *DETAIL_UNKNOWN_OPTIONS,
]

FREQUENCY_OPTIONS = [
    {"label": "Low", "value": "low"},
    {"label": "Moderate", "value": "moderate"},
    {"label": "High", "value": "high"},
    *DETAIL_UNKNOWN_OPTIONS,
]


KEYWORD_HINTS = {
    "abdominal_pain": ["abdominal pain", "stomach pain", "belly pain", "abd pain"],
    "chest_pain": ["chest pain", "pressure in chest", "tightness in chest"],
    "dyspnea": ["shortness of breath", "can't breathe", "trouble breathing", "breathless", "dyspnea"],
    "headache": ["headache", "migraine", "head pain"],
    "nausea": ["nausea", "queasy"],
    "vomiting": ["vomiting", "throwing up"],
    "fever": ["fever", "temperature"],
    "cough": ["cough", "coughing"],
    "sore_throat": ["sore throat", "throat pain"],
    "back_pain": ["back pain"],
    "lower_back_pain": ["lower back pain"],
    "leg_pain": ["leg pain"],
    "flank_pain": ["flank pain", "side pain"],
    "constipation": ["constipation", "constipated"],
    "diarrhea": ["diarrhea", "diarrhoea"],
    "dizziness": ["dizziness", "dizzy", "lightheaded"],
    "rectal_bleeding": ["rectal bleeding", "blood in stool", "brbpr"],
    "pain_when_urinating": ["pain when urinating", "painful urination", "burning urination", "burning when i pee"],
    "facial_weakness": ["facial weakness", "face droop", "drooping face"],
}


@dataclass
class QuestionSpec:
    feature_id: str
    attribute_type: str
    prompt: str
    short_label: str
    kind: str
    options: list[dict[str, str]] = field(default_factory=list)
    placeholder: str = ""
    min_value: int | None = None
    max_value: int | None = None
    step: int | None = None
    source: str = "tree"
    helper: str = ""


@dataclass
class SessionState:
    session_id: str
    created_at: float
    patient_state: "PatientState"
    transcript: list[dict[str, Any]] = field(default_factory=list)
    opening_cursor: int = 0
    current_question: QuestionSpec | None = None
    completed: bool = False
    result: dict[str, Any] | None = None


class PatientState:
    def __init__(self, catalog: dict[str, dict[str, Any]]) -> None:
        self.catalog = catalog
        self.raw_values: dict[str, Any] = {}
        self.answered_features: set[str] = set()
        self.answer_sources: dict[str, str] = {}
        self.free_text: str = ""
        self.extra_fields: dict[str, Any] = {}

    def _feature_entry(self, feature_id: str) -> dict[str, Any]:
        return self.catalog.get(
            feature_id,
            {
                "feature_id": feature_id,
                "attribute_type": "presence",
                "question": feature_id.replace("_", " "),
                "short_label": feature_id.replace("_", " "),
                "raw_feature_names": feature_id,
            },
        )

    def _raw_feature_names(self, feature_id: str) -> list[str]:
        entry = self._feature_entry(feature_id)
        raw = str(entry.get("raw_feature_names", feature_id))
        return [item for item in raw.split("|") if item]

    def _base_feature(self, feature_id: str) -> str | None:
        for suffix in DETAIL_SUFFIXES:
            if feature_id.endswith(suffix):
                return feature_id[: -len(suffix)]
        return None

    def _mark_answered(self, feature_id: str, source: str) -> None:
        self.answered_features.add(feature_id)
        self.answer_sources[feature_id] = source

    def _set_binary_feature(self, feature_id: str, value: float | None, *, source: str) -> None:
        for raw_name in self._raw_feature_names(feature_id):
            self.raw_values[raw_name] = value
        self._mark_answered(feature_id, source)

    def _set_detail_feature(
        self,
        feature_id: str,
        *,
        code_value: int | None,
        present_value: int | None,
        source: str,
    ) -> None:
        raw_names = self._raw_feature_names(feature_id)
        for raw_name in raw_names:
            if raw_name.endswith("_code"):
                self.raw_values[raw_name] = code_value
            elif raw_name.endswith("_present"):
                self.raw_values[raw_name] = present_value
            else:
                self.raw_values[raw_name] = code_value
        base_feature = self._base_feature(feature_id)
        if base_feature and base_feature in self.catalog and code_value is not None:
            if present_value == 0:
                self.raw_values[base_feature] = 0.0
            elif present_value == 1:
                self.raw_values[base_feature] = 1.0
        self._mark_answered(feature_id, source)

    def _seed_from_free_text(self, text: str) -> None:
        lower = text.lower()
        for feature_id, patterns in KEYWORD_HINTS.items():
            if feature_id in self.answered_features:
                continue
            if any(pattern in lower for pattern in patterns):
                self._set_binary_feature(feature_id, 1.0, source="parser")

        pain_match = re.search(r"\b([0-9]|10)\s*(?:/|out of)\s*10\b", lower)
        if pain_match and "pain" not in self.answered_features:
            self.raw_values["pain"] = float(pain_match.group(1))
            self._mark_answered("pain", "parser")

    def record_answer(self, feature_id: str, value: Any) -> None:
        entry = self._feature_entry(feature_id)
        attribute_type = entry.get("attribute_type", "presence")

        if feature_id == "symptom_free_text":
            self.free_text = str(value or "").strip()
            self.extra_fields["symptom_free_text"] = self.free_text
            self._mark_answered(feature_id, "user")
            if self.free_text:
                self._seed_from_free_text(self.free_text)
            return

        if feature_id == "age":
            self.raw_values["age"] = float(value) if value not in ("", None) else None
            self._mark_answered(feature_id, "user")
            return

        if feature_id == "sex_at_birth":
            if value == "female":
                self.raw_values["sex_at_birth"] = 0.0
                self.raw_values["female_sex"] = 1.0
            elif value == "male":
                self.raw_values["sex_at_birth"] = 1.0
                self.raw_values["female_sex"] = 0.0
            else:
                self.raw_values["sex_at_birth"] = None
                self.raw_values["female_sex"] = None
            self._mark_answered(feature_id, "user")
            return

        if feature_id == "pregnancy_status":
            self.extra_fields["pregnancy_status"] = value
            self._mark_answered(feature_id, "user")
            return

        if feature_id == "pain":
            self.raw_values["pain"] = float(value) if value not in ("", None) else None
            self._mark_answered(feature_id, "user")
            return

        if attribute_type in {"presence", "history"}:
            if value == "yes":
                self._set_binary_feature(feature_id, 1.0, source="user")
            elif value == "no":
                self._set_binary_feature(feature_id, 0.0, source="user")
            else:
                self._set_binary_feature(feature_id, None, source="user")
            return

        if attribute_type == "duration":
            mapping = {
                "minutes": 1,
                "hours": 2,
                "days": 3,
                "weeks": 4,
                "months_or_longer": 5,
            }
            if value == "not_present":
                self._set_detail_feature(feature_id, code_value=0, present_value=0, source="user")
            elif value in mapping:
                self._set_detail_feature(feature_id, code_value=mapping[value], present_value=1, source="user")
            else:
                self._set_detail_feature(feature_id, code_value=None, present_value=None, source="user")
            return

        if attribute_type == "laterality":
            mapping = {"left": 1, "right": 2, "bilateral": 3, "midline": 6}
            if value == "not_present":
                self._set_detail_feature(feature_id, code_value=0, present_value=0, source="user")
            elif value in mapping:
                self._set_detail_feature(feature_id, code_value=mapping[value], present_value=1, source="user")
            else:
                self._set_detail_feature(feature_id, code_value=None, present_value=None, source="user")
            return

        if attribute_type in {"intensity", "severity"}:
            mapping = {"mild": 1, "moderate": 2, "severe": 3}
            if value == "not_present":
                self._set_detail_feature(feature_id, code_value=0, present_value=0, source="user")
            elif value in mapping:
                self._set_detail_feature(feature_id, code_value=mapping[value], present_value=1, source="user")
            else:
                self._set_detail_feature(feature_id, code_value=None, present_value=None, source="user")
            return

        if attribute_type in {"frequency", "count"}:
            mapping = {"low": 1, "moderate": 2, "high": 3}
            if value == "not_present":
                self._set_detail_feature(feature_id, code_value=0, present_value=0, source="user")
            elif value in mapping:
                self._set_detail_feature(feature_id, code_value=mapping[value], present_value=1, source="user")
            else:
                self._set_detail_feature(feature_id, code_value=None, present_value=None, source="user")
            return

        self.extra_fields[feature_id] = value
        self._mark_answered(feature_id, "user")

    def maybe_auto_fill(self, feature_id: str, raw_feature_name: str) -> bool:
        if feature_id == "female_sex" and "sex_at_birth" in self.raw_values:
            if "female_sex" not in self.raw_values:
                self.raw_values["female_sex"] = 1.0 if self.raw_values.get("sex_at_birth") == 0.0 else 0.0
            self._mark_answered(feature_id, "derived")
            return True

        base_feature = self._base_feature(feature_id)
        if raw_feature_name.endswith("_present") and base_feature and base_feature in self.raw_values:
            if self.raw_values[base_feature] == 0.0:
                self._set_detail_feature(feature_id, code_value=0, present_value=0, source="derived")
                return True
        return False

    def has_resolved_feature(self, feature_id: str, raw_feature_name: str) -> bool:
        if feature_id in self.answered_features:
            return True
        if raw_feature_name in self.raw_values:
            return True
        return self.maybe_auto_fill(feature_id, raw_feature_name)

    def numeric_value(self, raw_feature_name: str) -> float:
        value = self.raw_values.get(raw_feature_name, None)
        if value in ("", None):
            return MISSING_SENTINEL
        try:
            return float(value)
        except (TypeError, ValueError):
            return MISSING_SENTINEL

    def to_structured_row(self, session_id: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "subject_id": f"demo-{session_id[:8]}",
            "hadm_id": "demo",
            "acuity": "",
        }
        row.update(self.raw_values)
        return row


class TreeQuestionPolicy:
    def __init__(self) -> None:
        tree_bundle = load_phase7_tree_bundle()
        self.tree = tree_bundle["tree"]
        self.opening_sequence = tree_bundle.get("opening_sequence", [])
        self.catalog = {
            item["feature_id"]: item
            for item in tree_bundle.get("question_catalog", [])
        }

    def _friendly_prompt(self, feature_id: str, prompt: str) -> str:
        text = prompt.strip()
        if not text:
            text = feature_id.replace("_", " ").capitalize() + "?"
        replacements = [
            ("Does the patient have ", "Do you have "),
            ("Has the patient had a history of ", "Have you had a history of "),
            ("Does the patient have any ", "Do you have any "),
        ]
        for before, after in replacements:
            if text.startswith(before):
                text = after + text[len(before) :]
                break
        if feature_id == "female_sex":
            return "What was your assigned sex at birth?"
        if not text.endswith("?") and not text.endswith("."):
            text += "?"
        return text

    def _question_spec(self, feature_id: str, *, source: str) -> QuestionSpec:
        entry = self.catalog.get(feature_id, {})
        attribute_type = entry.get("attribute_type", "presence")
        prompt = self._friendly_prompt(feature_id, entry.get("question", ""))
        short_label = entry.get("short_label", feature_id.replace("_", " "))

        if feature_id == "symptom_free_text":
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="textarea",
                placeholder="Tell me what is happening in your own words...",
                source=source,
                helper="Free-text chief complaint to start the triage intake.",
            )

        if feature_id in {"age", "pain"}:
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="number",
                min_value=0,
                max_value=120 if feature_id == "age" else 10,
                step=1,
                source=source,
                helper="Use a whole number.",
            )

        if feature_id == "sex_at_birth":
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=SEX_OPTIONS,
                source=source,
            )

        if feature_id == "pregnancy_status":
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=PREGNANCY_OPTIONS,
                source=source,
            )

        if attribute_type in {"presence", "history"}:
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=YES_NO_OPTIONS,
                source=source,
            )

        if attribute_type == "duration":
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=DURATION_OPTIONS,
                source=source,
            )

        if attribute_type == "laterality":
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=LATERALITY_OPTIONS,
                source=source,
            )

        if attribute_type in {"intensity", "severity"}:
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=SEVERITY_OPTIONS,
                source=source,
            )

        if attribute_type in {"frequency", "count"}:
            return QuestionSpec(
                feature_id=feature_id,
                attribute_type=attribute_type,
                prompt=prompt,
                short_label=short_label,
                kind="choice",
                options=FREQUENCY_OPTIONS,
                source=source,
            )

        return QuestionSpec(
            feature_id=feature_id,
            attribute_type=attribute_type,
            prompt=prompt,
            short_label=short_label,
            kind="choice",
            options=YES_NO_OPTIONS,
            source=source,
        )

    def next_opening_question(self, session: SessionState) -> QuestionSpec | None:
        while session.opening_cursor < len(self.opening_sequence):
            item = self.opening_sequence[session.opening_cursor]
            feature_id = item["feature_id"]
            if (
                feature_id == "pregnancy_status"
                and session.patient_state.raw_values.get("sex_at_birth") != 0.0
            ):
                session.opening_cursor += 1
                continue
            return self._question_spec(feature_id, source="opening")
        return None

    def tree_state(self, patient_state: PatientState) -> dict[str, Any]:
        node = self.tree
        trace: list[dict[str, Any]] = []
        while node.get("type") == "split":
            feature_id = node["feature_id"]
            raw_feature_name = node["raw_feature_name"]
            if not patient_state.has_resolved_feature(feature_id, raw_feature_name):
                return {
                    "status": "question",
                    "question": self._question_spec(feature_id, source="tree"),
                    "node": node,
                    "trace": trace,
                }
            numeric_value = patient_state.numeric_value(raw_feature_name)
            branch_name = "left" if numeric_value <= float(node["threshold"]) else "right"
            trace.append(
                {
                    "feature_id": feature_id,
                    "question": node.get("question", ""),
                    "value": numeric_value,
                    "threshold": float(node["threshold"]),
                    "branch": branch_name,
                    "condition": node.get(f"{branch_name}_condition", ""),
                }
            )
            node = node[branch_name]

        return {
            "status": "leaf",
            "leaf": node,
            "trace": trace,
        }


class TriageEngine:
    def __init__(self) -> None:
        self.policy = TreeQuestionPolicy()
        self.predictor = Phase4RandomForestAdapter()
        self.summary_adapter = TemplateSummaryAdapter()
        self.sessions: dict[str, SessionState] = {}

    def _assistant_message(self, text: str) -> dict[str, str]:
        return {"role": "assistant", "content": text}

    def _user_message(self, text: str) -> dict[str, str]:
        return {"role": "user", "content": text}

    def create_session(self) -> dict[str, Any]:
        session_id = uuid.uuid4().hex
        state = SessionState(
            session_id=session_id,
            created_at=time.time(),
            patient_state=PatientState(self.policy.catalog),
        )
        state.transcript.append(
            self._assistant_message(
                "This demo uses the phase7 decision-tree policy to guide the intake, then hands the collected structured data to the frozen phase4 ESI model."
            )
        )
        question = self.policy.next_opening_question(state)
        state.current_question = question
        if question is not None:
            state.transcript.append(self._assistant_message(question.prompt))
        self.sessions[session_id] = state
        return self._session_payload(state)

    def _stringify_answer(self, question: QuestionSpec, value: Any) -> str:
        if question.kind == "choice":
            for option in question.options:
                if option["value"] == value:
                    return option["label"]
        return str(value)

    def answer(self, session_id: str, value: Any) -> dict[str, Any]:
        session = self.sessions[session_id]
        if session.completed or session.current_question is None:
            return self._session_payload(session)

        question = session.current_question
        session.transcript.append(self._user_message(self._stringify_answer(question, value)))
        session.patient_state.record_answer(question.feature_id, value)

        if question.source == "opening":
            session.opening_cursor += 1
            next_question = self.policy.next_opening_question(session)
            if next_question is not None:
                session.current_question = next_question
                session.transcript.append(self._assistant_message(next_question.prompt))
                return self._session_payload(session)

        tree_state = self.policy.tree_state(session.patient_state)
        if tree_state["status"] == "question":
            next_question = tree_state["question"]
            session.current_question = next_question
            session.transcript.append(self._assistant_message(next_question.prompt))
            return self._session_payload(session, tree_state=tree_state)

        return self.finish(session_id, tree_state=tree_state)

    def finish(self, session_id: str, *, tree_state: dict[str, Any] | None = None) -> dict[str, Any]:
        session = self.sessions[session_id]
        if session.completed:
            return self._session_payload(session)

        tree_state = tree_state or self.policy.tree_state(session.patient_state)
        if tree_state["status"] == "leaf":
            tree_prediction = int(tree_state["leaf"].get("predicted_class", 0) or 0)
            tree_complete = True
        else:
            tree_prediction = int(tree_state["node"].get("predicted_class", 0) or 0)
            tree_complete = False

        structured_row = session.patient_state.to_structured_row(session.session_id)
        prediction = self.predictor.predict(structured_row)
        summary = self.summary_adapter.render_summary(
            structured_row=structured_row,
            predicted_esi=prediction.predicted_esi,
            suggestion=prediction.suggestion,
            session_id=session.session_id,
        )

        session.result = {
            "tree_prediction": tree_prediction,
            "tree_complete": tree_complete,
            "tree_trace": tree_state.get("trace", []),
            "model_prediction": {
                "predicted_esi": prediction.predicted_esi,
                "suggestion": prediction.suggestion,
                "model_name": prediction.model_name,
                "probabilities": prediction.probabilities,
            },
            "summary": summary["response"],
            "case_payload": summary["case_payload"],
            "summary_mode": summary.get("summary_mode", "template"),
            "summary_model": summary.get("summary_model", "local_template"),
        }
        session.completed = True
        session.current_question = None
        session.transcript.append(
            self._assistant_message(
                f"Current triage estimate: ESI {prediction.predicted_esi}. Recommended pathway: {prediction.suggestion}."
            )
        )
        return self._session_payload(session)

    def _session_payload(self, session: SessionState, *, tree_state: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "session_id": session.session_id,
            "completed": session.completed,
            "transcript": session.transcript,
            "question": self._question_to_dict(session.current_question),
            "result": session.result,
        }
        if tree_state is not None:
            payload["tree_status"] = tree_state["status"]
            payload["tree_trace"] = tree_state.get("trace", [])
        return payload

    def _question_to_dict(self, question: QuestionSpec | None) -> dict[str, Any] | None:
        if question is None:
            return None
        return {
            "feature_id": question.feature_id,
            "attribute_type": question.attribute_type,
            "prompt": question.prompt,
            "short_label": question.short_label,
            "kind": question.kind,
            "options": question.options,
            "placeholder": question.placeholder,
            "min_value": question.min_value,
            "max_value": question.max_value,
            "step": question.step,
            "source": question.source,
            "helper": question.helper,
        }
