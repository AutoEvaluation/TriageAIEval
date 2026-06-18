from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

from .paths import PHASE2_SCRIPT, PHASE9_PROMPT_TEMPLATE, PHASE9_SUMMARY_SCRIPT


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _join(items: list[str], *, limit: int = 4) -> str:
    picked = [item for item in items if item][:limit]
    if not picked:
        return ""
    if len(picked) == 1:
        return picked[0]
    if len(picked) == 2:
        return f"{picked[0]} and {picked[1]}"
    return f"{', '.join(picked[:-1])}, and {picked[-1]}"


class TemplateSummaryAdapter:
    """Phase9-shaped payload builder with optional LLM summary generation."""

    def __init__(self) -> None:
        self._module = None
        self._phase2_module = None
        self._client = None
        self._llm_model = None
        self._prompt_template = None
        self._summary_mode = os.environ.get("ED_TRIAGE_SUMMARY_MODE", "auto").strip().lower() or "auto"

    def _ensure_loaded(self) -> None:
        if self._module is None:
            self._module = _load_module(PHASE9_SUMMARY_SCRIPT, "ed_triage_phase9_summary")

    def _serialize_row(self, structured_row: dict[str, Any]) -> dict[str, str]:
        serial: dict[str, str] = {}
        for key, value in structured_row.items():
            if value is None:
                serial[key] = ""
            elif isinstance(value, float) and value.is_integer():
                serial[key] = str(int(value))
            elif isinstance(value, int):
                serial[key] = str(value)
            else:
                serial[key] = str(value)
        return serial

    def build_payload(
        self,
        *,
        structured_row: dict[str, Any],
        predicted_esi: int,
        suggestion: str,
        session_id: str,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        row = self._serialize_row(structured_row)
        sex_labels = getattr(self._module, "SEX_AT_BIRTH_LABELS", {"0": "female", "1": "male"})
        race_labels = getattr(self._module, "RACE_LABELS", {})
        x_collected = self._module.collect_x_from_matrix(row)
        for bucket_name in ("current_positive_features", "history_positive_features", "explicit_negative_features"):
            x_collected[bucket_name] = [
                item for item in x_collected.get(bucket_name, [])
                if item not in {"female sex"}
            ]
        counts = x_collected.get("feature_counts", {})
        counts["current_positive_features"] = len(x_collected.get("current_positive_features", []))
        counts["history_positive_features"] = len(x_collected.get("history_positive_features", []))
        counts["explicit_negative_features"] = len(x_collected.get("explicit_negative_features", []))
        demographics = {
            "age": row.get("age", ""),
            "sex_at_birth": sex_labels.get(row.get("sex_at_birth", ""), row.get("sex_at_birth", "")),
            "race": race_labels.get(row.get("race", ""), row.get("race", "")),
            "pain": row.get("pain", ""),
        }
        return {
            "subject_id": row.get("subject_id", session_id),
            "hadm_id": row.get("hadm_id", "demo"),
            "predicted_esi": str(predicted_esi),
            "predicted_patient_suggestion_category": suggestion,
            "agent_visible_demographics_from_matrix": demographics,
            "x_collected_from_structured_matrix": x_collected,
            "data_access_note": (
                "This payload is intentionally limited to information available to the ED Triage "
                "Agent from the structured matrix. The agent does not have access to the original raw narrative."
            ),
        }

    def _has_llm_env(self) -> bool:
        endpoint = (
            os.environ.get("OPENAI_CHAT_ENDPOINT")
            or os.environ.get("OPENAI_ENDPOINT")
            or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
        )
        api_key = os.environ.get("OPENAI_API_KEY")
        model = (
            os.environ.get("OPEN_CHAT_MODEL")
            or os.environ.get("OPENAI_DEPLOYMENT")
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        )
        return bool(endpoint and api_key and model)

    def _should_use_llm(self) -> bool:
        if self._summary_mode == "template":
            return False
        if self._summary_mode == "llm":
            return True
        return self._has_llm_env()

    def _ensure_llm_loaded(self) -> None:
        if self._phase2_module is None:
            self._phase2_module = _load_module(PHASE2_SCRIPT, "ed_triage_phase2_client")
        if self._client is None:
            self._client = self._phase2_module.get_client()
            self._llm_model = self._phase2_module.get_api_config()["model"]
        if self._prompt_template is None:
            self._prompt_template = PHASE9_PROMPT_TEMPLATE.read_text(encoding="utf-8")

    def _render_template_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        x_collected = payload["x_collected_from_structured_matrix"]
        positives = x_collected.get("current_positive_features", [])
        history = x_collected.get("history_positive_features", [])
        negatives = x_collected.get("explicit_negative_features", [])
        modifiers = []
        for bucket in x_collected.get("key_code_features", {}).values():
            modifiers.extend(bucket)
        demographics = payload["agent_visible_demographics_from_matrix"]

        positive_text = _join(positives, limit=5) or "the symptoms collected in the chat"
        history_text = _join(history, limit=3) or "no additional history was collected"
        negative_text = _join(negatives, limit=3)
        modifier_text = _join(modifiers, limit=4)

        situation = (
            f"Your current triage chat points to {positive_text}. "
            f"Based on the information collected so far, the current model estimate is ESI {payload['predicted_esi']}, "
            f"which maps to '{payload['predicted_patient_suggestion_category']}'."
        )

        background_parts = []
        if demographics.get("age"):
            background_parts.append(f"Age collected: {demographics['age']}")
        if demographics.get("sex_at_birth"):
            background_parts.append(f"sex at birth: {demographics['sex_at_birth']}")
        if history:
            background_parts.append(f"relevant history includes {history_text}")
        if modifier_text:
            background_parts.append(f"structured modifiers include {modifier_text}")
        if negative_text:
            background_parts.append(f"explicit negatives include {negative_text}")
        if not background_parts:
            background_parts.append("Only limited background information is currently available.")
        background = "The chat-collected background includes " + "; ".join(background_parts) + "."

        assessment = (
            f"The current assessment is based on structured answers rather than a full chart. "
            f"The main concern centers on {positive_text}"
        )
        if modifier_text:
            assessment += f", with details such as {modifier_text}"
        assessment += ". This should be treated as a triage-oriented risk estimate, not a final diagnosis."

        recommendation = (
            f"The immediate recommendation is to follow the '{payload['predicted_patient_suggestion_category']}' pathway. "
            "If your symptoms are worsening, new severe symptoms appear, or you feel unsafe waiting, seek higher-level care immediately."
        )

        sbar_summary = " ".join([situation, background, assessment, recommendation])
        return {
            "case_payload": payload,
            "response": {
                "situation": situation,
                "background": background,
                "assessment": assessment,
                "recommendation": recommendation,
                "sbar_summary": sbar_summary,
            },
            "summary_mode": "template",
            "summary_model": "local_template",
        }

    def _render_llm_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        self._ensure_llm_loaded()
        messages = self._module.build_messages(self._prompt_template, payload)
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = self._client.chat.completions.create(
                    model=self._llm_model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=messages,
                )
                message_text = response.choices[0].message.content or "{}"
                parsed = self._module.parse_json_payload(message_text)
                violations = self._module.find_disallowed_patient_pronouns(parsed)
                if violations:
                    if attempt >= 3:
                        raise RuntimeError(
                            "Disallowed patient pronouns remained after retries: "
                            + ", ".join(sorted(set(violations)))
                        )
                    messages = messages + [
                        {"role": "assistant", "content": message_text},
                        {
                            "role": "user",
                            "content": (
                                "Rewrite the SBAR summary in patient-facing language. Prefer 'you' and 'your'. "
                                "Avoid third-person patient pronouns."
                            ),
                        },
                    ]
                    time.sleep(min(4 * attempt, 12))
                    continue
                return {
                    "case_payload": payload,
                    "response": parsed,
                    "summary_mode": "llm",
                    "summary_model": self._llm_model,
                }
            except Exception as exc:
                last_error = exc
                if attempt >= 3:
                    break
                time.sleep(min(4 * attempt, 12))
        raise RuntimeError(f"LLM summary generation failed: {last_error}")

    def render_summary(
        self,
        *,
        structured_row: dict[str, Any],
        predicted_esi: int,
        suggestion: str,
        session_id: str,
    ) -> dict[str, Any]:
        payload = self.build_payload(
            structured_row=structured_row,
            predicted_esi=predicted_esi,
            suggestion=suggestion,
            session_id=session_id,
        )
        if self._should_use_llm():
            try:
                return self._render_llm_summary(payload)
            except Exception:
                if self._summary_mode == "llm":
                    raise
                fallback = self._render_template_summary(payload)
                fallback["summary_mode"] = "template_fallback"
                fallback["summary_model"] = "local_template_fallback"
                return fallback
        return self._render_template_summary(payload)
