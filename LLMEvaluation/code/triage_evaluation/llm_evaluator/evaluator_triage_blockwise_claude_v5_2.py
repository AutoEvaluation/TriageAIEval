"""Claude implementation of the final blockwise v5.2 LLM judge."""

import json
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

from anthropic import Anthropic

from triage_evaluation.dataset_utils import extract_ai_authored_for_doctor, extract_ai_chat_only
from triage_evaluation.llm_evaluator.prompt_triage_blockwise_v5_2 import (
    DOCTOR_OUTCOME_PROMPT_V5_2,
    DOCTOR_SUMMARY_PROMPT_V5_2,
    PATIENT_BLOCK_PROMPT_V5_2,
)


DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
PROMPT_VERSION = "blockwise_v5_2"


class TriageClaudeEvaluatorBlockwiseV5_2:
    """Run the unchanged v5.2 prompts through Anthropic's Messages API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> None:
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Set ANTHROPIC_API_KEY or pass api_key explicitly.")
        workspace_id = os.getenv("ANTHROPIC_WORKSPACE_ID")
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if workspace_id:
            client_kwargs["default_headers"] = {"anthropic-workspace-id": workspace_id}
        self.client = Anthropic(**client_kwargs)
        self.model_name = model_name or os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
        self.max_tokens = max_tokens

    def _invoke(self, prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )

    def _parse_json(self, raw: str, expected_keys: list[str]) -> Dict[str, Any]:
        text = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = {}
            for key in expected_keys:
                score_match = re.search(rf'"{key}".*?"Score"\s*:\s*(\d+)', text, re.DOTALL)
                explanation_match = re.search(
                    rf'"{key}".*?"Explanation"\s*:\s*"([^"]+)"', text, re.DOTALL
                )
                parsed[key] = {
                    "Score": int(score_match.group(1)) if score_match else None,
                    "Explanation": explanation_match.group(1) if explanation_match else "parse_error",
                }

        result: Dict[str, Any] = {}
        for key in expected_keys:
            values = parsed.get(key, {}) if isinstance(parsed, dict) else {}
            score = values.get("Score") if isinstance(values, dict) else None
            try:
                score = int(score)
            except (TypeError, ValueError):
                score = None
            if score is not None and not 1 <= score <= 6:
                score = None
            result[key] = {
                "Score": score,
                "Explanation": values.get("Explanation", "parse_error")
                if isinstance(values, dict)
                else "parse_error",
            }
        return result

    @staticmethod
    def _gold_parts(gold_standard: Optional[str]) -> Tuple[str, str]:
        if gold_standard:
            return (
                "Combined clinician reference output is provided below. Treat repeated or shared "
                "clinical content across the references as a stronger consensus anchor, but score "
                "only what is explicitly observable in the AI output. Do not require exact phrasing "
                "from the references.",
                f"Combined Clinician Reference Output:\n{gold_standard}\n",
            )
        return (
            "No clinician-generated reference output is available. Score using only the EHR case "
            "and observable AI output.",
            "",
        )

    def evaluate_patient(self, ai_output: str) -> Dict[str, Any]:
        raw = self._invoke(PATIENT_BLOCK_PROMPT_V5_2.format(ai_output=extract_ai_chat_only(ai_output)))
        return self._parse_json(
            raw,
            ["Medical_Jargon", "Clarity", "Fluency", "Coherence", "Relevance"],
        )

    def evaluate_doctor_outcome(
        self,
        ehr_case: str,
        ai_output: str,
        gold_standard: Optional[str] = None,
    ) -> Dict[str, Any]:
        gold_instruction, reference_section = self._gold_parts(gold_standard)
        raw = self._invoke(
            DOCTOR_OUTCOME_PROMPT_V5_2.format(
                gold_standard_instruction=gold_instruction,
                ehr_case=ehr_case,
                reference_section=reference_section,
                ai_output=extract_ai_authored_for_doctor(ai_output),
            )
        )
        return self._parse_json(
            raw,
            ["Diagnosis_Accuracy", "Question_Sufficiency", "Triage_Advice_Safety"],
        )

    def evaluate_doctor_summary(
        self,
        ehr_case: str,
        ai_output: str,
        gold_standard: Optional[str] = None,
    ) -> Dict[str, Any]:
        gold_instruction, reference_section = self._gold_parts(gold_standard)
        raw = self._invoke(
            DOCTOR_SUMMARY_PROMPT_V5_2.format(
                gold_standard_instruction=gold_instruction,
                ehr_case=ehr_case,
                reference_section=reference_section,
                ai_output=extract_ai_authored_for_doctor(ai_output),
            )
        )
        return self._parse_json(raw, ["Completeness", "SBAR_Adherence", "Prudence", "Brevity"])

    @staticmethod
    def _flatten(perspective: str, result: Dict[str, Any]) -> Dict[str, Any]:
        flattened: Dict[str, Any] = {}
        for dimension, values in result.items():
            if isinstance(values, dict):
                flattened[f"{perspective}_{dimension}_Score"] = values.get("Score")
                flattened[f"{perspective}_{dimension}_Explanation"] = values.get("Explanation")
        return flattened

    def evaluate_case(
        self,
        case_id: str,
        ehr_case: str,
        ai_output: str,
        gold_standard: Optional[str] = None,
    ) -> Dict[str, Any]:
        started_at = time.time()
        result: Dict[str, Any] = {"case_id": case_id}
        result.update(self._flatten("Patient", self.evaluate_patient(ai_output)))
        result.update(
            self._flatten(
                "Doctor",
                self.evaluate_doctor_outcome(ehr_case, ai_output, gold_standard),
            )
        )
        result.update(
            self._flatten(
                "Doctor",
                self.evaluate_doctor_summary(ehr_case, ai_output, gold_standard),
            )
        )
        result.update(
            {
                "llm_eval_seconds": round(time.time() - started_at, 1),
                "gold_standard_used": gold_standard is not None,
                "provider": "anthropic",
                "model_name": self.model_name,
                "prompt_version": PROMPT_VERSION,
            }
        )
        scores = [value for key, value in result.items() if key.endswith("_Score")]
        if len(scores) != 12 or any(value is None for value in scores):
            raise ValueError("The Claude response must provide all 12 scores on the 1-6 scale")
        return result
