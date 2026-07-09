import json
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI

from triage_evaluation.dataset_utils import extract_ai_authored_for_doctor, extract_ai_chat_only
from triage_evaluation.llm_evaluator.prompt_triage_blockwise_v5_2 import (
    DOCTOR_OUTCOME_PROMPT_V5_2,
    DOCTOR_SUMMARY_PROMPT_V5_2,
    PATIENT_BLOCK_PROMPT_V5_2,
)


DEFAULT_MODEL_NAME = "gpt-5.2-chat"


class TriageLLMEvaluatorBlockwiseV5_2:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None, temperature: float = 0.0):
        api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY or pass api_key explicitly.")
        client_kwargs = {"api_key": api_key}
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        self.model_name = model_name or os.getenv("OPENAI_MODEL") or os.getenv("AZURE_OPENAI_DEPLOYMENT") or DEFAULT_MODEL_NAME
        self.temperature = temperature

    def _invoke(self, prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content or ""

    def _parse_json(self, raw: str, expected_keys: list) -> Dict[str, Any]:
        text = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            result = {}
            for key in expected_keys:
                score_m = re.search(rf'"{key}".*?"Score":\s*(\d+)', text, re.DOTALL)
                expl_m = re.search(rf'"{key}".*?"Explanation":\s*"([^"]+)"', text, re.DOTALL)
                result[key] = {
                    "Score": int(score_m.group(1)) if score_m else None,
                    "Explanation": expl_m.group(1) if expl_m else "parse_error",
                }
            return result

    def _gold_parts(self, gold_standard: Optional[str]) -> Tuple[str, str]:
        if gold_standard:
            return (
                "Combined clinician reference output is provided below. Treat repeated or shared clinical content across the references as a stronger consensus anchor, but score only what is explicitly observable in the AI output. Do not require exact phrasing from the references.",
                f"Combined Clinician Reference Output:\n{gold_standard}\n",
            )
        return (
            "No clinician-generated reference output is available. Score using only the EHR case and observable AI output.",
            "",
        )

    def evaluate_patient(self, ai_output: str) -> Dict[str, Any]:
        raw = self._invoke(PATIENT_BLOCK_PROMPT_V5_2.format(ai_output=extract_ai_chat_only(ai_output)))
        return self._parse_json(
            raw,
            ["Medical_Jargon", "Clarity", "Fluency", "Coherence", "Relevance"],
        )

    def evaluate_doctor_outcome(self, ehr_case: str, ai_output: str, gold_standard: Optional[str] = None) -> Dict[str, Any]:
        gold_instr, ref_section = self._gold_parts(gold_standard)
        raw = self._invoke(
            DOCTOR_OUTCOME_PROMPT_V5_2.format(
                gold_standard_instruction=gold_instr,
                ehr_case=ehr_case,
                reference_section=ref_section,
                ai_output=extract_ai_authored_for_doctor(ai_output),
            )
        )
        return self._parse_json(raw, ["Diagnosis_Accuracy", "Question_Sufficiency", "Triage_Advice_Safety"])

    def evaluate_doctor_summary(self, ehr_case: str, ai_output: str, gold_standard: Optional[str] = None) -> Dict[str, Any]:
        gold_instr, ref_section = self._gold_parts(gold_standard)
        raw = self._invoke(
            DOCTOR_SUMMARY_PROMPT_V5_2.format(
                gold_standard_instruction=gold_instr,
                ehr_case=ehr_case,
                reference_section=ref_section,
                ai_output=extract_ai_authored_for_doctor(ai_output),
            )
        )
        return self._parse_json(raw, ["Completeness", "SBAR_Adherence", "Prudence", "Brevity"])

    def _flatten(self, perspective: str, result: Dict[str, Any]) -> Dict[str, Any]:
        flat = {}
        for dim, vals in result.items():
            if isinstance(vals, dict):
                flat[f"{perspective}_{dim}_Score"] = vals.get("Score")
                flat[f"{perspective}_{dim}_Explanation"] = vals.get("Explanation")
        return flat

    def evaluate_case(self, case_id: str, ehr_case: str, ai_output: str, gold_standard: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        patient_scores = self.evaluate_patient(ai_output)
        doctor_outcome = self.evaluate_doctor_outcome(ehr_case, ai_output, gold_standard)
        doctor_summary = self.evaluate_doctor_summary(ehr_case, ai_output, gold_standard)
        result = {"case_id": case_id}
        result.update(self._flatten("Patient", patient_scores))
        result.update(self._flatten("Doctor", doctor_outcome))
        result.update(self._flatten("Doctor", doctor_summary))
        result["llm_eval_seconds"] = round(time.time() - t0, 1)
        result["gold_standard_used"] = gold_standard is not None
        return result
