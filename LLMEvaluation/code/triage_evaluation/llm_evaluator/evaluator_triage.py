"""
evaluator_triage.py  —  LLM Evaluator for Triage AI
=====================================================
Two evaluation perspectives:
  - Patient perspective: dialogue quality (Medical Jargon, Clarity, Fluency, Coherence, Relevance)
  - Doctor perspective:  clinical accuracy + summary quality
                         (Diagnosis Accuracy, Question Sufficiency, Triage Advice Safety,
                          Completeness, SBAR Adherence, Prudence, Brevity)

"""

import os
import re
import json
import time
import pandas as pd
from typing import Dict, Any, Optional
from openai import OpenAI

try:
    from .prompt_triage import PATIENT_PROMPT, DOCTOR_PROMPT
except ImportError:
    from llm_evaluator.prompt_triage import PATIENT_PROMPT, DOCTOR_PROMPT

try:
    from ..dataset_utils import extract_ai_authored_for_doctor, extract_ai_chat_only
except ImportError:
    from triage_evaluation.dataset_utils import extract_ai_authored_for_doctor, extract_ai_chat_only


DEFAULT_AZURE_ENDPOINT = "https://api.openai.com/v1"
DEFAULT_MODEL_NAME = "gpt-5.2-chat"


class TriageLLMEvaluator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
    ):
        api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set AZURE_OPENAI_API_KEY or pass api_key explicitly.")

        self.client = OpenAI(
            base_url=os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("OPENAI_BASE_URL") or DEFAULT_AZURE_ENDPOINT,
            api_key=api_key,
            timeout=120.0,
        )
        self.model_name = model_name or os.getenv("AZURE_OPENAI_DEPLOYMENT") or DEFAULT_MODEL_NAME
        self.temperature = temperature

    def _invoke(self, prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content or ""

    # ------------------------------------------------------------------ #
    #  JSON parser (robust fallback)                                       #
    # ------------------------------------------------------------------ #
    def _parse_json(self, raw: str, expected_keys: list) -> Dict[str, Any]:
        # Strip markdown code fences if present
        text = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: extract each dimension with regex
            result = {}
            for key in expected_keys:
                score_m = re.search(
                    rf'"{key}".*?"Score":\s*(\d+)', text, re.DOTALL
                )
                expl_m = re.search(
                    rf'"{key}".*?"Explanation":\s*"([^"]+)"', text, re.DOTALL
                )
                result[key] = {
                    "Score":       int(score_m.group(1)) if score_m else None,
                    "Explanation": expl_m.group(1) if expl_m else "parse_error",
                }
            return result

    # ------------------------------------------------------------------ #
    #  Patient Perspective Evaluation                                      #
    #  Evaluates dialogue quality from a patient's point of view           #
    #  Input: AI output only (no EHR case needed)                          #
    # ------------------------------------------------------------------ #
    def evaluate_patient(self, ai_output: str) -> Dict[str, Any]:
        prompt = PATIENT_PROMPT.format(ai_output=extract_ai_chat_only(ai_output))
        raw = self._invoke(prompt)
        return self._parse_json(
            raw,
            ["Medical_Jargon", "Clarity", "Fluency", "Coherence", "Relevance"],
        )

    # ------------------------------------------------------------------ #
    #  Doctor Perspective Evaluation                                       #
    #  Evaluates clinical accuracy and summary quality                     #
    #  Input: EHR case + AI output (+ gold standard if available)          #
    # ------------------------------------------------------------------ #
    def evaluate_doctor(
        self,
        ehr_case: str,
        ai_output: str,
        gold_standard: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Build gold standard instruction and reference section
        if gold_standard:
            gold_instr  = (
                "You will also be provided with a Gold Standard Triage Chat written by a clinician. "
                "Use it as the reference when evaluating Completeness and SBAR Adherence."
            )
            ref_section = f"Gold Standard Triage Chat (clinician-written):\n{gold_standard}\n"
        else:
            gold_instr  = (
                "No gold standard is available. Evaluate based on clinical best practice."
            )
            ref_section = ""

        prompt = DOCTOR_PROMPT.format(
            gold_standard_instruction=gold_instr,
            ehr_case=ehr_case,
            reference_section=ref_section,
            ai_output=extract_ai_authored_for_doctor(ai_output),
        )
        raw = self._invoke(prompt)
        return self._parse_json(
            raw,
            [
                "Diagnosis_Accuracy", "Question_Sufficiency", "Triage_Advice_Safety",
                "Completeness", "SBAR_Adherence", "Prudence", "Brevity",
            ],
        )

    # ------------------------------------------------------------------ #
    #  Flatten results to a single dict (one row per case)                 #
    # ------------------------------------------------------------------ #
    def _flatten(self, perspective: str, result: Dict) -> Dict:
        flat = {}
        for dim, vals in result.items():
            if isinstance(vals, dict):
                flat[f"{perspective}_{dim}_Score"]       = vals.get("Score")
                flat[f"{perspective}_{dim}_Explanation"] = vals.get("Explanation")
            else:
                flat[f"{perspective}_{dim}"] = vals
        return flat

    # ------------------------------------------------------------------ #
    #  Evaluate a single case                                              #
    # ------------------------------------------------------------------ #
    def evaluate_case(
        self,
        case_id: str,
        ehr_case: str,
        ai_output: str,
        gold_standard: Optional[str] = None,
    ) -> Dict:
        t0 = time.time()

        # Patient perspective — dialogue quality
        patient_scores = self.evaluate_patient(ai_output)

        # Doctor perspective — clinical accuracy + summary quality
        doctor_scores  = self.evaluate_doctor(ehr_case, ai_output, gold_standard)

        result = {"case_id": case_id}
        result.update(self._flatten("Patient", patient_scores))
        result.update(self._flatten("Doctor",  doctor_scores))
        result["llm_eval_seconds"]   = round(time.time() - t0, 1)
        result["gold_standard_used"] = gold_standard is not None

        return result

    # ------------------------------------------------------------------ #
    #  Batch evaluate from folder                                          #
    # ------------------------------------------------------------------ #
    def evaluate_folder(
        self,
        ehr_folder: str,
        ai_folder: str,
        gold_folder: Optional[str] = None,
        output_csv: str = "llm_eval_results.csv",
    ) -> pd.DataFrame:
        import os
        records = []

        for fname in sorted(os.listdir(ai_folder)):
            if not fname.endswith(".txt"):
                continue
            case_id = fname.replace(".txt", "")

            ehr_path = os.path.join(ehr_folder, fname)
            if not os.path.exists(ehr_path):
                print(f"  [skip] no EHR file for {case_id}")
                continue

            ehr_text = open(ehr_path, encoding="utf-8", errors="replace").read()
            ai_text  = open(
                os.path.join(ai_folder, fname),
                encoding="utf-8", errors="replace"
            ).read()

            gold_text = None
            if gold_folder:
                gpath = os.path.join(gold_folder, fname)
                if os.path.exists(gpath):
                    gold_text = open(gpath, encoding="utf-8", errors="replace").read()

            rec = self.evaluate_case(case_id, ehr_text, ai_text, gold_text)
            records.append(rec)
            print(f"  ✓ {case_id}  ({rec['llm_eval_seconds']}s)")

        df = pd.DataFrame(records)
        df.to_csv(output_csv, index=False)
        print(f"\nSaved → {output_csv}")
        return df
