#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import traceback
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from openai import BadRequestError, OpenAI
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize


RARE_CASES_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_CSV = RARE_CASES_ROOT / "data" / "rare_cases_benchmark.csv"
DEFAULT_OUTPUT_ROOT = RARE_CASES_ROOT / "output_Agent"
DEFAULT_RPLT_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", RARE_CASES_ROOT / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()

BRANCH = "no_pain_race"
ID_COLS = ["subject_id", "hadm_id"]
VALID_CLASSES = [1, 2, 3, 4]

XCC_COLS = [
    "age",
    "sex_at_birth",
    "hypertension",
    "diabetes",
    "cc_abdominal_pain",
    "cc_chest_pain",
    "cc_dyspnea",
    "cc_dizziness_lightheadedness",
    "cc_nausea_vomiting",
    "cc_back_pain",
    "cc_headache",
    "cc_confusion_ams",
    "cc_fever",
]

ESI_TO_CANDIDATE_SUGGESTIONS = {
    1: ["Call an ambulance"],
    2: ["Seek emergency care"],
    3: ["Seek emergency care", "Seek urgent medical care"],
    4: ["Seek urgent medical care", "See primary care, non urgent"],
    5: ["See primary care, non urgent", "Self care"],
}


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def normalize_base_url(url: str | None) -> str | None:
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


def build_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for Agent LLM stages.")
    base_url = normalize_base_url(
        os.environ.get("OPENAI_CHAT_ENDPOINT")
        or os.environ.get("OPENAI_ENDPOINT")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("AZURE_OPENAI_ENDPOINT")
    )
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def requires_llm(args: argparse.Namespace) -> bool:
    return args.stop_after not in {"prepare", "predict"}


def validate_llm_environment(args: argparse.Namespace) -> None:
    if not requires_llm(args):
        return
    if args.stop_after == "suggest" and args.suggestion_fallback_only:
        return

    missing = []
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        missing.append("OPENAI_API_KEY")
    if not (
        os.environ.get("OPENAI_CHAT_ENDPOINT", "").strip()
        or os.environ.get("OPENAI_ENDPOINT", "").strip()
        or os.environ.get("OPENAI_BASE_URL", "").strip()
        or os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
    ):
        missing.append("OPENAI_ENDPOINT or OPENAI_CHAT_ENDPOINT or OPENAI_BASE_URL or AZURE_OPENAI_ENDPOINT")
    if not get_model_name(args):
        missing.append("OPEN_CHAT_MODEL or ED_TRIAGE_MODEL or OPENAI_MODEL")

    if missing:
        raise RuntimeError(
            "Agent LLM stages require API configuration. Missing: "
            + "; ".join(missing)
        )


def get_model_name(args: argparse.Namespace) -> str:
    return (
        args.llm_model
        or os.environ.get("OPEN_CHAT_MODEL")
        or os.environ.get("ED_TRIAGE_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("OPENAI_DEPLOYMENT")
        or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        or "gpt-5.2"
    )


def is_content_filter_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "content management policy" in text
        or "content_filter" in text
        or "filtered due to the prompt" in text
        or "response was filtered" in text
    )


def call_chat_text(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    response_format: dict[str, str] | None = None,
    max_retries: int = 6,
    throttle: "ChatThrottle | None" = None,
) -> str:
    if throttle is not None:
        return throttle.call(client, model, messages, response_format=response_format)

    wait_seconds = 2.0
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {"model": model, "messages": messages}
            if response_format:
                kwargs["response_format"] = response_format
            response = client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except BadRequestError as exc:
            if response_format and "response_format" in str(exc):
                response = client.chat.completions.create(model=model, messages=messages)
                return (response.choices[0].message.content or "").strip()
            if is_content_filter_error(exc):
                raise
            last_error = exc
        except Exception as exc:
            last_error = exc
        if attempt == max_retries - 1:
            break
        time.sleep(wait_seconds)
        wait_seconds *= 2
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_error}")


def is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "429" in text
        or "too_many_requests" in text
        or "too many requests" in text
        or "rate limit" in text
    )


class ChatThrottle:
    def __init__(
        self,
        *,
        request_interval_seconds: float,
        rate_limit_cooldown_seconds: float,
        max_retries: int,
    ) -> None:
        self.request_interval_seconds = request_interval_seconds
        self.rate_limit_cooldown_seconds = rate_limit_cooldown_seconds
        self.max_retries = max_retries
        self.last_request_started_at: float | None = None

    def wait_before_request(self) -> None:
        if self.request_interval_seconds <= 0:
            return
        if self.last_request_started_at is None:
            return
        elapsed = time.monotonic() - self.last_request_started_at
        remaining = self.request_interval_seconds - elapsed
        if remaining > 0:
            print(f"[Agent] LLM throttle sleeping {remaining:.1f}s", flush=True)
            time.sleep(remaining)

    def call(
        self,
        client: OpenAI,
        model: str,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, str] | None = None,
    ) -> str:
        wait_seconds = self.rate_limit_cooldown_seconds
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self.wait_before_request()
            self.last_request_started_at = time.monotonic()
            try:
                kwargs: dict[str, Any] = {"model": model, "messages": messages}
                if response_format:
                    kwargs["response_format"] = response_format
                response = client.chat.completions.create(**kwargs)
                return (response.choices[0].message.content or "").strip()
            except BadRequestError as exc:
                if response_format and "response_format" in str(exc):
                    response = client.chat.completions.create(model=model, messages=messages)
                    return (response.choices[0].message.content or "").strip()
                if is_content_filter_error(exc):
                    raise
                last_error = exc
            except Exception as exc:
                last_error = exc

            if attempt >= self.max_retries:
                break

            if last_error is not None and is_rate_limit_error(last_error):
                sleep_for = wait_seconds
                print(
                    f"[Agent] Rate limited on LLM request attempt {attempt}/{self.max_retries}; "
                    f"sleeping {sleep_for:.1f}s before retry",
                    flush=True,
                )
                time.sleep(sleep_for)
                wait_seconds *= 2
            else:
                sleep_for = min(2.0 * attempt, 10.0)
                print(
                    f"[Agent] LLM request failed on attempt {attempt}/{self.max_retries}: "
                    f"{type(last_error).__name__ if last_error else 'unknown'}; sleeping {sleep_for:.1f}s",
                    flush=True,
                )
                time.sleep(sleep_for)

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_error}")


def install_conversation_llm_throttle(conv_mod: Any, throttle: ChatThrottle) -> None:
    def throttled_call_llm(
        client,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        return throttle.call(
            client,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

    conv_mod.call_llm = throttled_call_llm


def install_irrelevant_initial_message_override(conv_mod: Any) -> None:
    original = conv_mod.build_chief_complaint_free_text_block

    def build_chief_complaint_free_text_block_with_override(
        client,
        model: str,
        cc_prompt: str,
        raw_row: pd.Series,
    ):
        block, category, free_text = original(client, model, cc_prompt, raw_row)
        override = clean(raw_row.get("Irrelevant Initial Message", ""))
        if not override:
            override = clean(raw_row.get("irrelevant_initial_message", ""))
        if not override:
            return block, category, free_text

        lines = block.splitlines()
        replaced = False
        for index, line in enumerate(lines):
            if line.startswith("P: "):
                lines[index] = f"P: {override}"
                replaced = True
                break
        if not replaced:
            lines.append(f"P: {override}")
        return "\n".join(lines), category, free_text

    conv_mod.build_chief_complaint_free_text_block = build_chief_complaint_free_text_block_with_override


def parse_json_payload(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def bool_from_text(text: str, positive_terms: list[str], negative_patterns: list[str] | None = None) -> int:
    lower = text.lower()
    for pattern in negative_patterns or []:
        if re.search(pattern, lower):
            return 0
    return int(any(term in lower for term in positive_terms))


def normalize_sex(value: str) -> int:
    text = clean(value).lower()
    if text in {"m", "male", "1"}:
        return 1
    if text in {"f", "female", "0"}:
        return 0
    return 0


def normalize_esi(value: str) -> int | None:
    match = re.search(r"[1-5]", clean(value))
    if not match:
        return None
    val = int(match.group(0))
    return 4 if val == 5 else val


def build_xcc_features(row: pd.Series) -> dict[str, Any]:
    chief = clean(row.get("Chief Complaint", ""))
    hpi = clean(row.get("HPI", ""))
    pmh = clean(row.get("Past Medical History", ""))
    text = " ".join([chief, hpi, pmh]).lower()

    return {
        "age": pd.to_numeric(row.get("Age", ""), errors="coerce"),
        "sex_at_birth": normalize_sex(row.get("Gender", "")),
        "hypertension": bool_from_text(pmh, ["hypertension", " htn", "htn", "high blood pressure"]),
        "diabetes": bool_from_text(pmh, ["diabetes", " dm", "dm2", "t2dm", "prediabetes"]),
        "cc_abdominal_pain": bool_from_text(text, ["abdominal pain", "abd pain", "belly pain", "stomach pain"]),
        "cc_chest_pain": bool_from_text(text, ["chest pain", "chest pressure", "chest tightness"]),
        "cc_dyspnea": bool_from_text(text, ["dyspnea", "shortness of breath", "difficulty breathing", "trouble breathing", "sob"]),
        "cc_dizziness_lightheadedness": bool_from_text(text, ["dizziness", "dizzy", "lightheaded", "lightheadedness", "vertigo"]),
        "cc_nausea_vomiting": bool_from_text(text, ["nausea", "nauseous", "vomiting", "vomit", "emesis"]),
        "cc_back_pain": bool_from_text(text, ["back pain", "neck pain"]),
        "cc_headache": bool_from_text(text, ["headache", "migraine"]),
        "cc_confusion_ams": bool_from_text(text, ["confusion", "confused", "altered mental", "ams"]),
        "cc_fever": bool_from_text(text, ["fever", "febrile", "chills", "rigors", "feverish"]),
    }


CEDIS_KEYWORD_MAP = {
    "cedis_005_palpitations_irregular_heart_beat": ["palpitations", "heart racing", "irregular"],
    "cedis_006_hypertension": ["hypertension", " htn", "high blood pressure"],
    "cedis_007_general_weakness": ["generalized weakness", "weakness", "fatigue", "malaise", "fatigued"],
    "cedis_054_tinnitus": ["tinnitus", "ringing in"],
    "cedis_103_sore_throat": ["sore throat"],
    "cedis_104_neck_swelling_pain": ["neck pain", "stiff neck", "neck stiffness"],
    "cedis_106_difficulty_swallowing_dysphagia": ["dysphagia", "difficulty swallowing", "trouble swallowing", "harder to swallow"],
    "cedis_151_epistaxis": ["epistaxis", "nose bleed", "nosebleed", "nose bleeding"],
    "cedis_152_nasal_congestion_hay_fever": ["nasal congestion", "congested", "stuffy", "runny nose", "hay fever"],
    "cedis_154_urti_complaints": ["uri", "upper respiratory", "influenza", "flu", "cough", "congested"],
    "cedis_252_anorexia": ["decreased appetite", "appetite", "not eating", "poor nutritional"],
    "cedis_253_constipation": ["constipation", "constipated"],
    "cedis_254_diarrhea": ["diarrhea"],
    "cedis_259_vomiting_blood": ["hematemesis", "vomited blood", "spit up blood", "throwing up blood"],
    "cedis_260_blood_in_stool_melena": ["melena", "black stool", "dark orange", "blood in stool", "bloody stool"],
    "cedis_261_jaundice": ["jaundice", "yellow eyes", "yellowing"],
    "cedis_301_flank_pain": ["flank pain"],
    "cedis_307_uti_complaints": ["dysuria", "urinary frequency", "urinary"],
    "cedis_308_oliguria": ["diminished urine", "urine output was diminished", "oliguria"],
    "cedis_403_vertigo": ["vertigo"],
    "cedis_405_seizure": ["seizure"],
    "cedis_406_gait_disturbance_ataxia": ["ataxia", "difficulty walking", "dizziness with ambulation"],
    "cedis_408_tremor": ["tremor"],
    "cedis_409_extremity_weakness_symptoms_of_cva": ["focal weakness", "extremity weakness"],
    "cedis_410_sensory_loss_paresthesia": ["paresthesia", "parasthesia", "tingling", "numbness", "sensory loss"],
    "cedis_451_menstrual_problems": ["menstrual", "period", "menometrorrhagia"],
    "cedis_455_vaginal_bleed": ["vaginal bleed", "heavy period", "pad every"],
    "cedis_504_visual_disturbance": ["visual symptoms", "blurry vision", "vision changes", "flashing lights"],
    "cedis_507_photophobia": ["photophobia"],
    "cedis_508_diplopia": ["diplopia", "double vision"],
    "cedis_653_cough_congestion": ["cough", "congestion"],
    "cedis_655_hemoptysis": ["hemoptysis"],
    "cedis_659_wheezing_no_other_complaints": ["wheezing", "wheeze"],
    "cedis_716_spontaneous_bruising": ["bruising", "bruises", "bruisability", "easy bruising"],
    "cedis_864_pallor_anemia": ["anemia", "anaemia", "pallor"],
}


def generic_feature_match(feature_name: str, text: str) -> bool:
    suffix = re.sub(r"^cedis_\d+_", "", feature_name)
    phrase = suffix.replace("_", " ")
    phrase = re.sub(r"\b(non|and|or|other|complaints|symptoms|traumatic)\b", " ", phrase)
    phrase = re.sub(r"\s+", " ", phrase).strip()
    if len(phrase) >= 8 and phrase in text:
        return True
    tokens = [tok for tok in phrase.split() if len(tok) >= 5]
    if len(tokens) >= 2 and all(tok in text for tok in tokens[:2]):
        return True
    return False


def build_cedis_features(row: pd.Series, stage2_features: list[str]) -> dict[str, int]:
    text = " ".join(
        clean(row.get(col, ""))
        for col in ["Chief Complaint", "HPI", "Past Medical History", "Past Surgical History"]
    ).lower()
    features: dict[str, int] = {}
    for feature in stage2_features:
        terms = CEDIS_KEYWORD_MAP.get(feature, [])
        features[feature] = int(
            any(term in text for term in terms)
            or generic_feature_match(feature, text)
        )
    return features


def load_stage2_features(phase8_root: Path) -> list[str]:
    bundle = joblib.load(phase8_root / "models" / BRANCH / "chatbot_tree.joblib")
    return list(bundle["feature_names"])


def patch_sklearn_compat(obj: Any) -> None:
    """
    The rPLT evaluation models were persisted with scikit-learn 1.7.x. The edtriage
    environment currently has 1.8.x, where SimpleImputer expects _fill_dtype.
    The persisted object has _fit_dtype, so patch the loaded in-memory object.
    """
    seen: set[int] = set()

    def visit(value: Any) -> None:
        obj_id = id(value)
        if obj_id in seen:
            return
        seen.add(obj_id)

        if isinstance(value, SimpleImputer) and not hasattr(value, "_fill_dtype"):
            if hasattr(value, "_fit_dtype"):
                value._fill_dtype = value._fit_dtype

        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        if isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        if hasattr(value, "steps"):
            for _, step in value.steps:
                visit(step)
        if hasattr(value, "transformers"):
            for _, transformer, _ in value.transformers:
                visit(transformer)
        if hasattr(value, "transformers_"):
            for _, transformer, _ in value.transformers_:
                visit(transformer)
        if hasattr(value, "__dict__"):
            for item in vars(value).values():
                visit(item)

    visit(obj)


def build_model_input(cases_csv: Path, phase8_root: Path, output_root: Path, debug_limit: int | None) -> pd.DataFrame:
    raw_df = pd.read_csv(cases_csv, dtype=str, low_memory=False).fillna("")
    if debug_limit is not None:
        raw_df = raw_df.iloc[:debug_limit].copy()

    stage2_features = load_stage2_features(phase8_root)
    rows: list[dict[str, Any]] = []
    for _, row in raw_df.iterrows():
        out: dict[str, Any] = {
            "subject_id": clean(row.get("Subject ID")),
            "hadm_id": clean(row.get("HADM ID")),
            "acuity": normalize_esi(row.get("ESI Level")),
            "acuity_new4": normalize_esi(row.get("ESI Level")),
        }
        out.update(build_xcc_features(row))
        out.update(build_cedis_features(row, stage2_features))
        rows.append(out)

    model_df = pd.DataFrame(rows)
    for col in XCC_COLS:
        if col not in model_df:
            model_df[col] = 0
    for col in stage2_features:
        if col not in model_df:
            model_df[col] = 0

    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / "model_input_for_tree_Agent.csv"
    model_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    raw_out = output_root / "rare_cases_raw_for_Agent.csv"
    raw_df.to_csv(raw_out, index=False, encoding="utf-8-sig")
    print(f"Saved Agent model input: {out_path}")
    print(f"Saved Agent raw case copy: {raw_out}")
    return model_df


def clip_and_round_esi(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 1, 4).astype(int)


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def safe_binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y_true.astype(int), y_score.astype(float)))


def safe_multiclass_auroc(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    try:
        y_bin = label_binarize(y_true, classes=VALID_CLASSES)
        return {
            "ovr_auroc_macro": float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")),
            "ovr_auroc_weighted": float(roc_auc_score(y_bin, y_proba, average="weighted", multi_class="ovr")),
        }
    except Exception:
        return {"ovr_auroc_macro": float("nan"), "ovr_auroc_weighted": float("nan")}


def build_corrected_probabilities_proximity(corrected_expected_esi: np.ndarray) -> pd.DataFrame:
    raw_scores = np.column_stack([-np.abs(corrected_expected_esi - k) for k in VALID_CLASSES])
    probs = softmax(raw_scores, axis=1)
    return pd.DataFrame(probs, columns=[f"corrA_prob_class_{k}" for k in VALID_CLASSES])


def build_corrected_probabilities_ordinal(corrected_expected_esi: np.ndarray) -> pd.DataFrame:
    z = corrected_expected_esi.astype(float)
    raw_scores = np.column_stack([-z, -np.abs(z - 2), -np.abs(z - 3), z])
    probs = softmax(raw_scores, axis=1)
    return pd.DataFrame(probs, columns=[f"corrB_prob_class_{k}" for k in VALID_CLASSES])


def run_predictions(model_df: pd.DataFrame, phase8_root: Path, output_root: Path) -> pd.DataFrame:
    out_dir = output_root / "validate_no_pain_race_Agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_pipe = joblib.load(phase8_root / "models" / BRANCH / "stage1_xcc_logistic.joblib")
    stage2_bundle = joblib.load(phase8_root / "models" / BRANCH / "chatbot_tree.joblib")
    patch_sklearn_compat(stage1_pipe)
    patch_sklearn_compat(stage2_bundle)
    stage2_tree = stage2_bundle["model"]
    stage2_features = list(stage2_bundle["feature_names"])

    df = model_df.copy()
    df["acuity_new4"] = pd.to_numeric(df["acuity_new4"], errors="coerce")
    df = df[df["acuity_new4"].notna()].copy()
    df["acuity_new4"] = df["acuity_new4"].astype(int)
    df = df[df["acuity_new4"].isin(VALID_CLASSES)].copy()

    Xcc = df[XCC_COLS].copy()
    baseline_proba_raw = stage1_pipe.predict_proba(Xcc)
    stage1_classes = stage1_pipe.named_steps["model"].classes_.astype(int)
    baseline_pred = stage1_pipe.predict(Xcc)

    baseline_prob_df = pd.DataFrame(
        baseline_proba_raw,
        columns=[f"baseline_prob_class_{k}" for k in stage1_classes],
        index=df.index,
    )
    for k in VALID_CLASSES:
        col = f"baseline_prob_class_{k}"
        if col not in baseline_prob_df:
            baseline_prob_df[col] = 0.0
    baseline_prob_df = baseline_prob_df[[f"baseline_prob_class_{k}" for k in VALID_CLASSES]]
    baseline_expected_esi = baseline_proba_raw @ stage1_classes.astype(float)

    Xu = df[stage2_features].copy().fillna(0)
    predicted_residual = stage2_tree.predict(Xu)
    corrected_expected_esi = baseline_expected_esi + predicted_residual
    corrected_pred = clip_and_round_esi(corrected_expected_esi)

    corr_a = build_corrected_probabilities_proximity(corrected_expected_esi)
    corr_b = build_corrected_probabilities_ordinal(corrected_expected_esi)

    pred_out = df[ID_COLS].copy()
    pred_out["y_true"] = df["acuity_new4"].values
    pred_out["baseline_pred"] = baseline_pred
    pred_out["baseline_expected_esi"] = baseline_expected_esi
    pred_out["predicted_residual"] = predicted_residual
    pred_out["corrected_expected_esi"] = corrected_expected_esi
    pred_out["corrected_pred"] = corrected_pred
    pred_out = pd.concat([pred_out.reset_index(drop=True), baseline_prob_df.reset_index(drop=True), corr_a, corr_b], axis=1)

    pred_path = out_dir / "case_predictions_Agent.csv"
    pred_out.to_csv(pred_path, index=False, encoding="utf-8-sig")

    y_true = df["acuity_new4"].values
    binary_rows = []
    for k in VALID_CLASSES:
        y_bin = (y_true == k).astype(int)
        binary_rows.extend(
            [
                {"model": "baseline", "score_version": "baseline_prob", "class": k, "auroc": safe_binary_auroc(y_bin, baseline_prob_df[f"baseline_prob_class_{k}"].values)},
                {"model": "correction", "score_version": "proximity_abs", "class": k, "auroc": safe_binary_auroc(y_bin, corr_a[f"corrA_prob_class_{k}"].values)},
                {"model": "correction", "score_version": "ordinal_edge_aware", "class": k, "auroc": safe_binary_auroc(y_bin, corr_b[f"corrB_prob_class_{k}"].values)},
            ]
        )
    pd.DataFrame(binary_rows).to_csv(out_dir / "binary_auc_Agent.csv", index=False, encoding="utf-8-sig")

    multi = [
        {"model": "baseline", "score_version": "baseline_prob", **safe_multiclass_auroc(y_true, baseline_prob_df[[f"baseline_prob_class_{k}" for k in VALID_CLASSES]].values)},
        {"model": "correction", "score_version": "proximity_abs", **safe_multiclass_auroc(y_true, corr_a[[f"corrA_prob_class_{k}" for k in VALID_CLASSES]].values)},
        {"model": "correction", "score_version": "ordinal_edge_aware", **safe_multiclass_auroc(y_true, corr_b[[f"corrB_prob_class_{k}" for k in VALID_CLASSES]].values)},
    ]
    pd.DataFrame(multi).to_csv(out_dir / "multiclass_auc_Agent.csv", index=False, encoding="utf-8-sig")

    summary = {
        "branch": BRANCH,
        "model_input_csv": str(output_root / "model_input_for_tree_Agent.csv"),
        "stage1_model_file": str(phase8_root / "models" / BRANCH / "stage1_xcc_logistic.joblib"),
        "stage2_model_file": str(phase8_root / "models" / BRANCH / "chatbot_tree.joblib"),
        "n_rows": int(len(pred_out)),
        "predictions_csv": str(pred_path),
        "note": "Rare-case Agent run uses no_pain_race Xcc and does not include race or pain in prediction features.",
    }
    (out_dir / "validation_summary_Agent.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Agent predictions: {pred_path}")
    return pred_out


def candidate_suggestions(predicted_esi: int | None) -> list[str]:
    if predicted_esi is None:
        return []
    return ESI_TO_CANDIDATE_SUGGESTIONS.get(int(predicted_esi), [])


def fallback_pick(predicted_esi: int | None, candidates: list[str]) -> tuple[str, str]:
    if not candidates:
        return "", "No candidate suggestion category available."
    return candidates[0], f"Used conservative fallback rule for predicted ESI {predicted_esi}."


def gpt_pick_suggestion(
    client: OpenAI | None,
    model: str,
    predicted_esi: int | None,
    candidates: list[str],
    case_context: str,
    throttle: ChatThrottle | None,
) -> tuple[str, str, str]:
    if not candidates:
        return "", "No candidate suggestion category available.", "no_candidate"
    if client is None:
        suggestion, rationale = fallback_pick(predicted_esi, candidates)
        return suggestion, rationale, "fallback_rule_no_client"

    system = (
        "You are helping select exactly one patient-facing triage suggestion category. "
        "Choose one final category from the provided candidate list only. Return ONLY valid JSON "
        'with keys "final_patient_facing_suggestion" and "rationale".'
    )
    user = (
        f"Predicted ESI: {predicted_esi}\n"
        f"Candidate patient-facing suggestion categories:\n{json.dumps(candidates)}\n\n"
        f"Available structured case context:\n{case_context}\n"
    )
    try:
        payload = parse_json_payload(
            call_chat_text(
                client,
                model,
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                throttle=throttle,
            )
        )
        final = clean(payload.get("final_patient_facing_suggestion"))
        rationale = clean(payload.get("rationale")) or "GPT selected one final suggestion from the candidate categories."
        if final in candidates:
            return final, rationale, "gpt_all"
    except Exception as exc:
        suggestion, rationale = fallback_pick(predicted_esi, candidates)
        return suggestion, f"GPT failed ({type(exc).__name__}: {exc}). {rationale}", "fallback_rule_after_gpt_error"
    suggestion, rationale = fallback_pick(predicted_esi, candidates)
    return suggestion, f"GPT returned an invalid category. {rationale}", "fallback_rule_invalid_gpt_output"


def run_patient_suggestions(
    pred_df: pd.DataFrame,
    model_df: pd.DataFrame,
    output_root: Path,
    client: OpenAI | None,
    model: str,
    throttle: ChatThrottle | None,
) -> pd.DataFrame:
    out_dir = output_root / "patient_suggestion_Agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    context_df = model_df.set_index(ID_COLS)
    rows = []
    for idx, row in pred_df.iterrows():
        predicted_esi = int(row["corrected_pred"]) if pd.notna(row.get("corrected_pred")) else None
        candidates = candidate_suggestions(predicted_esi)
        key = (clean(row["subject_id"]), clean(row["hadm_id"]))
        print(
            f"[Suggestion {idx + 1}/{len(pred_df)}] subject_id={key[0]} hadm_id={key[1]} predicted_esi={predicted_esi}",
            flush=True,
        )
        context = ""
        if key in context_df.index:
            context_row = context_df.loc[key]
            positives = [c for c in context_row.index if str(c).startswith("cedis_") and pd.to_numeric(context_row[c], errors="coerce") > 0]
            context = " | ".join([
                f"baseline_pred={clean(row.get('baseline_pred'))}",
                f"corrected_expected_esi={clean(row.get('corrected_expected_esi'))}",
                "positive_Xu=" + ", ".join(positives[:20]),
            ])
        final, rationale, source = gpt_pick_suggestion(client, model, predicted_esi, candidates, context, throttle)
        print(
            f"[Suggestion {idx + 1}/{len(pred_df)}] selected={final} source={source}",
            flush=True,
        )
        rows.append(
            {
                "subject_id": clean(row["subject_id"]),
                "hadm_id": clean(row["hadm_id"]),
                "predicted_esi": predicted_esi,
                "candidate_suggestion_categories": json.dumps(candidates, ensure_ascii=False),
                "final_patient_facing_suggestion": final,
                "suggestion_rationale": rationale,
                "decision_source": source,
                "prediction_source_col": "corrected_pred",
                "y_true": clean(row.get("y_true")),
            }
        )
    out_df = pd.DataFrame(rows)
    out_path = out_dir / "patient_suggestions_Agent.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    summary = {
        "input_predictions_csv": str(output_root / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv"),
        "output_csv": str(out_path),
        "n_rows": int(len(out_df)),
        "mode": "gpt_all_with_fallback",
        "branch": BRANCH,
    }
    (out_dir / "patient_suggestions_Agent.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Agent patient suggestions: {out_path}")
    return out_df


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def completed_case_keys(df: pd.DataFrame) -> set[tuple[str, str]]:
    if df.empty or any(col not in df.columns for col in ID_COLS):
        return set()
    return {
        (clean(row["subject_id"]), clean(row["hadm_id"]))
        for _, row in df.iterrows()
        if clean(row["subject_id"]) and clean(row["hadm_id"])
    }


def append_or_replace_case_row(path: Path, row: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype=str, low_memory=False).fillna("")
    else:
        df = pd.DataFrame(columns=columns)

    key = (clean(row["subject_id"]), clean(row["hadm_id"]))
    if not df.empty and all(col in df.columns for col in ID_COLS):
        keep_mask = ~(
            (df["subject_id"].map(clean) == key[0])
            & (df["hadm_id"].map(clean) == key[1])
        )
        df = df.loc[keep_mask].copy()

    df = pd.concat([df, pd.DataFrame([row], columns=columns)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    return df


def run_conversation_outputs(
    *,
    phase8_root: Path,
    cases_csv: Path,
    model_df: pd.DataFrame,
    suggestions_df: pd.DataFrame,
    output_root: Path,
    client: OpenAI,
    model: str,
    throttle: ChatThrottle,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    conv_mod = load_module(phase8_root / "conversation" / "build_conversation_log.py", "phase8_agent_conversation")
    install_conversation_llm_throttle(conv_mod, throttle)
    install_irrelevant_initial_message_override(conv_mod)
    prompts = phase8_root / "prompts"
    tree_json = conv_mod.load_json(phase8_root / "merge_llm_nlp" / "output_chatbot_correction_tree_v2" / "chatbot_tree_structure.json")
    cc_prompt = conv_mod.load_prompt(prompts / "chief_complaint_normalization_prompt.md")
    grounding_prompt = conv_mod.load_prompt(prompts / "question_answering_grounding_prompt.md")
    additional_q_prompt = conv_mod.load_prompt(prompts / "llm_additional_questions_prompt.md")
    rewrite_q_prompt = conv_mod.load_prompt(prompts / "patient_friendly_question_rewrite_prompt.md")

    out_dir = output_root / "conversation_Agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    non_conv_path = out_dir / "non_conversation_xcc_Agent.csv"
    conv_path = out_dir / "conversation_log_Agent.csv"
    non_conv_cols = ["subject_id", "hadm_id", "non_conversation_text"]
    conv_cols = ["subject_id", "hadm_id", "triage_chat"]

    raw_df = conv_mod.normalize_raw_case_columns(conv_mod.load_csv(cases_csv))
    structured_df = model_df.copy()
    for col in ID_COLS:
        structured_df[col] = structured_df[col].map(clean)
        raw_df[col] = raw_df[col].map(clean)
    merged_df = structured_df.merge(raw_df, on=ID_COLS, how="left")

    if not suggestions_df.empty and all(col in suggestions_df.columns for col in ID_COLS):
        expected_keys = [
            (clean(row["subject_id"]), clean(row["hadm_id"]))
            for _, row in suggestions_df.iterrows()
        ]
        expected_key_set = set(expected_keys)
        merged_df = merged_df[
            merged_df.apply(lambda row: (clean(row["subject_id"]), clean(row["hadm_id"])) in expected_key_set, axis=1)
        ].copy()

    non_conv_df = pd.read_csv(non_conv_path, dtype=str, low_memory=False).fillna("") if non_conv_path.exists() else pd.DataFrame(columns=non_conv_cols)
    conv_df = pd.read_csv(conv_path, dtype=str, low_memory=False).fillna("") if conv_path.exists() else pd.DataFrame(columns=conv_cols)
    non_conv_done = completed_case_keys(non_conv_df)
    conv_done = completed_case_keys(conv_df)

    for case_pos, (_, row) in enumerate(merged_df.iterrows(), start=1):
        key = (clean(row["subject_id"]), clean(row["hadm_id"]))
        total = len(merged_df)

        if key not in non_conv_done:
            print(f"[Conversation {case_pos}/{total}] non-conversation subject_id={key[0]} hadm_id={key[1]}", flush=True)
            non_conv_text = conv_mod.build_non_conversation_text(
                client=client,
                model=model,
                grounding_prompt=grounding_prompt,
                structured_row=row,
                raw_row=row,
            )
            non_conv_df = append_or_replace_case_row(
                non_conv_path,
                {"subject_id": key[0], "hadm_id": key[1], "non_conversation_text": non_conv_text},
                non_conv_cols,
            )
            non_conv_done = completed_case_keys(non_conv_df)
        else:
            print(f"[Conversation {case_pos}/{total}] resume: non-conversation exists subject_id={key[0]} hadm_id={key[1]}", flush=True)

        if key not in conv_done:
            print(f"[Conversation {case_pos}/{total}] conversation subject_id={key[0]} hadm_id={key[1]}", flush=True)
            triage_chat = conv_mod.build_conversation_text(
                client=client,
                model=model,
                cc_prompt=cc_prompt,
                grounding_prompt=grounding_prompt,
                additional_q_prompt=additional_q_prompt,
                rewrite_q_prompt=rewrite_q_prompt,
                tree_json=tree_json,
                structured_row=row,
                raw_row=row,
            )
            conv_df = append_or_replace_case_row(
                conv_path,
                {"subject_id": key[0], "hadm_id": key[1], "triage_chat": triage_chat},
                conv_cols,
            )
            conv_done = completed_case_keys(conv_df)
        else:
            print(f"[Conversation {case_pos}/{total}] resume: conversation exists subject_id={key[0]} hadm_id={key[1]}", flush=True)

    non_conv_df = pd.read_csv(non_conv_path, dtype=str, low_memory=False).fillna("")
    conv_df = pd.read_csv(conv_path, dtype=str, low_memory=False).fillna("")
    print(f"Saved Agent non-conversation text: {non_conv_path}")
    print(f"Saved Agent conversation log: {conv_path}")
    return non_conv_df, conv_df


def build_sbar_payload(prediction_row: pd.Series, non_conv_row: pd.Series, conv_row: pd.Series) -> dict[str, Any]:
    return {
        "subject_id": clean(prediction_row["subject_id"]),
        "hadm_id": clean(prediction_row["hadm_id"]),
        "predicted_esi": clean(prediction_row.get("predicted_esi")),
        "candidate_suggestion_categories": clean(prediction_row.get("candidate_suggestion_categories")),
        "final_patient_facing_suggestion": clean(prediction_row.get("final_patient_facing_suggestion")),
        "decision_source": clean(prediction_row.get("decision_source")),
        "non_conversation_text": clean(non_conv_row.get("non_conversation_text")),
        "triage_chat": clean(conv_row.get("triage_chat")),
        "data_access_note": (
            "This payload is intentionally limited to information collected through the triage workflow. "
            "Only use the non-conversation structured overview, triage chat, predicted ESI, "
            "and final patient-facing suggestion."
        ),
    }


def fallback_sbar_response(payload: dict[str, Any]) -> dict[str, str]:
    concern = "the collected triage concern"
    triage_chat = clean(payload.get("triage_chat"))
    if triage_chat:
        match = re.search(r"P:\s*(.+)", triage_chat)
        if match:
            concern = match.group(1).strip().rstrip(".")
    predicted_esi = clean(payload.get("predicted_esi")) or "not provided"
    suggestion = clean(payload.get("final_patient_facing_suggestion")) or "clinical evaluation"
    situation = f"The patient presents through the triage workflow with {concern}."
    background = "Available triage information is limited to the structured overview and collected triage responses."
    assessment = f"Triage-level assessment indicates a high-acuity concern with predicted ESI {predicted_esi}."
    recommendation = f"The clinician-facing recommendation is aligned with: {suggestion}."
    return {
        "situation": situation,
        "background": background,
        "assessment": assessment,
        "recommendation": recommendation,
        "sbar_summary": (
            f"Situation: {situation} "
            f"Background: {background} "
            f"Assessment: {assessment} "
            f"Recommendation: {recommendation}"
        ),
    }


def call_sbar_response(
    *,
    client: OpenAI,
    model: str,
    prompt: str,
    payload: dict[str, Any],
    throttle: ChatThrottle | None,
) -> dict[str, str]:
    for sanitize in [False, True]:
        request_prompt = sanitize_sbar_prompt(prompt) if sanitize else prompt
        request_payload = sanitize_sbar_payload(payload) if sanitize else payload
        messages = [
            {"role": "system", "content": request_prompt},
            {"role": "user", "content": "Generate the clinician-facing SBAR summary for this case.\n\nCase payload:\n" + json.dumps(request_payload, ensure_ascii=False, indent=2)},
        ]
        try:
            text = call_chat_text(client, model, messages, response_format={"type": "json_object"}, throttle=throttle)
            response = parse_json_payload(text)
            for field in ["situation", "background", "assessment", "recommendation", "sbar_summary"]:
                response.setdefault(field, "")
            return {field: clean(response.get(field)) for field in ["situation", "background", "assessment", "recommendation", "sbar_summary"]}
        except BadRequestError as exc:
            if is_content_filter_error(exc):
                patient_id = f"{clean(payload.get('subject_id'))}_{clean(payload.get('hadm_id'))}"
                if not sanitize:
                    print(
                        f"[SBAR] Azure content filter for {patient_id}; retrying with generalized clinical text",
                        flush=True,
                    )
                    continue
                print(
                    f"[SBAR] Azure content filter persisted for {patient_id}; using conservative SBAR fallback",
                    flush=True,
                )
                return fallback_sbar_response(payload)
            raise
    return fallback_sbar_response(payload)


def run_sbar_outputs(
    *,
    phase8_root: Path,
    suggestions_df: pd.DataFrame,
    non_conv_df: pd.DataFrame,
    conv_df: pd.DataFrame,
    output_root: Path,
    client: OpenAI,
    model: str,
    throttle: ChatThrottle | None,
) -> pd.DataFrame:
    prompt = (phase8_root / "prompts" / "sbar_summary_prompt_v2.md").read_text(encoding="utf-8")
    out_dir = output_root / "sbar_Agent"
    json_dir = out_dir / "json_Agent"
    json_dir.mkdir(parents=True, exist_ok=True)
    non_conv_idx = non_conv_df.set_index(ID_COLS)
    conv_idx = conv_df.set_index(ID_COLS)
    rows = []
    for idx, row in suggestions_df.iterrows():
        key = (clean(row["subject_id"]), clean(row["hadm_id"]))
        payload = build_sbar_payload(row, non_conv_idx.loc[key], conv_idx.loc[key])
        json_path = json_dir / f"enc_{payload['subject_id']}_{payload['hadm_id']}_Agent.json"
        if json_path.exists():
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            response = saved.get("response", {})
            print(f"[SBAR {idx + 1}/{len(suggestions_df)}] resume: JSON exists {json_path}", flush=True)
        else:
            response = call_sbar_response(
                client=client,
                model=model,
                prompt=prompt,
                payload=payload,
                throttle=throttle,
            )
            json_path.write_text(
                json.dumps(
                    {
                        "subject_id": payload["subject_id"],
                        "hadm_id": payload["hadm_id"],
                        "model": model,
                        "branch": BRANCH,
                        "case_payload": payload,
                        "response": response,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[SBAR {idx + 1}/{len(suggestions_df)}] Wrote {json_path}", flush=True)
        rows.append(
            {
                "subject_id": payload["subject_id"],
                "hadm_id": payload["hadm_id"],
                "predicted_esi": payload["predicted_esi"],
                "candidate_suggestion_categories": payload["candidate_suggestion_categories"],
                "final_patient_facing_suggestion": payload["final_patient_facing_suggestion"],
                "decision_source": payload["decision_source"],
                "situation": response.get("situation", ""),
                "background": response.get("background", ""),
                "assessment": response.get("assessment", ""),
                "recommendation": response.get("recommendation", ""),
                "sbar_summary": response.get("sbar_summary", ""),
            }
        )
    out_df = pd.DataFrame(rows)
    out_path = out_dir / "phase8v2_sbar_summaries_Agent.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Saved Agent SBAR CSV: {out_path}")
    return out_df


def build_final_case_table(
    suggestions_df: pd.DataFrame,
    conv_df: pd.DataFrame,
    sbar_df: pd.DataFrame,
    output_root: Path,
) -> pd.DataFrame:
    conv_idx = conv_df.set_index(ID_COLS)
    sbar_idx = sbar_df.set_index(ID_COLS)
    rows = []
    for _, row in suggestions_df.iterrows():
        key = (clean(row["subject_id"]), clean(row["hadm_id"]))
        rows.append(
            {
                "Patient ID": f"{key[0]}_{key[1]}",
                "Triage level ESI level": clean(row.get("predicted_esi")),
                "Main Diagnosis": "",
                "Differential diagnosis": "",
                "Predicted patient facing suggestion": clean(row.get("final_patient_facing_suggestion")),
                "Conversation log": clean(conv_idx.loc[key].get("triage_chat")),
                "AI generated summary": clean(sbar_idx.loc[key].get("sbar_summary")),
            }
        )
    out_df = pd.DataFrame(rows)
    out_dir = output_root / "final_tables_Agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "final_case_table_Agent.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Saved Agent final case table: {out_path}")
    return out_df


def parse_key_value_output(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip().lower()] = value.strip()
    return out


SAFETY_SENSITIVE_PATTERN = re.compile(
    r"(?i)\b("
    r"suicid\w*|self[-\s]?harm|kill(?:ing)?\s+(?:myself|himself|herself|themselves|oneself)|"
    r"end(?:ing)?\s+(?:my|his|her|their)\s+life|overdose|hanging|hang\s+(?:myself|himself|herself|themselves)|"
    r"cut(?:ting)?\s+(?:myself|himself|herself|themselves|wrist|wrists)|noose|gun|firearm"
    r")\b"
)


def sanitize_safety_sensitive_text(text: str) -> str:
    text = clean(text)
    if not text:
        return ""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    sanitized_parts = []
    replaced = False
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        if SAFETY_SENSITIVE_PATTERN.search(stripped):
            sanitized_parts.append(
                "The case includes a behavioral health safety concern requiring urgent clinical evaluation."
            )
            replaced = True
        else:
            sanitized_parts.append(stripped)
    sanitized = " ".join(sanitized_parts)
    if replaced:
        sanitized += " Specific safety-sensitive details were generalized before diagnosis generation."
    return sanitized


def sanitize_sbar_prompt(prompt: str) -> str:
    return (
        prompt.replace(
            "- Do NOT use patient gendered pronouns such as `he`, `she`, `his`, or `her`.\n",
            "- Use neutral references such as `the patient` instead of personal pronouns.\n",
        )
        .replace(
            "- this may include age, sex/gender, hypertension, diabetes, symptom duration, severity, and a small number of important complaint-relevant negatives if they were actually collected\n",
            "- this may include age, demographic context, hypertension, diabetes, symptom duration, severity, and a small number of important complaint-relevant negatives if they were actually collected\n",
        )
    )


def sanitize_sbar_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(payload)
    for key in ["non_conversation_text", "triage_chat", "final_patient_facing_suggestion"]:
        sanitized[key] = sanitize_safety_sensitive_text(clean(sanitized.get(key)))
    sanitized["data_access_note"] = (
        "This payload has been generalized after an Azure content-filter retry. "
        "Use only the provided triage workflow information, predicted ESI, "
        "and final patient-facing suggestion."
    )
    return sanitized


def build_diagnosis_common(row: pd.Series, *, sanitize: bool = False) -> str:
    conversation_log = clean(row.get("Conversation log"))
    summary = clean(row.get("AI generated summary"))
    if sanitize:
        conversation_log = sanitize_safety_sensitive_text(conversation_log)
        summary = sanitize_safety_sensitive_text(summary)
    return (
        f"Patient ID: {clean(row['Patient ID'])}\n"
        f"Triage level ESI level: {clean(row.get('Triage level ESI level'))}\n"
        f"Predicted patient facing suggestion: {clean(row.get('Predicted patient facing suggestion'))}\n\n"
        f"Conversation log:\n{conversation_log}\n\n"
        f"AI generated summary:\n{summary}\n\n"
    )


def fallback_diagnosis(expected_key: str, row: pd.Series) -> str:
    suggestion = clean(row.get("Predicted patient facing suggestion"))
    esi = clean(row.get("Triage level ESI level"))
    if expected_key == "main_diagnosis":
        return "Behavioral health safety concern requiring urgent clinical evaluation"
    details = ["behavioral health safety concern"]
    if esi:
        details.append(f"high-acuity triage context with ESI {esi}")
    if suggestion:
        details.append(f"patient-facing recommendation: {suggestion}")
    return "; ".join(details)


def call_diagnosis_text(
    *,
    client: OpenAI,
    model: str,
    prompt: str,
    row: pd.Series,
    instruction: str,
    expected_key: str,
    throttle: ChatThrottle | None,
) -> str:
    for sanitize in [False, True]:
        try:
            raw = call_chat_text(
                client,
                model,
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": build_diagnosis_common(row, sanitize=sanitize) + instruction},
                ],
                throttle=throttle,
            )
            parsed = parse_key_value_output(raw).get(expected_key, "").strip()
            if parsed:
                return parsed
        except BadRequestError as exc:
            if is_content_filter_error(exc):
                if not sanitize:
                    patient_id = clean(row.get("Patient ID"))
                    print(
                        f"[Diagnosis] Azure content filter for {patient_id}; retrying with generalized clinical text",
                        flush=True,
                    )
                    continue
                patient_id = clean(row.get("Patient ID"))
                print(
                    f"[Diagnosis] Azure content filter persisted for {patient_id}; using conservative diagnosis fallback",
                    flush=True,
                )
                return fallback_diagnosis(expected_key, row)
            raise
    return fallback_diagnosis(expected_key, row)


def run_diagnosis_outputs(
    *,
    phase8_root: Path,
    final_table_df: pd.DataFrame,
    output_root: Path,
    client: OpenAI,
    model: str,
    throttle: ChatThrottle | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    main_prompt = (phase8_root / "prompts" / "main_diagnosis_prompt.md").read_text(encoding="utf-8")
    diff_prompt = (phase8_root / "prompts" / "differential_diagnosis_prompt.md").read_text(encoding="utf-8")
    rows = []
    review_rows = []
    for idx, row in final_table_df.iterrows():
        patient_id = clean(row["Patient ID"])
        subject_id, hadm_id = patient_id.split("_", 1)
        main_dx = call_diagnosis_text(
            client=client,
            model=model,
            prompt=main_prompt,
            row=row,
            instruction="Generate the main diagnosis exactly in the required output format.",
            expected_key="main_diagnosis",
            throttle=throttle,
        )
        diff_dx = call_diagnosis_text(
            client=client,
            model=model,
            prompt=diff_prompt,
            row=row,
            instruction="Generate the differential diagnosis exactly in the required output format.",
            expected_key="differential_diagnosis",
            throttle=throttle,
        )
        rows.append(
            {
                "Patient ID": patient_id,
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "Main Diagnosis": main_dx,
                "Differential diagnosis": diff_dx,
            }
        )
        review_row = row.to_dict()
        review_row["Main Diagnosis"] = main_dx
        review_row["Differential diagnosis"] = diff_dx
        review_rows.append(review_row)
        print(f"[Diagnosis {idx + 1}/{len(final_table_df)}] {patient_id}")

    diagnosis_df = pd.DataFrame(rows)
    review_df = pd.DataFrame(review_rows)
    out_dir = output_root / "diagnosis_Agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnosis_path = out_dir / "case_diagnoses_Agent.csv"
    review_path = out_dir / "final_case_table_for_review_Agent.csv"
    diagnosis_df.to_csv(diagnosis_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    review_df.to_csv(review_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Saved Agent diagnoses: {diagnosis_path}")
    print(f"Saved Agent review table: {review_path}")
    return diagnosis_df, review_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the phase8_V2 no_pain_race Agent pipeline on rare cases."
    )
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--phase8-root", type=Path, default=DEFAULT_RPLT_ARTIFACT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--debug-limit",
        type=int,
        default=None,
        help="Debug only: run the first N rare cases. Do not use for production outputs.",
    )
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--stop-after",
        choices=["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"],
        default="diagnosis",
        help="Stop after a named stage. prepare/predict can run without OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--suggestion-fallback-only",
        action="store_true",
        help="Do not call GPT for patient suggestion disambiguation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete existing stage outputs under --output-root and continue from the first missing stage.",
    )
    parser.add_argument(
        "--llm-request-interval-seconds",
        type=float,
        default=8.0,
        help="Minimum spacing between LLM requests in Agent stages.",
    )
    parser.add_argument(
        "--rate-limit-cooldown-seconds",
        type=float,
        default=90.0,
        help="Initial sleep duration after a 429/too_many_requests response; doubles on repeated 429s.",
    )
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=8,
        help="Maximum attempts for each LLM request.",
    )
    return parser.parse_args()


def should_stop(args: argparse.Namespace, stage: str) -> bool:
    order = ["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"]
    return order.index(stage) >= order.index(args.stop_after)


def load_resume_csv(path: Path, description: str) -> pd.DataFrame:
    print(f"[Agent] Resume: loading existing {description}: {path}", flush=True)
    return pd.read_csv(path, dtype=str, low_memory=False).fillna("")


def resume_csv_is_complete(path: Path, expected_rows: int | None = None) -> bool:
    if not path.exists():
        return False
    if expected_rows is None:
        return True
    try:
        return len(pd.read_csv(path, usecols=[0], low_memory=False)) == expected_rows
    except Exception:
        return False


def main() -> int:
    args = parse_args()
    if args.limit is not None:
        raise RuntimeError("--limit is deprecated for this pipeline. Use --debug-limit only for explicit debug runs.")
    validate_llm_environment(args)
    if not args.cases_csv.exists():
        raise RuntimeError(f"Rare cases CSV not found: {args.cases_csv}")
    if not (args.phase8_root / "models" / BRANCH).exists():
        raise RuntimeError(f"no_pain_race model directory not found under {args.phase8_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    print("[Agent] Stage 1/6: preparing rare-case no_pain_race model input", flush=True)
    model_input_path = args.output_root / "model_input_for_tree_Agent.csv"
    if args.resume and resume_csv_is_complete(model_input_path):
        model_df = load_resume_csv(model_input_path, "model input")
        if args.debug_limit is not None:
            model_df = model_df.head(args.debug_limit).copy()
    else:
        model_df = build_model_input(args.cases_csv, args.phase8_root, args.output_root, args.debug_limit)
    if should_stop(args, "prepare"):
        return 0

    print("[Agent] Stage 2/6: running no_pain_race Stage 1 + correction tree predictions", flush=True)
    predictions_path = args.output_root / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv"
    if args.resume and resume_csv_is_complete(predictions_path, len(model_df)):
        pred_df = load_resume_csv(predictions_path, "predictions")
    else:
        pred_df = run_predictions(model_df, args.phase8_root, args.output_root)
    if should_stop(args, "predict"):
        return 0

    model = get_model_name(args)
    throttle = ChatThrottle(
        request_interval_seconds=max(0.0, args.llm_request_interval_seconds),
        rate_limit_cooldown_seconds=max(1.0, args.rate_limit_cooldown_seconds),
        max_retries=max(1, args.llm_max_retries),
    )
    print("[Agent] Stage 3/6: generating patient-facing suggestions", flush=True)
    suggestions_path = args.output_root / "patient_suggestion_Agent" / "patient_suggestions_Agent.csv"
    suggestion_client = None
    if args.resume and resume_csv_is_complete(suggestions_path, len(pred_df)):
        suggestions_df = load_resume_csv(suggestions_path, "patient suggestions")
    else:
        suggestion_client = None if args.suggestion_fallback_only else build_client()
        suggestions_df = run_patient_suggestions(pred_df, model_df, args.output_root, suggestion_client, model, throttle)
    if should_stop(args, "suggest"):
        return 0

    client = suggestion_client or build_client()
    print("[Agent] Stage 4/6: generating triage conversation logs", flush=True)
    non_conv_path = args.output_root / "conversation_Agent" / "non_conversation_xcc_Agent.csv"
    conv_path = args.output_root / "conversation_Agent" / "conversation_log_Agent.csv"
    if (
        args.resume
        and resume_csv_is_complete(non_conv_path, len(suggestions_df))
        and resume_csv_is_complete(conv_path, len(suggestions_df))
    ):
        non_conv_df = load_resume_csv(non_conv_path, "non-conversation text")
        conv_df = load_resume_csv(conv_path, "conversation log")
    else:
        non_conv_df, conv_df = run_conversation_outputs(
            phase8_root=args.phase8_root,
            cases_csv=args.cases_csv,
            model_df=model_df,
            suggestions_df=suggestions_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )
    if should_stop(args, "conversation"):
        return 0

    print("[Agent] Stage 5/6: generating SBAR summaries", flush=True)
    sbar_path = args.output_root / "sbar_Agent" / "phase8v2_sbar_summaries_Agent.csv"
    if args.resume and resume_csv_is_complete(sbar_path, len(suggestions_df)):
        sbar_df = load_resume_csv(sbar_path, "SBAR summaries")
    else:
        sbar_df = run_sbar_outputs(
            phase8_root=args.phase8_root,
            suggestions_df=suggestions_df,
            non_conv_df=non_conv_df,
            conv_df=conv_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )
    final_table_path = args.output_root / "final_tables_Agent" / "final_case_table_Agent.csv"
    if args.resume and resume_csv_is_complete(final_table_path, len(suggestions_df)):
        final_table_df = load_resume_csv(final_table_path, "final case table")
    else:
        final_table_df = build_final_case_table(suggestions_df, conv_df, sbar_df, args.output_root)
    if should_stop(args, "sbar"):
        return 0

    print("[Agent] Stage 6/6: generating main and differential diagnoses", flush=True)
    review_path = args.output_root / "diagnosis_Agent" / "final_case_table_for_review_Agent.csv"
    if args.resume and resume_csv_is_complete(review_path, len(final_table_df)):
        load_resume_csv(review_path, "diagnosis review table")
    else:
        run_diagnosis_outputs(
            phase8_root=args.phase8_root,
            final_table_df=final_table_df,
            output_root=args.output_root,
            client=client,
            model=model,
            throttle=throttle,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("[Agent] FATAL ERROR", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
