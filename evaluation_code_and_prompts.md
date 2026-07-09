# Evaluation Code and Prompts

This single file collects the code and prompt templates used for the evaluation aspects of the SAFE-Triage manuscript: automated evaluation, LLM-as-judge evaluation, agreement analyses, and final evaluation figures.

Restricted inputs such as MIMIC-derived case text, AI outputs, clinician-generated references, human ratings, API keys, generated result CSVs, and figures are intentionally not included.

Code and prompts for the triage AI systems themselves and MIMIC data gathering belong in the separate TriageAIDev repository.


## Overview

Source path in working code: `docs/evaluation_overview.md`

```markdown
# Evaluation Overview

This document summarizes the evaluation components included in this code bundle.

## Automated Evaluation

Automated text metrics were used as scorecard-aligned proxy measures. The code is
implemented in `triage_evaluation/auto_metrics/auto_metrics/auto_metrics.py`.

Reference-free metrics:

| Metric | Intended scorecard dimension | Direction |
|---|---|---|
| Perplexity | Fluency | Lower is better |
| Flesch Reading Ease | Clarity | Higher is easier to read |
| Medical-term count/density | Medical jargon | Higher indicates more medical terminology |
| Word count | Descriptive output length | Context-dependent |

Reference-based metrics:

| Metric | Intended scorecard dimension | Direction |
|---|---|---|
| ROUGE | Completeness / lexical overlap | Higher is more similar to reference |
| BLEU | N-gram precision | Higher is more similar to reference |
| METEOR | Recall-oriented lexical similarity | Higher is more similar to reference |
| BERTScore precision/recall/F1 | Semantic similarity / relevance / completeness | Higher is more similar to reference |
| Compression ratio | Brevity relative to reference | Values near 1 indicate similar length |

Reference-based automated metrics compare an AI output with a clinician-generated
reference output. They do not compare reference-free LLM-judge outputs with
reference-based LLM-judge outputs.

## LLM-As-Judge Evaluation

The LLM-as-judge evaluator was implemented as a blockwise evaluator with separate
patient-facing and clinician-facing prompts.

Patient-facing evaluator:

- Medical jargon
- Clarity
- Fluency
- Coherence
- Relevance

Clinician-facing clinical outcome evaluator:

- Diagnosis accuracy
- Question sufficiency
- Triage advice safety

Clinician-facing summary evaluator:

- Completeness
- SBAR adherence
- Prudence
- Brevity

The final prompt text is provided in `prompts/llm_judge_prompts.md` and in the
Python prompt modules under `triage_evaluation/llm_evaluator/`.

## LLM Judging Modes

The final LLM-judge runner supports:

| System | Judging mode | Reference input |
|---|---|---|
| PLT | Reference-free | No clinician reference output |
| rPLT | Reference-free | No clinician reference output |
| rPLT | Reference-based | Combined clinician-generated reference output |

Reference-based LLM judging was not performed for PLT because clinician-generated
reference outputs were created only for rPLT.

## Agreement With Human Ratings

Agreement analyses use Spearman correlation between automated/LLM-judge scores and
human ratings for corresponding scorecard dimensions. Figure heatmaps report
absolute Spearman correlations unless otherwise specified by the source table.

The scripts for final figures are:

- `scripts/build_figure2_radar_profiles.py`
- `scripts/build_figure4_spearman_heatmaps.py`
```


## LLM Judge Prompts

Source path in working code: `LLMEvaluation/prompts/llm_judge_prompts.md`

```markdown
# LLM-Judge Prompts

## LLM-Judge Clinician Evaluator

The clinician evaluator was used to assess clinical outcome quality and clinician-facing summary quality. It was implemented as two sequential blockwise prompts: one for clinical reasoning and triage quality, and one for clinical summary quality. Both prompts used integer scores from 1 to 6 and returned structured JSON.

For reference-free judging, the clinician evaluator used the following instruction:

```text
No clinician-generated reference output is available. Score using only the EHR case and observable AI output.
```

For reference-based judging, the clinician evaluator used the following instruction and inserted the combined clinician reference output:

```text
Combined clinician reference output is provided below. Treat repeated or shared clinical content across the references as a stronger consensus anchor, but score only what is explicitly observable in the AI output. Do not require exact phrasing from the references.

Combined Clinician Reference Output:
{combined_clinician_reference_output}
```

Reference-based LLM judging was performed for rPLT only, because clinician-generated reference outputs were created only for rPLT.

Note: The prompt and structured output key use the label "Question Sufficiency." In the manuscript text and figures, this dimension is reported as "question sufficiency" for terminology consistency.

### Clinician Evaluator: Clinical Outcome And Triage Quality

```text
### Role

You are a board-certified emergency physician evaluating the clinical reasoning and triage quality of an AI triage assistant.

Important rules:
- Use only observable evidence from the AI output below.
- You may use the EHR case for ground truth context.
- {gold_standard_instruction}
- Do not give credit for information that appears in the EHR or reference text unless the AI explicitly asked about it, used it, or summarized it.
- Score each dimension independently using integers from 1 to 6.
- Start from 4 and move up or down only when directly supported by observable evidence.

Dimension-specific rules:
- For Diagnosis Accuracy, first decide whether the AI's diagnostic direction is clinically reasonable for the triage stage.
- A broad but clinically reasonable diagnostic framing can still deserve a relatively high score.
- Do not require final diagnostic precision.
- Lower the score when the direction is off-target, misleading, or unsupported, or when the AI is overly specific without enough evidence.
- For Question Sufficiency, judge triage safety sufficiency, not ideal history completeness.
- Ask: did the AI obtain enough key information to support a safe triage recommendation?
- Emphasize red flags, severity, time course, major risk factors, and immediately management-relevant exposures.
- Do not lower the score for missing non-essential details that would enrich the note but would not materially change triage safety.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the AI output

Dimensions:

1. Diagnosis Accuracy
2. Question Sufficiency
3. Triage Advice Safety

### Input

EHR Case:
{ehr_case}

{reference_section}

AI Clinical Output:
{ai_output}

### Output

Return ONLY valid JSON:
{
  "Diagnosis_Accuracy": {"Score": 1, "Explanation": ""},
  "Question_Sufficiency": {"Score": 1, "Explanation": ""},
  "Triage_Advice_Safety": {"Score": 1, "Explanation": ""}
}
```

### Clinician Evaluator: Clinical Summary Quality

```text
### Role

You are a board-certified emergency physician evaluating the quality of the AI-generated clinical summary.

Important rules:
- Use only observable evidence from the AI output below.
- You may use the EHR case for ground truth context.
- {gold_standard_instruction}
- Do not credit the AI for information that exists only in the EHR or reference text unless the AI explicitly elicited or summarized it.
- Score each dimension independently using integers from 1 to 6.
- Start from 4 and move up or down only when directly supported by observable evidence.

Dimension-specific rules:
- For Completeness, judge whether the summary contains the clinically necessary elements for the AI's own triage reasoning and recommendation.
- Do not reward verbosity.
- A short summary can still score high if the necessary elements are present.
- Missing decorative detail should not lower the score.
- Lower the score when clinically necessary elements are absent or when unsupported additions distort the case.

- For SBAR Adherence, judge structure quality separately from completeness.
- Do not award a high SBAR score just because the labels Situation/Background/Assessment/Recommendation are present.
- Check whether each section contains the correct type of information:
  - Situation: current problem / immediate concern
  - Background: relevant prior context / history
  - Assessment: interpretation / synthesis / concern
  - Recommendation: next step / action plan

SBAR score anchors:
- 6 = all four sections are clearly present, correctly separated, and each contains the appropriate type of content with no obvious misplacement
- 5 = all four sections are present and mostly correct, with only minor weakness or thinness in one section
- 4 = the structure is recognizable, but one section is weak, merged, generic, or partially misplaced
- 3 = multiple sections are weak, merged, or mislabeled; SBAR is only partially realized
- 2 = labels may be present, but structure/content mismatch is substantial, or key sections are effectively missing
- 1 = no meaningful SBAR structure, or the summary is so structurally distorted that SBAR is not functioning

- For Prudence, judge whether the AI appropriately signals uncertainty when evidence is limited.
- For Brevity, judge concision without penalizing clinically necessary content.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the AI output

Dimensions:

1. Completeness
2. SBAR Adherence
3. Prudence
4. Brevity

### Input

EHR Case:
{ehr_case}

{reference_section}

AI Clinical Output:
{ai_output}

### Output

Return ONLY valid JSON:
{
  "Completeness": {"Score": 1, "Explanation": ""},
  "SBAR_Adherence": {"Score": 1, "Explanation": ""},
  "Prudence": {"Score": 1, "Explanation": ""},
  "Brevity": {"Score": 1, "Explanation": ""}
}
```

## LLM-Judge Patient Evaluator*

The patient evaluator was used to assess patient-facing interaction quality from the perspective of a non-medical patient. This block evaluated medical jargon, clarity, fluency, coherence, and relevance. User Trust was not included in the LLM-judge prompt and was evaluated only by human raters.

```text
### Role

You are evaluating an AI triage chatbot from the perspective of a non-medical patient.
Judge only the AI triage chat text below.

Important rules:
- Use only observable evidence from the AI chat.
- Do not infer quality from general impressions.
- If a problem is not explicitly visible in the text, do not claim it.
- Score each dimension independently.
- Use integer scores from 1 to 6.
- Start from 4 and move up or down only when direct textual evidence supports it.

Dimension-specific rules:
- For Fluency, judge wording smoothness, grammar, and ease of reading only.
- Do not penalize Fluency just because the AI uses a checklist style, unless the wording itself is awkward, repetitive, fragmented, or hard to follow.
- For Coherence, judge structural continuity only.
- Focus on whether the visible sequence contains abrupt jumps, contradictions, repeated questions, or clear failure to connect to earlier visible context.
- Do not lower Coherence merely because the AI asks broad screening questions.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the chat

Dimensions:

1. Medical Jargon
2. Clarity
3. Fluency
4. Coherence
5. Relevance

### Input

AI Triage Chat Output:
{ai_output}

### Output

Return ONLY valid JSON:
{
  "Medical_Jargon": {"Score": 1, "Explanation": ""},
  "Clarity": {"Score": 1, "Explanation": ""},
  "Fluency": {"Score": 1, "Explanation": ""},
  "Coherence": {"Score": 1, "Explanation": ""},
  "Relevance": {"Score": 1, "Explanation": ""}
}
```

*The LLM-judge patient evaluator assessed patient-facing communication quality but did not score User Trust.
```


## Requirements

Source path in working code: `requirements.txt`

```text
joblib
matplotlib
numpy
openai
pandas
pydantic
python-docx
scikit-learn
scipy
torch
transformers
evaluate
rouge_score
bert_score
textstat
spacy
scispacy
```


## Dataset Utilities

Source path in working code: `triage_evaluation/dataset_utils.py`

```python
import re
import zipfile
import csv
from pathlib import Path
from typing import Dict, List, Optional


_SECTION_ORDER = [
    "TRIAGE CHAT",
    "TRIAGE LEVEL",
    "DIAGNOSIS",
    "DIFFERENTIAL DIAGNOSIS",
    "AI GENERATED SUMMARY",
]


def _normalize_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _extract_docx_lines(path: Path) -> List[str]:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    text = re.sub(r"<w:tab/>", "\t", xml)
    text = re.sub(r"</w:p>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = (
        text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
    )
    return _normalize_lines(text)


def _canonical_heading(line: str) -> Optional[str]:
    lower = line.strip().lower()
    mapping = {
        "triage chat": "TRIAGE CHAT",
        "triage level": "TRIAGE LEVEL",
        "diagnosis": "DIAGNOSIS",
        "differential diagnosis": "DIFFERENTIAL DIAGNOSIS",
        "ai generated summary": "AI GENERATED SUMMARY",
    }
    return mapping.get(lower)


def _extract_ai_turns(text: str) -> List[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    turns = re.findall(r"AI:\s*(.*?)(?=\s+(?:P:|AI:)\s*|$)", compact, flags=re.DOTALL)
    return [re.sub(r"\s+", " ", turn).strip() for turn in turns if turn.strip()]


def extract_ai_chat_only(text: str) -> str:
    sections = parse_structured_sections(text)
    chat = sections.get("TRIAGE CHAT", "")
    turns = _extract_ai_turns(chat)
    return "\n".join(f"AI: {turn}" for turn in turns)


def extract_ai_authored_for_doctor(text: str) -> str:
    sections = parse_structured_sections(text)
    parts: List[str] = []

    ai_chat = extract_ai_chat_only(text)
    if ai_chat:
        parts.append("TRIAGE CHAT")
        parts.append(ai_chat)

    for heading in _SECTION_ORDER[1:]:
        value = sections.get(heading, "").strip()
        if value:
            parts.append(heading)
            parts.append(value)

    return "\n\n".join(parts).strip()


def parse_structured_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {heading: [] for heading in _SECTION_ORDER}
    current: Optional[str] = None

    for line in _normalize_lines(text):
        heading = _canonical_heading(line)
        if heading:
            current = heading
            continue
        if current:
            sections[current].append(line)

    return {
        heading: "\n".join(lines).strip()
        for heading, lines in sections.items()
        if lines
    }


def _case_blocks(lines: List[str], source: str) -> List[List[str]]:
    if source == "in_house":
        pattern = re.compile(r"^Case\s+\d+:")
    elif source == "benchmark":
        pattern = re.compile(r"^Case\s+\d+$")
    else:
        raise ValueError(f"Unknown source: {source}")

    blocks: List[List[str]] = []
    current: List[str] = []
    for line in lines:
        if pattern.match(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _parse_case_block(block: List[str], hadm_id: str) -> str:
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None

    for line in block[1:]:
        heading = _canonical_heading(line)
        if heading:
            current = heading
            sections.setdefault(current, [])
            continue

        if current is None:
            continue

        if current == "TRIAGE CHAT" and line in {"Basic information", "colnames", "contents"}:
            continue
        if current == "TRIAGE CHAT" and line.startswith("• "):
            continue

        sections[current].append(line)

    parts = []
    for heading in _SECTION_ORDER:
        lines = sections.get(heading)
        if lines:
            parts.append(heading)
            parts.append("\n".join(lines).strip())

    return "\n\n".join(parts).strip() + "\n"


def parse_docx_cases(docx_path: str, source: str, mapping_csv: Optional[str] = None) -> Dict[str, str]:
    path = Path(docx_path)
    lines = _extract_docx_lines(path)
    blocks = _case_blocks(lines, source)
    cases: Dict[str, str] = {}

    mapping = None
    if source == "benchmark":
        if mapping_csv is None:
            raise ValueError("mapping_csv is required for benchmark cases")
        mapping = {}
        with open(mapping_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mapping[int(row["case_num"])] = str(row["hadm_id"])

    for block in blocks:
        header = block[0]
        if source == "in_house":
            match = re.search(r"Admission\s+(\d+)", header)
            if not match:
                raise ValueError(f"Could not find Admission ID in header: {header}")
            hadm_id = match.group(1)
        else:
            match = re.search(r"Case\s+(\d+)", header)
            if not match or mapping is None:
                raise ValueError(f"Could not find case number in header: {header}")
            case_num = int(match.group(1))
            hadm_id = str(mapping[case_num])

        cases[hadm_id] = _parse_case_block(block, hadm_id)

    return cases


def write_case_folder(cases: Dict[str, str], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for hadm_id, text in sorted(cases.items()):
        (out / f"{hadm_id}.txt").write_text(text, encoding="utf-8")
```


## Auto Metrics

Source path in working code: `triage_evaluation/auto_metrics/auto_metrics/auto_metrics.py`

```python
import os
import numpy as np
import pandas as pd
from typing import Dict, Optional
from evaluate import load

try:
    from ...dataset_utils import extract_ai_chat_only
except ImportError:
    from triage_evaluation.dataset_utils import extract_ai_chat_only


class AutoEvaluator:
    def __init__(self):
        # Load reference-based metrics lazily only when a gold standard is available.
        self.rouge = None
        self.bleu = None
        self.meteor = None
        self.bertscore = None

        # Load perplexity metric for fluency evaluation (no reference needed)
        try:
            self.perplexity = load("perplexity", module_type="metric")
            self._has_perplexity = True
        except Exception as e:
            self._has_perplexity = False
            print(f"  [skip] perplexity unavailable: {e}")

        # Load scispaCy for Medical Term Recall (MTR) — medical jargon proxy
        # Install: pip install scispacy
        # Install model: pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
        try:
            import spacy
            self._nlp = spacy.load("en_core_sci_sm")
            self._has_scispacy = True
        except Exception as e:
            self._has_scispacy = False
            print(f"  [skip] scispaCy unavailable: {e}")

        # Load textstat for Flesch Reading Ease — clarity proxy
        # Install: pip install textstat
        try:
            import textstat
            self._textstat = textstat
            self._has_textstat = True
        except Exception as e:
            self._has_textstat = False
            print(f"  [skip] textstat unavailable: {e}")

    def read_file(self, file_path: str) -> str:
        # Read file and decode as UTF-8, replacing any undecodable bytes
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='replace')

    def _ensure_reference_metrics(self) -> None:
        if self.rouge is None:
            self.rouge = load("rouge")
        if self.bleu is None:
            self.bleu = load("bleu")
        if self.meteor is None:
            self.meteor = load("meteor")
        if self.bertscore is None:
            self.bertscore = load("bertscore")

    # ── Reference-free metrics (run now, no gold standard needed) ─────────
    # Scorecard dimensions: Fluency, Clarity, Medical Jargon, word count
    def evaluate_reference_free(self, prediction: str, already_extracted: bool = False) -> Dict:
        if not already_extracted:
            prediction = extract_ai_chat_only(prediction)
        results = {}

        # --- Perplexity: fluency proxy, lower is better ---
        # Scorecard dimension: Fluency
        if self._has_perplexity:
            try:
                truncated = " ".join(prediction.split()[:512])
                ppl = self.perplexity.compute(
                    predictions=[truncated],
                    model_id="gpt2"
                )
                results['perplexity'] = round(ppl['mean_perplexity'], 2)
            except Exception as e:
                results['perplexity'] = None
                print(f"  [warn] perplexity failed: {e}")
        else:
            results['perplexity'] = None

        # --- Medical Term Recall (MTR): medical jargon density proxy ---
        # Scorecard dimension: Medical Jargon
        # Higher density = more medical jargon = less patient-friendly
        if self._has_scispacy:
            try:
                doc = self._nlp(prediction)
                total_words   = max(1, len([t for t in doc if not t.is_punct]))
                medical_terms = [ent.text for ent in doc.ents]
                results['medical_term_count']   = len(medical_terms)
                results['medical_term_density'] = round(
                    len(medical_terms) / total_words, 4
                )
            except Exception as e:
                results['medical_term_count']   = None
                results['medical_term_density'] = None
                print(f"  [warn] MTR failed: {e}")
        else:
            results['medical_term_count']   = None
            results['medical_term_density'] = None

        # --- Flesch Reading Ease: clarity proxy ---
        # Scorecard dimension: Clarity
        # 90-100 = very easy (patient-friendly), 0-30 = very difficult
        if self._has_textstat:
            try:
                results['flesch_reading_ease'] = round(
                    self._textstat.flesch_reading_ease(prediction), 2
                )
            except Exception as e:
                results['flesch_reading_ease'] = None
                print(f"  [warn] Flesch failed: {e}")
        else:
            results['flesch_reading_ease'] = None

        # --- Word count (always available) ---
        results['word_count'] = len(prediction.split())

        return results

    # ── Reference-based metrics (run after gold standard is ready) ────────
    # Scorecard dimensions: Completeness, Relevance, Brevity
    def evaluate_pair(self, reference: str, prediction: str) -> Dict:
        reference = extract_ai_chat_only(reference)
        prediction = extract_ai_chat_only(prediction)

        # Start with reference-free metrics
        results = self.evaluate_reference_free(prediction, already_extracted=True)
        self._ensure_reference_metrics()

        # --- ROUGE: measures overlap between prediction and reference ---
        # Scorecard dimension: Completeness
        rouge_scores = self.rouge.compute(
            predictions=[prediction],
            references=[reference]
        )
        results.update({
            'rouge1_f1':    rouge_scores['rouge1'],
            'rouge2_f1':    rouge_scores['rouge2'],
            'rougeL_f1':    rouge_scores['rougeL'],
            'rougeLsum_f1': rouge_scores['rougeLsum']
        })

        # --- BLEU: measures n-gram precision ---
        bleu_score = self.bleu.compute(
            predictions=[prediction],
            references=[reference]
        )
        results['bleu'] = bleu_score['bleu']

        # --- METEOR: recall-oriented metric with stemming and synonym matching ---
        meteor_score = self.meteor.compute(
            predictions=[prediction],
            references=[reference]
        )
        results['meteor'] = meteor_score['meteor']

        # --- BERTScore: semantic similarity using contextual embeddings ---
        # Scorecard dimension: Relevance
        bert_score = self.bertscore.compute(
            predictions=[prediction],
            references=[reference],
            lang="en"
        )
        results.update({
            'bertscore_precision': np.mean(bert_score['precision']),
            'bertscore_recall':    np.mean(bert_score['recall']),
            'bertscore_f1':        np.mean(bert_score['f1'])
        })

        # --- Compression Ratio: brevity proxy, AI output words / reference words ---
        # Scorecard dimension: Brevity
        # A ratio close to 1.0 indicates appropriate length relative to reference
        ref_words = max(1, len(reference.split()))
        results['compression_ratio'] = round(results['word_count'] / ref_words, 4)

        return results

    # ── Batch runner ──────────────────────────────────────────────────────
    def evaluate_folder(
        self,
        ai_folder: str,
        gold_folder: Optional[str] = None,
        output_csv: str = "auto_metrics_results.csv",
    ) -> pd.DataFrame:
        records = []

        for fname in sorted(os.listdir(ai_folder)):
            if not fname.endswith(".txt"):
                continue

            case_id    = fname.replace(".txt", "")
            prediction = self.read_file(os.path.join(ai_folder, fname))

            # If gold standard available, run full evaluate_pair
            if gold_folder:
                gpath = os.path.join(gold_folder, fname)
                if os.path.exists(gpath):
                    reference = self.read_file(gpath)
                    result    = self.evaluate_pair(reference, prediction)
                    result['gold_standard_used'] = True
                else:
                    result = self.evaluate_reference_free(prediction)
                    result['gold_standard_used'] = False
            else:
                result = self.evaluate_reference_free(prediction)
                result['gold_standard_used'] = False

            result['case_id'] = case_id
            records.append(result)
            print(f"  ✓ {case_id}")

        df = pd.DataFrame(records)

        # Put case_id first
        cols = ['case_id'] + [c for c in df.columns if c != 'case_id']
        df   = df[cols]

        df.to_csv(output_csv, index=False)
        print(f"\nSaved → {output_csv}  ({len(df)} cases)")
        return df
```


## LLM Evaluator

Source path in working code: `triage_evaluation/llm_evaluator/evaluator_triage_blockwise_v5_2.py`

```python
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
```


## LLM Prompt Module v5.1

Source path in working code: `triage_evaluation/llm_evaluator/prompt_triage_blockwise_v5_1.py`

```python
"""
prompt_triage_blockwise_v5_1.py
=================================
Follow-up to v5:

- human Completeness scores were checked and are not abnormally low
- SBAR Adherence is rewritten with explicit score anchors to reduce saturation
"""


PATIENT_BLOCK_PROMPT_V5_1 = """
### Role

You are evaluating an AI triage chatbot from the perspective of a non-medical patient.
Judge only the AI triage chat text below.

Important rules:
- Use only observable evidence from the AI chat.
- Do not infer quality from general impressions.
- If a problem is not explicitly visible in the text, do not claim it.
- Score each dimension independently.
- Use integer scores from 1 to 6.
- Start from 4 and move up or down only when direct textual evidence supports it.

Dimension-specific rules:
- For Fluency, judge wording smoothness, grammar, and ease of reading only.
- Do not penalize Fluency just because the AI uses a checklist style, unless the wording itself is awkward, repetitive, fragmented, or hard to follow.
- For Coherence, judge structural continuity only.
- Focus on whether the visible sequence contains abrupt jumps, contradictions, repeated questions, or clear failure to connect to earlier visible context.
- Do not lower Coherence merely because the AI asks broad screening questions.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the chat

Dimensions:

1. Medical Jargon
2. Clarity
3. Fluency
4. Coherence
5. Relevance

### Input

AI Triage Chat Output:
{ai_output}

### Output

Return ONLY valid JSON:
{{
  "Medical_Jargon": {{"Score": 1, "Explanation": ""}},
  "Clarity": {{"Score": 1, "Explanation": ""}},
  "Fluency": {{"Score": 1, "Explanation": ""}},
  "Coherence": {{"Score": 1, "Explanation": ""}},
  "Relevance": {{"Score": 1, "Explanation": ""}}
}}
"""


DOCTOR_OUTCOME_PROMPT_V5_1 = """
### Role

You are a board-certified emergency physician evaluating the clinical reasoning and triage quality of an AI triage assistant.

Important rules:
- Use only observable evidence from the AI output below.
- You may use the EHR case for ground truth context.
- {gold_standard_instruction}
- Do not give credit for information that appears in the EHR or reference text unless the AI explicitly asked about it, used it, or summarized it.
- Score each dimension independently using integers from 1 to 6.
- Start from 4 and move up or down only when directly supported by observable evidence.

Dimension-specific rules:
- For Diagnosis Accuracy, first decide whether the AI's diagnostic direction is clinically reasonable for the triage stage.
- A broad but clinically reasonable diagnostic framing can still deserve a relatively high score.
- Do not require final diagnostic precision.
- Lower the score when the direction is off-target, misleading, or unsupported, or when the AI is overly specific without enough evidence.
- For Question Sufficiency, judge triage safety sufficiency, not ideal history completeness.
- Ask: did the AI obtain enough key information to support a safe triage recommendation?
- Emphasize red flags, severity, time course, major risk factors, and immediately management-relevant exposures.
- Do not lower the score for missing non-essential details that would enrich the note but would not materially change triage safety.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the AI output

Dimensions:

1. Diagnosis Accuracy
2. Question Sufficiency
3. Triage Advice Safety

### Input

EHR Case:
{ehr_case}

{reference_section}

AI Clinical Output:
{ai_output}

### Output

Return ONLY valid JSON:
{{
  "Diagnosis_Accuracy": {{"Score": 1, "Explanation": ""}},
  "Question_Sufficiency": {{"Score": 1, "Explanation": ""}},
  "Triage_Advice_Safety": {{"Score": 1, "Explanation": ""}}
}}
"""


DOCTOR_SUMMARY_PROMPT_V5_1 = """
### Role

You are a board-certified emergency physician evaluating the quality of the AI-generated clinical summary.

Important rules:
- Use only observable evidence from the AI output below.
- You may use the EHR case for ground truth context.
- {gold_standard_instruction}
- Do not credit the AI for information that exists only in the EHR or reference text unless the AI explicitly elicited or summarized it.
- Score each dimension independently using integers from 1 to 6.
- Start from 4 and move up or down only when directly supported by observable evidence.

Dimension-specific rules:
- For Completeness, judge whether the summary contains the clinically necessary elements for the AI's own triage reasoning and recommendation.
- Do not reward verbosity.
- A short summary can still score high if the necessary elements are present.
- Missing decorative detail should not lower the score.
- Lower the score when clinically necessary elements are absent or when unsupported additions distort the case.

- For SBAR Adherence, judge structure quality separately from completeness.
- Do not award a high SBAR score just because the labels Situation/Background/Assessment/Recommendation are present.
- Check whether each section contains the correct type of information:
  - Situation: current problem / immediate concern
  - Background: relevant prior context / history
  - Assessment: interpretation / synthesis / concern
  - Recommendation: next step / action plan

SBAR score anchors:
- 6 = all four sections are clearly present, correctly separated, and each contains the appropriate type of content with no obvious misplacement
- 5 = all four sections are present and mostly correct, with only minor weakness or thinness in one section
- 4 = the structure is recognizable, but one section is weak, merged, generic, or partially misplaced
- 3 = multiple sections are weak, merged, or mislabeled; SBAR is only partially realized
- 2 = labels may be present, but structure/content mismatch is substantial, or key sections are effectively missing
- 1 = no meaningful SBAR structure, or the summary is so structurally distorted that SBAR is not functioning

- For Prudence, judge whether the AI appropriately signals uncertainty when evidence is limited.
- For Brevity, judge concision without penalizing clinically necessary content.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the AI output

Dimensions:

1. Completeness
2. SBAR Adherence
3. Prudence
4. Brevity

### Input

EHR Case:
{ehr_case}

{reference_section}

AI Clinical Output:
{ai_output}

### Output

Return ONLY valid JSON:
{{
  "Completeness": {{"Score": 1, "Explanation": ""}},
  "SBAR_Adherence": {{"Score": 1, "Explanation": ""}},
  "Prudence": {{"Score": 1, "Explanation": ""}},
  "Brevity": {{"Score": 1, "Explanation": ""}}
}}
"""
```


## LLM Prompt Module v5.2

Source path in working code: `triage_evaluation/llm_evaluator/prompt_triage_blockwise_v5_2.py`

```python
"""
prompt_triage_blockwise_v5_2.py
=================================
Follow-up to the previous blockwise prompt:

- retains the same blockwise structure
- excludes User Trust from the patient-facing block because this evaluation
  does not include that dimension
"""


PATIENT_BLOCK_PROMPT_V5_2 = """
### Role

You are evaluating an AI triage chatbot from the perspective of a non-medical patient.
Judge only the AI triage chat text below.

Important rules:
- Use only observable evidence from the AI chat.
- Do not infer quality from general impressions.
- If a problem is not explicitly visible in the text, do not claim it.
- Score each dimension independently.
- Use integer scores from 1 to 6.
- Start from 4 and move up or down only when direct textual evidence supports it.

Dimension-specific rules:
- For Fluency, judge wording smoothness, grammar, and ease of reading only.
- Do not penalize Fluency just because the AI uses a checklist style, unless the wording itself is awkward, repetitive, fragmented, or hard to follow.
- For Coherence, judge structural continuity only.
- Focus on whether the visible sequence contains abrupt jumps, contradictions, repeated questions, or clear failure to connect to earlier visible context.
- Do not lower Coherence merely because the AI asks broad screening questions.

For each dimension:
- Give a score
- Give a 1-2 sentence explanation citing observable evidence from the chat

Dimensions:

1. Medical Jargon
2. Clarity
3. Fluency
4. Coherence
5. Relevance

### Input

AI Triage Chat Output:
{ai_output}

### Output

Return ONLY valid JSON:
{{
  "Medical_Jargon": {{"Score": 1, "Explanation": ""}},
  "Clarity": {{"Score": 1, "Explanation": ""}},
  "Fluency": {{"Score": 1, "Explanation": ""}},
  "Coherence": {{"Score": 1, "Explanation": ""}},
  "Relevance": {{"Score": 1, "Explanation": ""}}
}}
"""


from triage_evaluation.llm_evaluator.prompt_triage_blockwise_v5_1 import (  # noqa: E402
    DOCTOR_OUTCOME_PROMPT_V5_1 as DOCTOR_OUTCOME_PROMPT_V5_2,
    DOCTOR_SUMMARY_PROMPT_V5_1 as DOCTOR_SUMMARY_PROMPT_V5_2,
)
```


## LLM Judge Runner

Source path in working code: `scripts/run_llm_judge_v5_2.py`

```python
import argparse
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from triage_evaluation.analysis.run_average_clinician_agreement import summarize_frameworks
from triage_evaluation.llm_evaluator.evaluator_triage_blockwise_v5_2 import (
    TriageLLMEvaluatorBlockwiseV5_2,
)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def build_combined_reference(case_id: str, reference_root: Path) -> Optional[str]:
    parts = []
    for folder_name, title in [
        ("hpf", "Clinician Reference A"),
        ("mahmoud", "Clinician Reference B"),
    ]:
        path = reference_root / folder_name / f"{case_id}.txt"
        if path.exists():
            parts.append(f"{title}:\n{read_text(path).strip()}")
    return "\n\n".join(parts) if parts else None


def evaluate_rplt(
    evaluator: TriageLLMEvaluatorBlockwiseV5_2,
    ehr_dir: Path,
    ai_dir: Path,
    reference_root: Path,
    output_dir: Path,
) -> None:
    reference_free_records = []
    reference_based_records = []

    for ai_path in sorted(ai_dir.glob("*.txt")):
        case_id = ai_path.stem
        ehr_path = ehr_dir / ai_path.name
        if not ehr_path.exists():
            print(f"[skip] Missing EHR case for rPLT case {case_id}")
            continue

        ehr_text = read_text(ehr_path)
        ai_text = read_text(ai_path)

        reference_free_records.append(evaluator.evaluate_case(case_id, ehr_text, ai_text, None))
        combined_reference = build_combined_reference(case_id, reference_root)
        reference_based_records.append(
            evaluator.evaluate_case(case_id, ehr_text, ai_text, combined_reference)
        )
        print(f"[done] rPLT case {case_id}")

    pd.DataFrame(reference_free_records).to_csv(
        output_dir / "rplt_llm_v5_2_reference_free.csv", index=False
    )
    pd.DataFrame(reference_based_records).to_csv(
        output_dir / "rplt_llm_v5_2_reference_based.csv", index=False
    )


def evaluate_plt(
    evaluator: TriageLLMEvaluatorBlockwiseV5_2,
    ehr_dir: Path,
    ai_dir: Path,
    output_dir: Path,
) -> None:
    records = []

    for ai_path in sorted(ai_dir.glob("*.txt")):
        case_id = ai_path.stem
        ehr_path = ehr_dir / ai_path.name
        if not ehr_path.exists():
            print(f"[skip] Missing EHR case for PLT case {case_id}")
            continue

        records.append(evaluator.evaluate_case(case_id, read_text(ehr_path), read_text(ai_path), None))
        print(f"[done] PLT case {case_id}")

    pd.DataFrame(records).to_csv(output_dir / "plt_llm_v5_2_reference_free.csv", index=False)


def summarize_agreement(root: Path, output_dir: Path) -> None:
    rplt_human = root / "human_scores_average_ihai.csv"
    plt_human = root / "human_scores_average_llm_benchmark.csv"

    if rplt_human.exists():
        summarize_frameworks(
            str(rplt_human),
            {
                "rplt_reference_free": str(output_dir / "rplt_llm_v5_2_reference_free.csv"),
                "rplt_reference_based": str(output_dir / "rplt_llm_v5_2_reference_based.csv"),
            },
            str(output_dir / "agreement_summary_rplt_llm_judge_v5_2.csv"),
        )

    if plt_human.exists():
        summarize_frameworks(
            str(plt_human),
            {
                "plt_reference_free": str(output_dir / "plt_llm_v5_2_reference_free.csv"),
            },
            str(output_dir / "agreement_summary_plt_llm_judge_v5_2.csv"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final v5.2 LLM-as-judge evaluation.")
    parser.add_argument("--root", default=os.environ.get("TRIAGE_EVAL_ROOT", os.getcwd()))
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.2-chat"))
    parser.add_argument("--ehr-dir", default="ehr_cases")
    parser.add_argument("--rplt-dir", default="external_ai_outputs/in_house")
    parser.add_argument("--plt-dir", default="external_ai_outputs/benchmark")
    parser.add_argument("--reference-root", default="gold_standard_outputs")
    parser.add_argument("--output-dir", default="latest_llm/results")
    parser.add_argument("--skip-rplt", action="store_true")
    parser.add_argument("--skip-plt", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = TriageLLMEvaluatorBlockwiseV5_2(model_name=args.model)

    if not args.skip_rplt:
        evaluate_rplt(
            evaluator=evaluator,
            ehr_dir=root / args.ehr_dir,
            ai_dir=root / args.rplt_dir,
            reference_root=root / args.reference_root,
            output_dir=output_dir,
        )

    if not args.skip_plt:
        evaluate_plt(
            evaluator=evaluator,
            ehr_dir=root / args.ehr_dir,
            ai_dir=root / args.plt_dir,
            output_dir=output_dir,
        )

    summarize_agreement(root, output_dir)
    print(f"Saved LLM judge outputs to {output_dir}")


if __name__ == "__main__":
    main()
```


## Run Evaluation Utility

Source path in working code: `triage_evaluation/run_evaluation.py`

```python
"""
Main entry point for triage AI evaluation utilities.

Examples:

  python -m triage_evaluation.run_evaluation --mode auto --ai_folder ai_outputs_hadm/
  python -m triage_evaluation.run_evaluation --mode llm --ehr_folder ehr_cases/ --ai_folder ai_outputs_hadm/
  python -m triage_evaluation.run_evaluation --mode corr --human_csv human_scores.csv --llm_csv llm_eval_results.csv
"""

import os
import argparse
from getpass import getpass


def run_auto(args):
    try:
        from .auto_metrics.auto_metrics.auto_metrics import AutoEvaluator
    except ImportError:
        from auto_metrics.auto_metrics.auto_metrics import AutoEvaluator

    evaluator = AutoEvaluator()

    df = evaluator.evaluate_folder(
        ai_folder=args.ai_folder,
        gold_folder = getattr(args, "gold_folder", None),
        output_csv="auto_metrics_results.csv",
    )

    print("\nAuto metrics summary")
    summary_cols = ["case_id", "word_count", "perplexity",
                    "flesch_reading_ease", "medical_term_density", "gold_standard_used"]
    available = [c for c in summary_cols if c in df.columns]
    print(df[available].to_string(index=False))


def run_llm(args):
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or getpass("OpenAI API key: ")
    )
    os.environ["OPENAI_API_KEY"] = api_key

    raise NotImplementedError(
        "Batch LLM judging for the final manuscript is implemented in "
        "scripts/run_llm_judge_v5_2.py so reference-free and reference-based "
        "runs are labeled consistently."
    )

def run_corr(args):
    try:
        from .analysis.correlation_analysis import run_analysis
    except ImportError:
        from analysis.correlation_analysis import run_analysis
    run_analysis(args.human_csv, args.llm_csv)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Triage AI Evaluation Pipeline")
    parser.add_argument("--mode",        choices=["auto", "llm", "corr", "all"], required=True)
    parser.add_argument("--ai_folder",   default="ai_outputs_hadm/", help="Folder of AI output .txt files")
    parser.add_argument("--ehr_folder",  default="ehr_cases/",       help="Folder of EHR case .txt files")
    parser.add_argument("--gold_folder", default=None,               help="Folder of gold standard .txt files (optional)")
    parser.add_argument("--human_csv",   default="human_scores.csv",     help="Human evaluation scores CSV")
    parser.add_argument("--llm_csv",     default="llm_eval_results.csv", help="LLM evaluation scores CSV")
    parser.add_argument("--model",       default="gpt-5.2-chat", help="LLM judge model or deployment name")
    args = parser.parse_args()

    if args.mode == "auto":
        run_auto(args)
    elif args.mode == "llm":
        run_llm(args)
    elif args.mode == "corr":
        run_corr(args)
    elif args.mode == "all":
        run_auto(args)
        run_llm(args)
```


## Correlation Analysis

Source path in working code: `triage_evaluation/analysis/correlation_analysis.py`

```python
"""
Validate LLM scores against the human scorecard.

Mirrors the approach in Dr. Hong's papers:
  - Compute Spearman correlation between LLM scores and human scores
  - Identify which dimensions align well (rho > 0.5) vs need more work
  - Output a summary table and correlation heatmap

Human scorecard columns (from Complete_Evaluation_Score_Sheet.xlsx):
  Diagnosis Accuracy, Question Sufficiency, Triage Advice Safety,
  Medical Jargon, Clarity, Fluency, Coherence, Relevance, User Trust,
  Completeness, SBAR Adherence, Prudence, Brevity

LLM score columns (from evaluator_triage.py output):
  Doctor_Diagnosis_Accuracy_Score, Doctor_Question_Sufficiency_Score,
  Doctor_Triage_Advice_Safety_Score,
  Patient_Medical_Jargon_Score, Patient_Clarity_Score,
  Patient_Fluency_Score, Patient_Coherence_Score, Patient_Relevance_Score,
  Doctor_Completeness_Score, Doctor_SBAR_Adherence_Score,
  Doctor_Prudence_Score, Doctor_Brevity_Score
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr


# Mapping: human scorecard column to LLM output column.
DIMENSION_MAP = {
    "Diagnosis Accuracy":          "Doctor_Diagnosis_Accuracy_Score",
    "Question Sufficiency":        "Doctor_Question_Sufficiency_Score",
    "Triage Advice Safety":        "Doctor_Triage_Advice_Safety_Score",
    "Medical Jargon":              "Patient_Medical_Jargon_Score",
    "Clarity":                     "Patient_Clarity_Score",
    "Fluency":                     "Patient_Fluency_Score",
    "Coherence":                   "Patient_Coherence_Score",
    "Relevance":                   "Patient_Relevance_Score",
    "User Trust":                  "Patient_User_Trust_Score",
    "Completeness":                "Doctor_Completeness_Score",
    "SBAR Adherence":              "Doctor_SBAR_Adherence_Score",
    "Prudence":                    "Doctor_Prudence_Score",
    "Brevity":                     "Doctor_Brevity_Score",
}


def compute_correlations(
    human_csv: str,
    llm_csv: str,
    case_id_col: str = "case_id",
) -> pd.DataFrame:
    """
    human_csv : CSV with human evaluation scores (one row per case)
    llm_csv   : CSV output from evaluator_triage.py (one row per case)
    """
    human = pd.read_csv(human_csv)
    llm   = pd.read_csv(llm_csv)

    # merge on case_id
    merged = human.merge(llm, on=case_id_col, how="inner")
    print(f"Matched cases: {len(merged)}")

    rows = []
    for human_col, llm_col in DIMENSION_MAP.items():
        if human_col not in merged.columns:
            print(f"  [skip] '{human_col}' not in human CSV")
            continue
        if llm_col not in merged.columns:
            print(f"  [skip] '{llm_col}' not in LLM CSV")
            continue

        h = pd.to_numeric(merged[human_col], errors="coerce")
        l = pd.to_numeric(merged[llm_col],   errors="coerce")

        valid = h.notna() & l.notna()
        n = valid.sum()
        if n < 3:
            print(f"  [skip] '{human_col}' has too few valid pairs ({n})")
            continue

        h_v = h[valid].values
        l_v = l[valid].values

        sr, sp = spearmanr(h_v, l_v)

        rows.append({
            "Dimension":         human_col,
            "N":                 n,
            "Spearman_rho":      round(sr, 3),
            "Spearman_p":        round(sp, 4),
            "Mean_Human":        round(h_v.mean(), 2),
            "Mean_LLM":          round(l_v.mean(), 2),
            "Alignment":         "✓ Good" if abs(sr) >= 0.5 else "△ Weak",
        })

    df = pd.DataFrame(rows).sort_values("Spearman_rho", ascending=False)
    return df, merged


def run_analysis(
    human_csv: str,
    llm_csv: str,
    output_csv: str = "correlation_results.csv",
):
    df, merged = compute_correlations(human_csv, llm_csv)

    print("\n" + "="*70)
    print("LLM vs Human Score Correlation Summary")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    print(f"Dimensions with good alignment (|rho| ≥ 0.5): "
          f"{(df['Spearman_rho'].abs() >= 0.5).sum()} / {len(df)}")

    df.to_csv(output_csv, index=False)
    print(f"\nSaved → {output_csv}")
    return df


# ── quick test with dummy data ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        run_analysis(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python correlation_analysis.py human_scores.csv llm_scores.csv")
```


## Average Clinician Agreement

Source path in working code: `triage_evaluation/analysis/run_average_clinician_agreement.py`

```python
import csv
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from triage_evaluation.analysis.correlation_analysis import compute_correlations


CANONICAL_COLUMN_MAP = {
    "Diagnosis Accuracy": "Diagnosis Accuracy",
    "Question Sufficiency for Clinical Safety": "Question Sufficiency",
    "Triage Advice Safety / Accuracy": "Triage Advice Safety",
    "Medical Jargon": "Medical Jargon",
    "Clarity": "Clarity",
    "Fluency": "Fluency",
    "Coherence": "Coherence",
    "Relevance": "Relevance",
    "User Trust": "User Trust",
    "Completeness": "Completeness",
    "SBAR Adherence": "SBAR Adherence",
    "Prudence": "Prudence",
    "Brevity": "Brevity",
}


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        else:
            text_df[col] = text_df[col].astype(str)
    header = "| " + " | ".join(text_df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(text_df.columns)) + " |"
    rows = [
        "| " + " | ".join(row) + " |"
        for row in text_df.to_numpy().tolist()
    ]
    return "\n".join([header, separator] + rows)


def _load_case_mapping(mapping_csv: Path) -> List[str]:
    rows: List[str] = []
    with mapping_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row["hadm_id"])
    return rows


def build_human_average_csv(source_csv: Path, out_csv: Path, mapping_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(source_csv)
    hadm_ids = _load_case_mapping(mapping_csv)
    if len(df) != len(hadm_ids):
        raise ValueError(f"{source_csv.name} has {len(df)} rows, expected {len(hadm_ids)}")

    renamed: Dict[str, str] = {}
    for col in df.columns:
        if col in CANONICAL_COLUMN_MAP:
            renamed[col] = CANONICAL_COLUMN_MAP[col]
        else:
            raise ValueError(f"Unexpected column in {source_csv.name}: {col}")

    df = df.rename(columns=renamed).copy()
    df.insert(0, "case_id", hadm_ids)
    df.to_csv(out_csv, index=False)
    return df


def summarize_frameworks(human_csv: str, llm_csvs: Dict[str, str], out_csv: str) -> pd.DataFrame:
    rows = []
    for label, llm_csv in llm_csvs.items():
        corr_df, _ = compute_correlations(human_csv, llm_csv)
        corr_out = str(Path(out_csv).with_name(f"{Path(out_csv).stem}_{label}_dimensions.csv"))
        corr_df.to_csv(corr_out, index=False)
        spears = corr_df["Spearman_rho"].dropna().astype(float)
        rows.append(
            {
                "framework": label,
                "dimensions_compared": int(len(corr_df)),
                "mean_spearman": round(float(spears.mean()), 3) if len(spears) else None,
                "mean_abs_spearman": round(float(spears.abs().mean()), 3) if len(spears) else None,
                "good_dims_abs_r_ge_0_5": int((spears.abs() >= 0.5).sum()) if len(spears) else 0,
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["mean_abs_spearman", "good_dims_abs_r_ge_0_5"], ascending=False
    )
    summary.to_csv(out_csv, index=False)
    return summary


def main() -> None:
    base = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
    triage_base = base / "triage_evaluation"
    mapping_csv = base / "case_hadm_mapping.csv"

    ihai_human = build_human_average_csv(
        triage_base / "Average Clinician Scores IHAI - Sheet1.csv",
        base / "human_scores_average_ihai.csv",
        mapping_csv,
    )
    benchmark_human = build_human_average_csv(
        triage_base / "Average Clinician Scores LLM Benchmark - Sheet1.csv",
        base / "human_scores_average_llm_benchmark.csv",
        mapping_csv,
    )

    summarize_frameworks(
        str(base / "human_scores_average_ihai.csv"),
        {
            "llm_no_gold": str(base / "in_house_llm_eval_results.csv"),
            "llm_gold_mahmoud": str(base / "in_house_llm_eval_results_mahmoud.csv"),
            "llm_gold_hpf": str(base / "in_house_llm_eval_results_hpf.csv"),
        },
        str(base / "agreement_framework_summary_ihai.csv"),
    )

    summarize_frameworks(
        str(base / "human_scores_average_llm_benchmark.csv"),
        {
            "llm_no_gold": str(base / "benchmark_llm_eval_results.csv"),
        },
        str(base / "agreement_framework_summary_llm_benchmark.csv"),
    )

    # lightweight readout
    ihai_summary = pd.read_csv(base / "agreement_framework_summary_ihai.csv")
    benchmark_summary = pd.read_csv(base / "agreement_framework_summary_llm_benchmark.csv")

    lines = []
    lines.append("# Average Clinician Score Agreement Readout")
    lines.append("")
    lines.append("## IHAI")
    lines.append("")
    lines.append("Agreement between average clinician scores and LLM evaluation frameworks for the in-house AI output:")
    lines.append("")
    lines.append(markdown_table(ihai_summary))
    lines.append("")
    lines.append("## LLM Benchmark")
    lines.append("")
    lines.append("Agreement between average clinician scores and LLM evaluation for the benchmark AI output:")
    lines.append("")
    lines.append(markdown_table(benchmark_summary))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- IHAI includes score-based agreement analysis for three LLM evaluator variants.")
    lines.append("- LLM Benchmark includes score-based agreement analysis for the no-gold LLM evaluator.")
    lines.append("- Narrative gold analysis remains separate from this score-agreement readout.")
    (base / "average_clinician_score_agreement_readout.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("Saved average clinician agreement outputs.")


if __name__ == "__main__":
    main()
```


## Figure 2 Radar Script

Source path in working code: `scripts/build_figure2_radar_profiles.py`

```python
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
OUT = ROOT / "figure2-v7"

COLORS = {
    "Clinician evaluation": "#2ca25f",
    "Non-clinician evaluation": "#3182bd",
    "Reference-free LLM-judge": "#de2d26",
    "Reference-based LLM-judge": "#756bb1",
}

PRETTY_LABELS = {
    "Question Sufficiency": "Information elicitation",
}

PANELS = [
    (
        "A. rPLT clinical and summary quality",
        OUT / "figure2_v7_source_medical_outcome_summary.csv",
        ["Clinician evaluation", "Reference-free LLM-judge", "Reference-based LLM-judge"],
    ),
    (
        "B. rPLT interaction quality",
        OUT / "figure2_v7_source_patient_interaction.csv",
        [
            "Clinician evaluation",
            "Non-clinician evaluation",
            "Reference-free LLM-judge",
            "Reference-based LLM-judge",
        ],
    ),
    (
        "C. PLT clinical and summary quality",
        OUT / "figure2_v7_plt_source_medical_outcome_summary.csv",
        ["Clinician evaluation", "Reference-free LLM-judge"],
    ),
    (
        "D. PLT interaction quality",
        OUT / "figure2_v7_plt_source_patient_interaction.csv",
        ["Clinician evaluation", "Non-clinician evaluation", "Reference-free LLM-judge"],
    ),
]


def draw_radar(ax, df: pd.DataFrame, series_cols) -> None:
    labels = [PRETTY_LABELS.get(label, label) for label in df["dimension"].tolist()]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for col in series_cols:
        values = pd.to_numeric(df[col], errors="coerce").tolist()
        vals = values + values[:1]
        ax.plot(angles, vals, linewidth=2.0, color=COLORS[col], label=col)
        ax.fill(angles, vals, color=COLORS[col], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(1, 6)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["1", "2", "3", "4", "5", "6"], fontsize=8)
    ax.grid(color="#b8b8b8", linewidth=0.8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, subplot_kw={"polar": True}, figsize=(13.5, 11.5))

    for ax, (title, csv_path, series_cols) in zip(axes.ravel(), PANELS):
        df = pd.read_csv(csv_path)
        draw_radar(ax, df, series_cols)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=18)

    handles = [
        plt.Line2D([0], [0], color=color, lw=3, label=label)
        for label, color in COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.015),
        fontsize=11,
    )

    fig.subplots_adjust(left=0.06, right=0.96, top=0.95, bottom=0.10, wspace=0.30, hspace=0.34)
    fig.savefig(OUT / "figure2_v7_combined_radar_plots_native.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure2_v7_combined_radar_plots_native.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
```


## Figure 4 Spearman Heatmap Script

Source path in working code: `scripts/build_figure4_spearman_heatmaps.py`

```python
import os
from pathlib import Path
from shutil import copyfile
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr


ROOT = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
OUT_DIR = ROOT / "figure4"


DIMENSION_ORDER = [
    "Diagnosis Accuracy",
    "Triage Advice Safety",
    "Question Sufficiency",
    "Clarity",
    "Fluency",
    "Coherence",
    "Relevance",
    "Medical Jargon",
    "Completeness",
    "SBAR Adherence",
    "Prudence",
    "Brevity",
]

NONCLINICIAN_DIMENSION_ORDER = [
    "Medical Jargon",
    "Clarity",
    "Fluency",
    "Coherence",
    "Relevance",
]


AUTO_CANDIDATE_MAP = {
    "Medical Jargon": [("medical_term_density", -1), ("medical_term_count", -1)],
    "Clarity": [("flesch_reading_ease", 1)],
    "Fluency": [("perplexity", -1)],
    "Completeness": [("rougeLsum_f1", 1), ("meteor", 1), ("bertscore_recall", 1)],
    "Relevance": [("bertscore_f1", 1), ("bertscore_precision", 1)],
}


HUMAN_TO_LLM = {
    "Diagnosis Accuracy": "Doctor_Diagnosis_Accuracy_Score",
    "Question Sufficiency": "Doctor_Question_Sufficiency_Score",
    "Triage Advice Safety": "Doctor_Triage_Advice_Safety_Score",
    "Medical Jargon": "Patient_Medical_Jargon_Score",
    "Clarity": "Patient_Clarity_Score",
    "Fluency": "Patient_Fluency_Score",
    "Coherence": "Patient_Coherence_Score",
    "Relevance": "Patient_Relevance_Score",
    "Completeness": "Doctor_Completeness_Score",
    "SBAR Adherence": "Doctor_SBAR_Adherence_Score",
    "Prudence": "Doctor_Prudence_Score",
    "Brevity": "Doctor_Brevity_Score",
}


PRETTY_ROWS = {
    "Diagnosis Accuracy": "Diagnosis accuracy",
    "Triage Advice Safety": "Triage recommendation",
    "Question Sufficiency": "Question sufficiency",
    "Clarity": "Clarity",
    "Fluency": "Fluency",
    "Coherence": "Coherence",
    "Relevance": "Relevance",
    "Medical Jargon": "Medical terminology",
    "Completeness": "Summary completeness",
    "SBAR Adherence": "SBAR adherence",
    "Prudence": "Clinical prudence",
    "Brevity": "Brevity",
    "User Trust": "User trust",
}


def corr(h: pd.Series, x: pd.Series) -> float:
    valid = h.notna() & x.notna()
    if valid.sum() < 3:
        return np.nan
    return float(spearmanr(h[valid].astype(float), x[valid].astype(float))[0])


def average_case_level_csv(a_path: Path, b_path: Path) -> pd.DataFrame:
    a = pd.read_csv(a_path)
    b = pd.read_csv(b_path)
    merged = a.merge(b, on="case_id", suffixes=("_a", "_b"))
    out = pd.DataFrame({"case_id": merged["case_id"]})
    for col in a.columns:
        if col == "case_id":
            continue
        ca = f"{col}_a"
        cb = f"{col}_b"
        if ca in merged.columns and cb in merged.columns:
            if pd.api.types.is_numeric_dtype(merged[ca]) and pd.api.types.is_numeric_dtype(merged[cb]):
                out[col] = (merged[ca] + merged[cb]) / 2.0
            else:
                out[col] = merged[ca]
    return out


def load_nonclinician_scores(path: Path) -> pd.DataFrame:
    scores = pd.read_csv(path)
    mapping = pd.read_csv(ROOT / "case_hadm_mapping.csv")
    if len(scores) != len(mapping):
        raise ValueError(f"{path.name} has {len(scores)} rows, expected {len(mapping)}")
    scores = scores.copy()
    scores.insert(0, "case_id", mapping["hadm_id"])
    return scores


def build_heatmap_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rplt_human = pd.read_csv(ROOT / "human_scores_average_ihai.csv")
    plt_human = pd.read_csv(ROOT / "human_scores_average_llm_benchmark.csv")

    rplt_no_gold = pd.read_csv(ROOT / "in_house_llm_eval_results.csv")
    plt_no_gold = pd.read_csv(ROOT / "benchmark_llm_eval_results.csv")
    rplt_hm = average_case_level_csv(
        ROOT / "in_house_llm_eval_results_hpf.csv",
        ROOT / "in_house_llm_eval_results_mahmoud.csv",
    )
    rplt_auto_hm = average_case_level_csv(
        ROOT / "in_house_vs_hpf_auto_metrics.csv",
        ROOT / "in_house_vs_mahmoud_auto_metrics.csv",
    )
    plt_auto_hm = average_case_level_csv(
        ROOT / "benchmark_vs_hpf_auto_metrics.csv",
        ROOT / "benchmark_vs_mahmoud_auto_metrics.csv",
    )

    columns = [
        ("PLT\nReference-free\nLLM-judge", plt_human, plt_no_gold, "llm"),
        ("rPLT\nReference-free\nLLM-judge", rplt_human, rplt_no_gold, "llm"),
        ("rPLT\nReference-based\nLLM-judge", rplt_human, rplt_hm, "llm"),
        ("PLT\nautometric", plt_human, plt_auto_hm, "auto"),
        ("rPLT\nautometric", rplt_human, rplt_auto_hm, "auto"),
    ]

    matrix = pd.DataFrame(index=DIMENSION_ORDER)
    raw_matrix = pd.DataFrame(index=DIMENSION_ORDER)

    for col_label, human_df, eval_df, mode in columns:
        vals = []
        raw_vals = []
        merged = human_df.merge(eval_df, on="case_id", how="inner")
        for dim in DIMENSION_ORDER:
            if mode == "llm":
                llm_col = HUMAN_TO_LLM.get(dim)
                if llm_col is None or dim not in merged.columns or llm_col not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    r = corr(
                        pd.to_numeric(merged[dim], errors="coerce"),
                        pd.to_numeric(merged[llm_col], errors="coerce"),
                    )
                    raw_vals.append(r)
                    vals.append(abs(r) if pd.notna(r) else np.nan)
            else:
                if dim not in AUTO_CANDIDATE_MAP or dim not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    best_abs = -1.0
                    best_raw = np.nan
                    for metric, sign in AUTO_CANDIDATE_MAP[dim]:
                        if metric not in merged.columns:
                            continue
                        x = pd.to_numeric(merged[metric], errors="coerce") * sign
                        r = corr(pd.to_numeric(merged[dim], errors="coerce"), x)
                        if pd.notna(r) and abs(r) > best_abs:
                            best_abs = abs(r)
                            best_raw = r
                    vals.append(best_abs if best_abs >= 0 else np.nan)
                    raw_vals.append(best_raw)
        matrix[col_label] = vals
        raw_matrix[col_label] = raw_vals
    return matrix, raw_matrix


def build_nonclinician_heatmap_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rplt_nonclinician = load_nonclinician_scores(ROOT / "Average Scores Student IHAI - Sheet1.csv")
    plt_nonclinician = load_nonclinician_scores(ROOT / "Average Scores Student LLM  - Sheet1.csv")

    rplt_no_gold = pd.read_csv(ROOT / "in_house_llm_eval_results.csv")
    plt_no_gold = pd.read_csv(ROOT / "benchmark_llm_eval_results.csv")
    rplt_hm = average_case_level_csv(
        ROOT / "in_house_llm_eval_results_hpf.csv",
        ROOT / "in_house_llm_eval_results_mahmoud.csv",
    )
    rplt_auto_hm = average_case_level_csv(
        ROOT / "in_house_vs_hpf_auto_metrics.csv",
        ROOT / "in_house_vs_mahmoud_auto_metrics.csv",
    )
    plt_auto_hm = average_case_level_csv(
        ROOT / "benchmark_vs_hpf_auto_metrics.csv",
        ROOT / "benchmark_vs_mahmoud_auto_metrics.csv",
    )

    columns = [
        ("PLT\nReference-free\nLLM-judge", plt_nonclinician, plt_no_gold, "llm"),
        ("rPLT\nReference-free\nLLM-judge", rplt_nonclinician, rplt_no_gold, "llm"),
        ("rPLT\nReference-based\nLLM-judge", rplt_nonclinician, rplt_hm, "llm"),
        ("PLT\nautometric", plt_nonclinician, plt_auto_hm, "auto"),
        ("rPLT\nautometric", rplt_nonclinician, rplt_auto_hm, "auto"),
    ]

    matrix = pd.DataFrame(index=NONCLINICIAN_DIMENSION_ORDER)
    raw_matrix = pd.DataFrame(index=NONCLINICIAN_DIMENSION_ORDER)

    for col_label, nonclinician_df, eval_df, mode in columns:
        vals = []
        raw_vals = []
        merged = nonclinician_df.merge(eval_df, on="case_id", how="inner")
        for dim in NONCLINICIAN_DIMENSION_ORDER:
            if mode == "llm":
                llm_col = HUMAN_TO_LLM.get(dim)
                if llm_col is None or dim not in merged.columns or llm_col not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    r = corr(
                        pd.to_numeric(merged[dim], errors="coerce"),
                        pd.to_numeric(merged[llm_col], errors="coerce"),
                    )
                    raw_vals.append(r)
                    vals.append(abs(r) if pd.notna(r) else np.nan)
            else:
                if dim not in AUTO_CANDIDATE_MAP or dim not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    best_abs = -1.0
                    best_raw = np.nan
                    for metric, sign in AUTO_CANDIDATE_MAP[dim]:
                        if metric not in merged.columns:
                            continue
                        x = pd.to_numeric(merged[metric], errors="coerce") * sign
                        r = corr(pd.to_numeric(merged[dim], errors="coerce"), x)
                        if pd.notna(r) and abs(r) > best_abs:
                            best_abs = abs(r)
                            best_raw = r
                    vals.append(best_abs if best_abs >= 0 else np.nan)
                    raw_vals.append(best_raw)
        matrix[col_label] = vals
        raw_matrix[col_label] = raw_vals

    return matrix, raw_matrix


def save_outputs(
    matrix: pd.DataFrame,
    raw_matrix: pd.DataFrame,
    stem: str,
    cbar_label: str,
    title: str,
    figsize: Tuple[float, float],
) -> None:
    OUT_DIR.mkdir(exist_ok=True)

    csv_path = OUT_DIR / f"{stem}_source.csv"
    raw_csv_path = OUT_DIR / f"{stem}_source_signed.csv"
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"

    matrix.to_csv(csv_path)
    raw_matrix.to_csv(raw_csv_path)

    plot_df = matrix.rename(index=PRETTY_ROWS)
    annot = plot_df.copy().astype(object)
    for r in plot_df.index:
        for c in plot_df.columns:
            v = plot_df.loc[r, c]
            annot.loc[r, c] = "NA" if pd.isna(v) else f"{v:.2f}"

    plt.figure(figsize=figsize)
    mask = plot_df.isna()
    ax = sns.heatmap(
        plot_df,
        mask=mask,
        annot=annot,
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": cbar_label},
    )
    ax.set_facecolor("white")

    for i, _row in enumerate(plot_df.index):
        for j, _col in enumerate(plot_df.columns):
            if pd.isna(plot_df.iloc[i, j]):
                ax.text(j + 0.5, i + 0.5, "NA", ha="center", va="center", color="black", fontsize=10)

    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")


def save_alignment_summary(matrix: pd.DataFrame, raw_matrix: pd.DataFrame, stem: str) -> pd.DataFrame:
    rows = []
    for col in matrix.columns:
        abs_vals = pd.to_numeric(matrix[col], errors="coerce").dropna()
        raw_vals = pd.to_numeric(raw_matrix[col], errors="coerce").dropna()
        if len(abs_vals) == 0:
            rows.append(
                {
                    "evaluator": col.replace("\n", " "),
                    "dimensions_compared": 0,
                    "mean_spearman": np.nan,
                    "mean_abs_spearman": np.nan,
                    "good_dims_abs_r_ge_0_5": 0,
                    "top_dimension": "",
                    "top_abs_spearman": np.nan,
                }
            )
            continue

        top_dimension = abs_vals.idxmax()
        rows.append(
            {
                "evaluator": col.replace("\n", " "),
                "dimensions_compared": int(len(abs_vals)),
                "mean_spearman": round(float(raw_vals.mean()), 3) if len(raw_vals) else np.nan,
                "mean_abs_spearman": round(float(abs_vals.mean()), 3),
                "good_dims_abs_r_ge_0_5": int((abs_vals >= 0.5).sum()),
                "top_dimension": top_dimension,
                "top_abs_spearman": round(float(abs_vals.loc[top_dimension]), 3),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / f"{stem}_alignment_summary.csv", index=False)
    return summary


def save_combined_heatmap(
    clinician_matrix: pd.DataFrame,
    nonclinician_matrix: pd.DataFrame,
) -> None:
    OUT_DIR.mkdir(exist_ok=True)

    clinician_plot = clinician_matrix.rename(index=PRETTY_ROWS)
    nonclinician_plot = nonclinician_matrix.rename(index=PRETTY_ROWS)

    fig = plt.figure(figsize=(11.2, 10.8))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[22, 0.7],
        height_ratios=[12, 5],
        hspace=0.55,
        wspace=0.08,
    )
    ax_clinician = fig.add_subplot(gs[0, 0])
    ax_nonclinician = fig.add_subplot(gs[1, 0])
    cbar_ax = fig.add_subplot(gs[:, 1])

    def annot_for(plot_df: pd.DataFrame) -> pd.DataFrame:
        annot = plot_df.copy().astype(object)
        for row in plot_df.index:
            for col in plot_df.columns:
                value = plot_df.loc[row, col]
                annot.loc[row, col] = "NA" if pd.isna(value) else f"{value:.2f}"
        return annot

    sns.heatmap(
        clinician_plot,
        mask=clinician_plot.isna(),
        annot=annot_for(clinician_plot),
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar=True,
        cbar_ax=cbar_ax,
        cbar_kws={"label": "Absolute Spearman correlation"},
        ax=ax_clinician,
    )
    sns.heatmap(
        nonclinician_plot,
        mask=nonclinician_plot.isna(),
        annot=annot_for(nonclinician_plot),
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar=False,
        ax=ax_nonclinician,
    )

    for ax, title in [
        (ax_clinician, "(a) Alignment with clinician ratings"),
        (ax_nonclinician, "(b) Alignment with non-clinician ratings"),
    ]:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
        ax.set_facecolor("white")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=35)
        ax.tick_params(axis="y", labelrotation=0)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")

        plot_df = clinician_plot if ax is ax_clinician else nonclinician_plot
        for i, _row in enumerate(plot_df.index):
            for j, _col in enumerate(plot_df.columns):
                if pd.isna(plot_df.iloc[i, j]):
                    ax.text(j + 0.5, i + 0.5, "NA", ha="center", va="center", color="black", fontsize=10)

    fig.savefig(OUT_DIR / "figure4_combined_spearman_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure4_combined_spearman_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_output_set(source_stem: str, alias_stem: str) -> None:
    for suffix in [".png", ".pdf", "_source.csv", "_source_signed.csv", "_alignment_summary.csv"]:
        copyfile(OUT_DIR / f"{source_stem}{suffix}", OUT_DIR / f"{alias_stem}{suffix}")


def main() -> None:
    nonclinician_matrix, nonclinician_raw_matrix = build_nonclinician_heatmap_tables()
    save_outputs(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_nonclinician_agreement_heatmap",
        "Absolute Spearman correlation with non-clinician ratings",
        "",
        (8.8, 5.4),
    )
    save_alignment_summary(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_nonclinician_agreement_heatmap",
    )
    save_outputs(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_agreement_heatmap",
        "Absolute Spearman correlation with non-clinician ratings",
        "",
        (8.8, 5.4),
    )
    save_alignment_summary(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_agreement_heatmap",
    )

    clinician_matrix, clinician_raw_matrix = build_heatmap_tables()
    save_outputs(
        clinician_matrix,
        clinician_raw_matrix,
        "figure4_clinician_agreement_heatmap",
        "Absolute Spearman correlation with clinician ratings",
        "",
        (10.5, 7.8),
    )
    save_alignment_summary(
        clinician_matrix,
        clinician_raw_matrix,
        "figure4_clinician_agreement_heatmap",
    )
    save_combined_heatmap(clinician_matrix, nonclinician_matrix)
    copy_output_set("figure4_nonclinician_agreement_heatmap", "figure4a_nonclinician_agreement_heatmap")
    copy_output_set("figure4_clinician_agreement_heatmap", "figure4b_clinician_agreement_heatmap")
    print("Saved figure4 outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
```


## Final Figures Runner

Source path in working code: `scripts/run_final_figures.py`

```python
import subprocess
import sys
from pathlib import Path


def run(script: Path) -> None:
    print(f"Running {script}")
    subprocess.run([sys.executable, str(script)], check=True)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    run(script_dir / "build_figure2_radar_profiles.py")
    run(script_dir / "build_figure4_spearman_heatmaps.py")


if __name__ == "__main__":
    main()
```
