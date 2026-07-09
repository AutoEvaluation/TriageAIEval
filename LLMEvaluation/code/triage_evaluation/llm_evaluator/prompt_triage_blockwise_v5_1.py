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
