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
