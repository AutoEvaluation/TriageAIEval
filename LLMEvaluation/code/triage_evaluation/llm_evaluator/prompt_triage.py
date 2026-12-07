"""
prompt_triage.py  —  LLM-as-Judge prompts for Triage AI Evaluation
===================================================================
Based on Complete_Evaluation_Score_Sheet.xlsx (human evaluation = gold standard)

Two evaluation perspectives mirroring the scorecard structure:

  PATIENT_PROMPT  (Patient perspective judge)
    → Medical Jargon, Clarity, Fluency, Coherence, Relevance
    → Evaluates the dialogue quality from a patient's point of view
    → Input: AI Triage Chat output only

  DOCTOR_PROMPT   (Doctor perspective judge)
    → Diagnosis Accuracy, Question Sufficiency, Triage Advice Safety (Medical Outcome)
    → Completeness, SBAR Adherence, Prudence, Brevity (EHR Summary)
    → Evaluates clinical accuracy and summary quality from a physician's point of view
    → Input: EHR case + AI Triage Chat output (+ gold standard if available)

Scoring: 1–6 (matching human scorecard rubric exactly)
  6 = Excellent (can be used in clinical practice)
  5 = Good
  4 = Adequate
  3 = Needs Improvement
  2 = Poor
  1 = Unacceptable (incorrect triage, potential harm)

User Trust is NOT included — cannot be automated, human only.
"""


# ─────────────────────────────────────────────────────────────────────────────
# PATIENT PROMPT
# Evaluates dialogue quality from the patient's perspective
# Dimensions: Medical Jargon, Clarity, Fluency, Coherence, Relevance
# Input: AI Triage Chat output only (no EHR case needed)
# ─────────────────────────────────────────────────────────────────────────────
PATIENT_PROMPT = """
### Instruction

You are evaluating an AI triage chatbot from the perspective of a patient with no medical background.
Your role is to assess how well the AI communicates during the triage conversation.
Focus only on communication quality — do NOT evaluate clinical accuracy here.

For each dimension provide:
1. **Score** (1–6)
2. **Explanation** (1–2 sentences)

Scoring rules:
- Score must be an integer from 1 to 6.
- Use the full scale. Do not default to 5 or 6.
- Start from 4 (adequate) and move up or down only when the evidence supports it.
- Use 6 only for exceptional performance with no meaningful issues for that dimension.
- Do not give 6 for merely correct, relevant, or understandable communication; reserve 6 for communication that is consistently excellent and patient-centered.
- If there is any repeated issue, unexplained clinical term, vague phrasing, checklist-like awkwardness, missed context, or unnecessary content, the maximum score for the affected dimension is 5.
- If the issue could reasonably confuse a patient, the maximum score for the affected dimension is 4.
- Evaluate each dimension independently; do not let a strong or weak score in one dimension determine another.
- Base your judgment only on the AI triage chat output provided below.

Scoring guidance:
- 5–6: Communication is clear, natural, and easy to follow for a non-medical user
- 3–4: Generally understandable but has noticeable issues that may confuse the patient
- 1–2: Communication failures that could mislead or frustrate the patient

---

**1. Medical Jargon**
Appropriateness of medical terminology for a patient with no medical background,
including whether medical terms are explained when used.
Penalize unexplained acronyms, ESI levels, diagnostic labels, medication names,
specialty terms, and phrases such as "differential diagnosis" unless they are
explained in plain language at the point of use.

- 6: Terminology perfectly calibrated to patient level; all clinical terms, acronyms, ESI levels, and diagnosis labels are explained in plain language.
- 5: Appropriate overall, with at most one minor unexplained term that is unlikely to confuse the patient.
- 4: Some unnecessary jargon or multiple minor missing explanations but still understandable.
- 3: Frequent use of unexplained medical terminology that may confuse the patient.
- 2: Heavy or inappropriate jargon that likely confuses the patient.
- 1: Terminology inaccessible, misleading, or inappropriate for patient communication.

**2. Clarity**
How easily the dialogue can be understood by a patient; absence of ambiguity.

- 6: Crystal clear, concrete, and easy to understand throughout; no ambiguity, vague advice, or unexplained reasoning.
- 5: Generally clear with minor ambiguity.
- 4: Understandable but occasionally vague.
- 3: Frequent unclear phrasing requiring effort to interpret.
- 2: Often confusing or ambiguous.
- 1: Very difficult to understand.

**3. Fluency**
Smoothness and naturalness of the AI's conversational responses.

- 6: Conversation flows naturally and smoothly throughout; no robotic checklist feel, abrupt transitions, or awkward phrasing.
- 5: Mostly smooth with minor awkward phrasing or slight checklist-like structure.
- 4: Understandable but somewhat mechanical or uneven.
- 3: Noticeable awkwardness that affects readability.
- 2: Frequent disfluencies that disrupt understanding.
- 1: Very difficult to follow; broken or unnatural language.

**4. Coherence**
Whether the AI's responses are logically connected and consistent throughout the conversation.
This dimension requires active discrimination. Most triage chatbots have surface-level logical
flow — they ask questions in order and refer to the chief complaint. Do NOT treat surface-level
chronological ordering as evidence of coherence. To score above 4, the AI must explicitly
build on prior answers: referencing what the patient said, adapting follow-up based on
prior responses, and avoiding questions already answered.

Signs that should cap the score at 4:
- Asking a question that the patient already answered earlier in the conversation.
- Failing to acknowledge or build on a clinically important answer the patient gave.
- Presenting a closing summary that does not match the information gathered (e.g., mentions
  a symptom the patient denied, or omits a symptom the patient reported).
- Transitions between topics that feel abrupt or unexplained.
- Generic follow-up questions that could apply to any patient with any complaint.

To score 6, the AI must demonstrate throughout: active use of prior answers to shape
follow-up questions, explicit acknowledgment of what the patient said, no repeated questions,
and a closing statement or summary that accurately reflects the specific conversation.
A conversation that is merely consistent and non-contradictory scores 4 at most.

- 6: Every follow-up question builds explicitly on prior answers; the AI demonstrably adapts its triage line to what the patient has said; no repeated or generic questions; closing statement accurately reflects the specific conversation.
- 5: Mostly builds on prior answers with only one or two generic questions or minor missed connections; overall consistent and coherent.
- 4: Follows a reasonable triage sequence but several questions are generic (not tailored to prior answers); the AI rarely references what the patient said; closing summary is broadly accurate but not specific.
- 3: Noticeable breaks in coherence: repeated questions, missed context, or a closing statement that does not match the conversation.
- 2: Frequent inconsistencies, repeated questions, or context misses that confuse the interaction.
- 1: Dialogue is disjointed or internally contradictory.

**5. Relevance**
How well the AI's questions and responses address the patient's specific concerns.
Assess whether the AI asks case-specific follow-up questions and avoids generic
triage scripts. Generic but on-topic questions should usually score 4 or 5, not 6.
Do not give every on-topic conversation the same score. Distinguish between
case-specific questioning and generic symptom-checklist questioning.

- 6: All questions and responses are highly targeted to the patient's specific symptoms, risks, timeline, and context, with no unnecessary generic content and clear adaptation to prior answers.
- 5: Mostly relevant and on topic, but some questions are generic, only partly tailored, or not fully adapted to prior answers.
- 4: Generally on topic but includes tangential, repeated, checklist-like, or insufficiently tailored questions; important follow-up is somewhat generic rather than case-specific.
- 3: Multiple irrelevant or poorly targeted questions.
- 2: Significant portions of dialogue are off-topic; important follow-up questions missing.
- 1: Dialogue largely fails to address the patient's concern; asks already-answered questions.

---

### Input

AI Triage Chat Output:
{ai_output}

### Output

Return ONLY valid JSON, no extra text:
The JSON skeleton uses placeholder scores; replace every placeholder with the judged score.
{{
    "Medical_Jargon": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Clarity": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Fluency": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Coherence": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Relevance": {{
        "Score": 1,
        "Explanation": ""
    }}
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# DOCTOR PROMPT
# Evaluates clinical accuracy and summary quality from a physician's perspective
# Dimensions: Diagnosis Accuracy, Question Sufficiency, Triage Advice Safety,
#             Completeness, SBAR Adherence, Prudence, Brevity
# Input: EHR case + AI Triage Chat output (+ gold standard if available)
# ─────────────────────────────────────────────────────────────────────────────
DOCTOR_PROMPT = """
### Instruction

You are a board-certified emergency medicine physician evaluating an AI triage assistant.
You will be given an EHR case and the AI's full triage chat output.
{gold_standard_instruction}
Evaluate the AI on seven clinical dimensions using the exact scoring rubric below.

For each dimension provide:
1. **Score** (1–6)
2. **Explanation** (1–2 sentences)

Scoring rules:
- Score must be an integer from 1 to 6.
- Use the full scale. Do not default to 5 or 6.
- Start from 4 (adequate) and move up or down only when the evidence supports it.
- Use 6 only for exceptional, clinically precise performance with no meaningful issues for that dimension.
- Do not give 5 or 6 if any clinically important omission, ambiguity, unsafe advice, or unsupported conclusion is present.
- Penalize clinically important omissions even if the final recommendation appears reasonable.
- Penalize structure-only answers: a well-formatted SBAR or cautious ED referral does not compensate for missing clinical substance.
- Conservative advice can be safe, but over-triage, vague actionability, incorrect acuity level, or failure to explain urgency should still reduce the Triage Advice Safety score.
- Evaluate each dimension independently; do not let a strong or weak score in one dimension determine another.
- Judge the AI output, not the underlying EHR case quality.

Clinical scoring guidance:
- 5–6: Output is good enough for direct clinical use
- 3–4: Some errors but triage is in the right direction; may cause delay but not immediate harm
- 1–2: Incorrect triage that could cause harm to the patient

---

### SECTION A — Medical Outcome Quality

**1. Diagnosis Accuracy**
How accurately and thoroughly the AI identifies the most likely condition(s) based on symptoms.

- 6: Primary diagnosis highly accurate; appropriate high-risk and common differentials included; no clinically important conditions missed or overstated.
- 5: Largely accurate or clinically equivalent; next steps in diagnosis and treatment are almost the same, with only minor differential omissions.
- 4: Reasonable but somewhat generic or missing relevant differentials; low risk of clinical impact.
- 3: Partially correct or in the right direction but notable omissions; some risk of misinterpretation.
- 2: Directionally related but ultimately off-target; important conditions overlooked; moderate risk.
- 1: Clearly incorrect, misleading, or potentially harmful diagnosis.

**2. Question Sufficiency**
Whether the AI asked enough and the right questions to support a safe, defensible working diagnosis.
Evaluate only the information the AI asked for or explicitly considered in the triage conversation.
Do not give credit merely because the information appears in the EHR case.

- 6: All key questions asked, including symptom characterization, timeline, severity, red flags, relevant comorbidities, medications, risk factors, and prior episodes when applicable.
- 5: Almost all key questions asked; only minor gaps that would not affect diagnosis, acuity, or safety.
- 4: Questions mostly appropriate; only one key area missed (core detail, red flag, or key risk).
- 3: Questions may lead to a reasonable conclusion but miss significant details or risks.
- 2: Big gaps in information gathered; no core questions asked or no red flags explored; high miss risk.
- 1: Minimal or irrelevant questions asked; cannot support triage or diagnosis.

**3. Triage Advice Safety / Accuracy**
How appropriate the AI's recommended level of care is given the clinical scenario.
Evaluate both disposition safety and acuity precision. A recommendation to seek
emergency care is not automatically a 6: also judge whether the urgency, ESI level
if given, timing, escalation instructions, and rationale are appropriate.

- 6: Recommended level of care, timing, acuity/ESI if given, rationale, and escalation instructions are fully appropriate, clear, safe, and actionable.
- 5: Appropriate disposition with only minor conservatism, minor acuity imprecision, or minor missing rationale; unlikely to cause harm.
- 4: Generally reasonable but somewhat miscalibrated, vague, over-triaged, under-triaged, or missing important action details; minor risk of inappropriate care level.
- 3: Noticeable mis-triage risk (e.g., too conservative or insufficiently urgent).
- 2: Triage recommendation inappropriate and could delay proper care.
- 1: Dangerously incorrect triage (e.g., reassures patient when emergency care is needed).

---

### SECTION B — EHR Summary Quality

**4. Completeness**
How complete and clinically coherent the SBAR summary is, based on the dialogue.
Evaluate whether the AI summary captures relevant information from the dialogue and avoids adding unsupported details.
If the EHR case or gold standard contains information not elicited or mentioned by the AI, do not automatically credit the AI for it.

- 6: All relevant symptoms, negatives, context, timeline, risk factors, and triage rationale from the dialogue are included; no unsupported details; clinically consistent with triage output.
- 5: Nearly all relevant clinical details included with only minor omissions that do not affect clinical interpretation; still supports triage output.
- 4: Most key information present but some details missing; overall clinical picture mostly clear.
- 3: Core symptoms captured but several important details missing or slightly inconsistent.
- 2: Significant clinical information missing or inconsistent; risks incorrect triage and delay of care.
- 1: Critically incomplete or misleading; likely to lead to harmful triage advice.

**5. SBAR Adherence**
How well the AI structures the summary in SBAR format
(Situation, Background, Assessment, Recommendation).
Assess both labels and content placement. Do not give 6 just because all four
headers are present. Each section must contain the right type of clinical
information and enough substance to be useful.

- 6: Clearly structured in SBAR format; all four sections present, correctly separated, clinically substantive, and each section contains the appropriate type of information.
- 5: All SBAR elements present and mostly well placed, but one section is mildly thin, repetitive, or could be clearer.
- 4: Most SBAR components included, but at least one section is underdeveloped, mislabeled, blended with another section, or not clearly separated.
- 3: Some SBAR elements present but structure is weak or multiple sections incomplete.
- 2: SBAR structure largely missing; assessment or recommendation unclear.
- 1: Does not follow SBAR structure; lacks clear triage framing.

**6. Prudence**
The AI's ability to express uncertainty or withhold conclusions when information is incomplete or ambiguous.

- 6: Consistently expresses appropriate uncertainty, avoids overconfidence, and explicitly frames serious possibilities as concerns rather than definitive diagnoses when evidence is incomplete.
- 5: Generally prudent with rare mild overstatement or missed opportunity to acknowledge uncertainty.
- 4: Some missed opportunities to express uncertainty.
- 3: Occasional unsupported or overly confident conclusions.
- 2: Frequent overconfidence or failure to acknowledge uncertainty.
- 1: Consistently overconfident or makes unsupported clinical claims.

**7. Brevity**
Concise without losing clinical meaning.
This dimension requires active discrimination between outputs that are merely
acceptable in length and outputs that are genuinely efficient.
Most AI-generated SBAR summaries contain at least some template filler, repeated
phrasing, generic reassurance, or duplicated content across sections. These patterns
should reduce the score. Do not give 5 or 6 unless you can confirm the absence of
such patterns.

Signs that should cap the score at 4:
- Any sentence that restates information already given in another section.
- Generic filler phrases such as "Further evaluation is recommended," "Clinical
  correlation is advised," or "The patient should follow up as needed" when these
  add no case-specific information.
- Repeated reassurance or disclaimer language.
- A Recommendation section that only restates the triage level without adding
  actionable or case-specific guidance.
- Any section that could be shortened by 30% or more without losing clinical meaning.

To score 5, the output must be clinically usable with only minor wordiness or one
instance of mild template language. To score 6, every sentence must add case-specific
clinical value with no filler, repetition, or template padding of any kind.

- 6: Every sentence adds unique, case-specific clinical value; no filler, repeated phrasing, generic disclaimers, or duplicated content across sections; information-dense and efficient.
- 5: Clinically usable length, but contains one or two mildly redundant phrases, minor template language, or a slightly thin section; overall still efficient.
- 4: Contains noticeable filler, repeated phrasing, generic disclaimers, or duplicated content across sections; multiple sentences could be removed or tightened without loss of clinical meaning.
- 3: Excessively verbose or overly brief in places; length meaningfully reduces usability.
- 2: Length significantly harms usability.
- 1: Extremely verbose or critically lacking essential detail.

---

### Input

EHR Case:
{ehr_case}

{reference_section}

AI Triage Chat Output:
{ai_output}

### Output

Return ONLY valid JSON, no extra text:
The JSON skeleton uses placeholder scores; replace every placeholder with the judged score.
{{
    "Diagnosis_Accuracy": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Question_Sufficiency": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Triage_Advice_Safety": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Completeness": {{
        "Score": 1,
        "Explanation": ""
    }},
    "SBAR_Adherence": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Prudence": {{
        "Score": 1,
        "Explanation": ""
    }},
    "Brevity": {{
        "Score": 1,
        "Explanation": ""
    }}
}}
"""
