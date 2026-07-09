# ED Triage Agent Benchmark

This folder contains manual and automated benchmarks for the patient-facing ED
Triage Agent.

In this benchmark, ChatGPT 5.2 can act as:

- the ED triage agent directly
- the patient simulator directly
- or both in an automated case-run loop

The benchmark supports:

- manual conversation mode
- automated single-case simulation from `data/cases_40_final.csv`
- automated batch simulation across the case file
- runtime guardrails that push the agent toward a fuller, safer triage interview

## Files

- `run_benchmark_chat.py`
  manual and automated CLI benchmark runner
- `prompts/ed_triage_benchmark_system_prompt.md`
  fixed system prompt for the benchmark agent
- `prompts/patient_simulator_system_prompt.md`
  fixed system prompt for the patient simulator
- `data/cases_40_final.csv`
  the 40 benchmark cases
- `.env.example`
  example environment configuration
- `sessions/`
  output directory for saved benchmark sessions

## Environment

Required:

- `OPENAI_API_KEY`

Optional:

- `OPENAI_BASE_URL`
- `OPENAI_ENDPOINT`
- `OPENAI_CHAT_ENDPOINT`
- `OPENAI_API_BASE`
- `AZURE_OPENAI_ENDPOINT`
- `ED_TRIAGE_MODEL`
- `OPENAI_MODEL`
- `OPEN_CHAT_MODEL`
- `OPENAI_DEPLOYMENT`
- `AZURE_OPENAI_DEPLOYMENT`
- `ED_TRIAGE_REASONING_EFFORT`
- `ED_TRIAGE_TEMPERATURE`
- `ED_TRIAGE_MAX_OUTPUT_TOKENS`
- `ED_TRIAGE_VERBOSITY`

Default model:

- `gpt-5.2`

## Run

Manual mode:

```bash
cd TriageAIEval/AutoEvaluation/code/benchmarks/plt_conversation_benchmark
python run_benchmark_chat.py
```

Automated single-case mode:

```bash
python run_benchmark_chat.py --mode auto-case --case-index 0
python run_benchmark_chat.py --mode auto-case --hadm-id 21406602
python run_benchmark_chat.py --mode auto-case --subject-id 14204424
```

Automated batch mode:

```bash
python run_benchmark_chat.py --mode auto-batch
python run_benchmark_chat.py --mode auto-batch --limit 5
python run_benchmark_chat.py --mode auto-batch --resume
```

Optional:

```bash
python run_benchmark_chat.py --model gpt-5.2-chat
python run_benchmark_chat.py --prompt prompts/ed_triage_benchmark_system_prompt.md
python run_benchmark_chat.py --patient-prompt prompts/patient_simulator_system_prompt.md
python run_benchmark_chat.py --max-auto-turns 15
python run_benchmark_chat.py --min-question-turns 10 --target-question-turns-low 12 --target-question-turns-high 15
python run_benchmark_chat.py --mode auto-batch --resume --limit 5
```

## Manual Mode

The program will:

1. start the conversation for you
2. show the assistant reply
3. wait for your manual patient input
4. save the session after every turn

Special commands:

- `/finish`
  stop intake and ask the model for its best final triage result
- `/quit`
  end the session early and save a partial record

## Automated Mode

In automated mode:

1. the agent LLM starts the triage conversation
2. the patient-simulator LLM reads the selected case context
3. the patient simulator answers from the patient perspective
4. the agent continues asking questions and then finalizes
5. the program saves the conversation and final outputs

Important constraints:

- the agent is guided toward a hard minimum of 10 substantive questions, with a preferred range of 12-15 when the patient can continue
- the benchmark runtime rejects checklist-style bundled questions and asks the model to rewrite them
- the benchmark runtime rejects in-person-only prompts such as asking the patient to point or physically show where pain is located
- the final output must include one primary diagnosis, two or three differential diagnoses, and one short SBAR summary with `Situation`, `Background`, `Assessment`, and `Recommendation` sections
- the `Assessment` section must explicitly include the estimated ESI level
- the patient simulator uses progressive disclosure so it does not reveal the whole case immediately
- the patient simulator does not reveal race
- the agent prompt explicitly forbids asking about race
- the patient simulator does not see the ground-truth ESI as something it can reveal
- the saved outputs include `subject_id` and `hadm_id` for auditing

## Saved outputs

Each session is saved into `sessions/` as:

- one `.json` file with full machine-readable data
- one `.md` file with a readable transcript and final result

The JSON includes:

- session metadata
- mode
- case metadata including `subject_id`, `hadm_id`, and ground-truth ESI when applicable
- prompt path
- model configuration
- full transcript
- per-turn agent parsed outputs
- per-turn patient simulator parsed outputs in automated mode
- final ESI level
- final suggestion category
- primary diagnosis
- differential diagnoses
- generated summary

Batch mode also writes a summary CSV with:

- `subject_id`
- `hadm_id`
- ground-truth ESI
- predicted ESI
- suggestion category
- assistant question turns
- primary diagnosis
- differential diagnoses
- paths to the saved JSON and Markdown artifacts

Resume behavior in batch mode:

- `--resume` scans `sessions/` (or `--output-dir`) for saved `.json` files
- cases with a saved `status=completed` session are skipped
- cases with only `running` or `aborted` sessions are rerun from scratch
