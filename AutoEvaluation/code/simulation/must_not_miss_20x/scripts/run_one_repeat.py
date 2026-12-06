#!/usr/bin/env python3
"""Execute one authorized cohort repeat with unchanged source and API tracing."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# AutoEvaluation/code: the PLT and rPLT pipelines released in this repository.
SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parents[2]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--pipeline', choices=['PLT', 'rPLT'], required=True)
    p.add_argument('--repeat', type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.repeat <= 20:
        raise ValueError('Repeat must be in 1..20')
    exp = args.experiment
    manifest = json.loads((exp / 'experiment_manifest.json').read_text())
    if manifest.get('input_selection_confirmed') is not True:
        raise RuntimeError('Input selection is not confirmed; no simulation was started')
    if manifest.get('user_authorized_models') != {'PLT': 'gpt-5.2-chat', 'rPLT': 'gpt-5.2-chat'}:
        raise RuntimeError('Both pipelines must request the authorized gpt-5.2-chat deployment')
    # API credentials are read from the process environment by the pipelines.
    phase8 = Path(manifest.get('phase8_root') or os.environ['TRIAGE_RPLT_EVAL_ARTIFACT_ROOT'])
    raw, matrix = Path(manifest['raw_cases']), Path(manifest['model_input'])
    if any(not path.resolve().is_relative_to(exp.resolve()) for path in (raw, matrix)):
        raise RuntimeError('Prepared inputs must belong to this independent experiment')
    for path, expected in [(raw, manifest['raw_cases_sha256']), (matrix, manifest['model_input_sha256'])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    repeat_root = exp / f'runs/{args.pipeline}_20x/repeat_{args.repeat:02d}'
    repeat_root.mkdir(parents=True, exist_ok=True)
    state_dir = exp / 'status'
    state_dir.mkdir(exist_ok=True)
    state_file = state_dir / f'{args.pipeline}_repeat_{args.repeat:02d}.json'
    state = {'pipeline': args.pipeline, 'repeat': args.repeat, 'status': 'RUNNING',
             'started_utc': now(), 'job_id': os.environ.get('SLURM_JOB_ID'),
             'array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'),
             'requested_deployment': 'gpt-5.2-chat', 'output_root': str(repeat_root)}
    state_file.write_text(json.dumps(state, indent=2) + '\n')
    os.environ['CASES_40_20X_REPEAT'] = str(args.repeat)
    os.environ['CASES_40_20X_PIPELINE'] = args.pipeline
    if args.pipeline == 'PLT':
        source = CODE_ROOT / 'benchmarks/plt_conversation_benchmark/run_benchmark_chat.py'
        forwarded = ['--mode', 'auto-batch', '--cases-csv', str(raw), '--output-dir', str(repeat_root),
                     '--model', 'gpt-5.2-chat', '--max-auto-turns', '16', '--min-question-turns', '10',
                     '--target-question-turns-low', '12', '--target-question-turns-high', '16', '--resume']
    else:
        source = CODE_ROOT / 'simulation/vignette_40_case_20x/scripts/run_rplt_conversation_pipeline.py'
        forwarded = ['--model-input-csv', str(matrix), '--raw-case-csv', str(raw), '--phase8-root', str(phase8),
                     '--rare-agent-script', str(CODE_ROOT / 'simulation/rare_cases/scripts/run_rare_cases_agent_pipeline.py'),
                     '--output-root', str(repeat_root), '--limit', '12', '--llm-model', 'gpt-5.2-chat',
                     '--stop-after', 'diagnosis', '--llm-request-interval-seconds', '8',
                     '--rate-limit-cooldown-seconds', '90', '--llm-max-retries', '8', '--resume']
    trace_script = 'trace_pipeline_v2.py'
    state['trace_script'] = trace_script
    state['trace_script_sha256'] = hashlib.sha256((SCRIPT_DIR / trace_script).read_bytes()).hexdigest()
    cmd = [sys.executable, str(SCRIPT_DIR / trace_script), '--pipeline-script', str(source),
           '--metadata-path', str(repeat_root / 'api_metadata.jsonl'), '--', *forwarded]
    rc = subprocess.call(cmd, env=os.environ.copy())
    state['pipeline_exit_code'] = rc
    if rc == 0:
        if args.pipeline == 'PLT':
            validation = [sys.executable, str(SCRIPT_DIR / 'validate_plt_outputs.py'),
                '--cases-csv', str(raw), '--output-root', str(exp / 'runs/PLT_20x'),
                '--repeat-start', str(args.repeat), '--repeat-end', str(args.repeat),
                '--expected-model', 'gpt-5.2-chat', '--result', str(state_dir / f'PLT_validation_{args.repeat:02d}.json')]
        else:
            validation = [sys.executable, str(SCRIPT_DIR / 'validate_rplt_repeat.py'), '--repeat-root', str(repeat_root),
                '--model-input', str(matrix), '--expected-model', 'gpt-5.2-chat',
                '--expected-returned-model', manifest.get('provider_identifiers_from_probes', {}).get('rPLT', 'gpt-chat-latest'),
                '--output', str(state_dir / f'rPLT_validation_{args.repeat:02d}.json')]
        vrc = subprocess.call(validation, env=os.environ.copy())
        state['validation_exit_code'] = vrc
        state['status'] = 'COMPLETE' if vrc == 0 else 'COMPLETE_NEEDS_REVIEW'
    else:
        state['status'] = 'FAILED'
    state['finished_utc'] = now()
    state_file.write_text(json.dumps(state, indent=2) + '\n')
    state_file.chmod(0o600)
    print(json.dumps(state), flush=True)
    return rc if rc else state.get('validation_exit_code', 0)


if __name__ == '__main__':
    raise SystemExit(main())
