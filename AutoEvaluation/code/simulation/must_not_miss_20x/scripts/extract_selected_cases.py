#!/usr/bin/env python3
"""Read-only, streaming extraction of the 12 authorized MIMIC case records.

Run on a compute node with access to the credentialed MIMIC-IV extracts. Uses only the Python standard library.
No clinical text is printed. Source CSVs are not modified.
"""
import csv
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import socket
import sys
import time

csv.field_size_limit(sys.maxsize)
# Restricted MIMIC-IV extracts; set both variables before running.
BASE = pathlib.Path(os.environ['TRIAGE_MIMIC_CASESELECTION_DIR'])
TRIAGE = pathlib.Path(os.environ['TRIAGE_MIMIC_ED_TRIAGE_CSV'])

def norm(value):
    return str(value or '').strip().removesuffix('.0')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main(selection_path, output_path):
    started = time.time()
    selection = json.loads(pathlib.Path(selection_path).read_text())
    requested = selection['cases']
    hadms = {norm(c['hadm_id']) for c in requested}
    stays = {norm(c['ed_stay_id']) for c in requested}
    assert len(hadms) == len(requested) == 12
    cases = {norm(c['hadm_id']): {
        'selection_metadata': c,
        'encounter_rows': [], 'discharge_note_rows': [],
        'hospital_diagnosis_rows': [], 'ed_diagnosis_rows': [],
        'ed_triage_rows': []
    } for c in requested}
    stay_to_hadm = {norm(c['ed_stay_id']): norm(c['hadm_id']) for c in requested}
    source_audits = []

    def stream(path, key, accepted, consume):
        stat = path.stat()
        opener = gzip.open if path.name.endswith('.gz') else open
        scanned = matched = 0
        with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames
            for row in reader:
                scanned += 1
                match_key = norm(row.get(key))
                if match_key in accepted:
                    consume(row, match_key)
                    matched += 1
        audit = {'path': str(path), 'size_bytes': stat.st_size,
                 'mtime_epoch': stat.st_mtime, 'csv_headers': headers,
                 'rows_scanned': scanned, 'rows_matched': matched,
                 'match_column': key}
        source_audits.append(audit)
        print(json.dumps({'source': path.name, 'scanned': scanned, 'matched': matched}), flush=True)

    for name, field in [
        ('encounter_level_metric_clean.csv', 'encounter_rows'),
        ('discharge.csv', 'discharge_note_rows'),
        ('diagnoses_icd.csv.gz', 'hospital_diagnosis_rows'),
    ]:
        stream(BASE / name, 'hadm_id', hadms,
               lambda row, key, f=field: cases[key][f].append(row))
    stream(BASE / 'diagnosis.csv.gz', 'stay_id', stays,
           lambda row, key: cases[stay_to_hadm[key]]['ed_diagnosis_rows'].append(row))
    stream(TRIAGE, 'stay_id', stays,
           lambda row, key: cases[stay_to_hadm[key]]['ed_triage_rows'].append(row))

    diagnosis_keys = {(norm(row.get('icd_code')), norm(row.get('icd_version')))
                      for case in cases.values()
                      for field in ['hospital_diagnosis_rows', 'ed_diagnosis_rows']
                      for row in case[field]}
    dictionary_rows = []
    # Dictionary is small; stream by code then filter exact version below.
    stream(BASE / 'd_icd_diagnoses.csv.gz', 'icd_code', {c for c, v in diagnosis_keys},
           lambda row, key: dictionary_rows.append(row)
           if (key, norm(row.get('icd_version'))) in diagnosis_keys else None)
    dictionary = {(norm(r['icd_code']), norm(r['icd_version'])): r for r in dictionary_rows}
    checks = []
    for key, case in cases.items():
        expected = case['selection_metadata']
        for field in ['hospital_diagnosis_rows', 'ed_diagnosis_rows']:
            for row in case[field]:
                match = dictionary.get((norm(row.get('icd_code')), norm(row.get('icd_version'))))
                row['dictionary_long_title'] = match.get('long_title') if match else None
        subject_matches = all(norm(row.get('subject_id')) == norm(expected['subject_id'])
                              for field in ['encounter_rows', 'discharge_note_rows', 'hospital_diagnosis_rows', 'ed_diagnosis_rows', 'ed_triage_rows']
                              for row in case[field] if row.get('subject_id'))
        check = {'hadm_id': key, 'encounter_count': len(case['encounter_rows']),
                 'discharge_note_count': len(case['discharge_note_rows']),
                 'hospital_diagnosis_count': len(case['hospital_diagnosis_rows']),
                 'ed_diagnosis_count': len(case['ed_diagnosis_rows']),
                 'ed_triage_count': len(case['ed_triage_rows']),
                 'all_subject_ids_match_selection': subject_matches,
                 'master_stay_ids_match_selection': all(norm(r['stay_id']) == norm(expected['ed_stay_id']) for r in case['encounter_rows'])}
        case['extraction_checks'] = check
        checks.append(check)
    result = {
        'schema_version': '1.0',
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'execution': {'host': socket.gethostname(), 'slurm_job_id': os.getenv('SLURM_JOB_ID'),
                      'python_version': sys.version, 'elapsed_seconds': round(time.time() - started, 3)},
        'scope': 'Only the 12 selected admissions; raw source fields preserved without clinical interpretation. Do not pass complete source records to Patient Simulator.',
        'selection_source': selection['selection_source'],
        'selection_file_sha256': digest(selection_path),
        'extraction_script_sha256': digest(__file__),
        'source_audits': source_audits,
        'matched_icd_dictionary_rows': dictionary_rows,
        'cases': list(cases.values()),
    }
    destination = pathlib.Path(output_path)
    temporary = destination.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    temporary.chmod(0o600)
    temporary.replace(destination)
    print(json.dumps({'completed': True, 'n_cases': len(cases), 'checks': checks,
                      'output_bytes': destination.stat().st_size, 'output_sha256': digest(destination)}), flush=True)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: extract_selected_cases.py selection.json output.json')
    main(sys.argv[1], sys.argv[2])
