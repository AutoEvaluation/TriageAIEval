#!/usr/bin/env python3
"""Apply reviewed, exact source-text edits into a separate patient input view."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PATCH_FILES = ['cases_01_04_patient_knowledge_edits.json',
               'cases_05_08_patient_knowledge_edits.json',
               'cases_09_12_patient_knowledge_edits.json']
ALLOWED = {'HPI', 'Past Medical History', 'Past Surgical History', 'Family History'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def private_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    path.chmod(0o600)


def main():
    source = ROOT / 'inputs/page_verbatim_cases_12.csv'
    source_hash = sha(source)
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    originals = {row['Case ID']: dict(row) for row in rows}
    by_id = {row['Case ID']: row for row in rows}
    covered, changes, uncertainties = set(), [], []
    for filename in PATCH_FILES:
        patch = json.loads((ROOT / 'review' / filename).read_text())
        for case in patch['cases']:
            case_id = case['case_id']
            assert case_id not in covered and case_id in by_id
            covered.add(case_id)
            row = by_id[case_id]
            assert str(case['hadm_id']) == row['HADM ID']
            for index, edit in enumerate(case['edits'], 1):
                column, old, new = edit['column'], edit['old_text'], edit['new_text']
                assert column in ALLOWED and old and row[column].count(old) == 1, (case_id, column, index)
                # New clinical words are forbidden: edits only retain or remove
                # source words. Exact sequential matching additionally guards
                # against applying an edit to the wrong case or field.
                old_words = Counter(w for w in re.findall(r"\w+", old.lower()) if w not in {'a','an','the'})
                new_words = Counter(w for w in re.findall(r"\w+", new.lower()) if w not in {'a','an','the'})
                assert not (new_words-old_words), (case_id, 'new words introduced', new_words-old_words)
                row[column] = row[column].replace(old, new, 1)
                changes.append({'case_id': case_id, 'hadm_id': row['HADM ID'],
                    'column': column, 'old_text': old, 'new_text': new,
                    'reason': edit['reason'], 'category': edit['category'],
                    'patch_file': filename, 'exact_unique_match': True,
                    **({'source_evidence': edit['source_evidence']} if edit.get('source_evidence') else {})})
            uncertainties.append({'case_id': case_id, 'items': case.get('uncertainties', [])})
    assert covered == set(by_id) and len(rows) == 12
    for row in rows:
        assert row['HPI'].strip()
        for column in columns:
            if column not in ALLOWED:
                assert row[column] == originals[row['Case ID']][column]
    target = ROOT / 'inputs/cases_12.csv'
    # The unchanged PLT loader reads UTF-8 rather than UTF-8-SIG. A BOM would
    # become part of the first HADM ID header and silently blank those IDs.
    with target.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    target.chmod(0o600)
    patient_cases, references = [], []
    reference_page = json.loads((ROOT/'source/cases_page_reference.json').read_text())
    page_by_id = {c['case_id']: c['source_fields'] for c in reference_page['cases']}
    for row in rows:
        patient_cases.append({'case_id': row['Case ID'], 'patient_context': {
            'age': int(row['Age']), 'gender': row['Gender'],
            'pain_score': int(row['Pain Score']) if row['Pain Score'] else None,
            'chief_complaint': row['Chief Complaint'], 'hpi': row['HPI'],
            'past_medical_history': row['Past Medical History'],
            'past_surgical_history': row['Past Surgical History'], 'family_history': row['Family History']}})
        references.append({'case_id': row['Case ID'], 'subject_id': int(row['Subject ID']),
            'hadm_id': int(row['HADM ID']), 'ed_stay_id': int(row['ED Stay ID']),
            'recorded_esi': int(row['ESI Level']), 'source_page_fields': page_by_id[row['Case ID']]})
    policy = {'user_authorized_derived_input': True,
        'T0': 'Current ED triage; patient-reportable symptoms, established prior history and explicitly disclosed information',
        'boundary': 'Current/future diagnosis, objective results, clinician observations and post-triage care are reference-only. Prior technical test details without documented patient disclosure are also withheld; established diseases, procedures and experienced symptoms remain.',
        'original_page_preserved': True, 'prompts_models_and_pipeline_algorithms_modified': False,
        'new_patient_facts_added': False, 'gold_labels_added_to_patient_context': False,
        'both_pipelines_use_same_derived_csv': True,
        'family_history': 'Retained in CSV/JSON; existing PLT seven-field context and original rPLT feature route are unchanged'}
    private_json(ROOT/'inputs/patient_simulator_input.json', {'policy': policy, 'cases': patient_cases})
    private_json(ROOT/'inputs/reference_only.json', {'not_patient_input': True, 'cases': references})
    private_json(ROOT/'review/patient_knowledge_change_log.json', {'policy': policy,
        'source_raw_sha256': source_hash, 'derived_raw_sha256': sha(target),
        'change_count': len(changes), 'changes': changes, 'uncertainties': uncertainties})
    with (ROOT/'review/patient_knowledge_change_log.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['case_id','hadm_id','column','old_text','new_text','reason','category'])
        writer.writeheader()
        writer.writerows({k:v for k,v in c.items() if k in writer.fieldnames} for c in changes)
    log_lines = ['Patient knowledge input changes', '', 'Source Cases page remains unchanged.',
                 'The following excerpts are withheld from or minimally edited in the separate simulator input.', '']
    for i, item in enumerate(changes, 1):
        log_lines.extend([f"{i}. {item['case_id']} / HADM {item['hadm_id']} / {item['column']}",
                          'Source excerpt:', item['old_text'], 'Retained replacement:',
                          item['new_text'] or '[Reference-only; not supplied to simulator]',
                          'Reason: '+item['reason'], ''])
    (ROOT/'review/patient_knowledge_change_log.txt').write_text('\n'.join(log_lines), encoding='utf-8')
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'cases': 12,
        'edit_count': len(changes), 'cases_with_edits': len({c['case_id'] for c in changes}),
        'edit_counts_by_case': dict(Counter(c['case_id'] for c in changes)),
        'edit_counts_by_field': dict(Counter(c['column'] for c in changes)),
        'no_new_clinical_words_or_facts_introduced': True, 'all_unedited_fields_unchanged': True,
        'source_raw_preserved': sha(source) == source_hash, 'source_raw_sha256': source_hash,
        'derived_raw_sha256': sha(target), 'formal_simulation_started': False,
        'source_html_sha256': sha(ROOT/'source/cases_page.html')}
    private_json(ROOT/'review/patient_knowledge_preflight_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
