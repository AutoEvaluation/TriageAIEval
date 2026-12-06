#!/usr/bin/env python3
"""Classify recorded errors without displaying error or clinical text."""
import argparse
from collections import Counter
import json
from pathlib import Path


def error_strings(value, inside=False):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from error_strings(item, inside or key in {'error', 'exception', 'error_message'})
    elif isinstance(value, list):
        for item in value:
            yield from error_strings(item, inside)
    elif inside and isinstance(value, str):
        yield value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repeat-root', type=Path, required=True)
    args = p.parse_args()
    out = []
    for path in sorted(args.repeat_root.glob('*.json')):
        try:
            session = json.loads(path.read_text())
        except ValueError:
            continue
        errors = list(error_strings(session))
        if errors:
            labels = Counter()
            for message in errors:
                low = message.lower()
                matches = [word for word in ['content_filter', 'content filtering', 'reasoning', 'verbosity',
                    'temperature', 'schema', 'rate_limit', 'timeout', 'validation'] if word in low]
                labels.update(matches or ['other_recorded_error'])
            out.append({'session_status': session.get('status'), 'error_strings_count': len(errors),
                        'categories': dict(labels), 'final_result_present': bool(session.get('final_result'))})
    print(json.dumps({'recorded_error_classification': out}))


if __name__ == '__main__':
    main()
