"""Evaluate a completed S26 ABBA capture. Exit 0 for follow-up, 1 to keep
opt-in, 2 for invalid evidence. Run after the device runner restores the APK.
"""
import json
import sys
from pathlib import Path

ORDER = ('0-0', '1-1', '2-1', '3-0')
METRICS = ('tps', 'cpu_ms_token', 'read_mib_token', 'elapsed')


def evaluate(root, expected):
    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    runs = [r for r in rows('results.jsonl') if not r['run'].endswith('-warm')]
    if [r['run'] for r in runs] != list(ORDER):
        raise ValueError('incomplete or unexpected ABBA order')
    samples = rows('conditions.jsonl')
    starts = []
    for r in runs:
        label = r['run']
        if (r['sha256'] != expected or r['count'] != 256 or
                r['generated'] != 256 or r['prefix'] != 1024):
            raise ValueError('stop on output or prefix mismatch ' + label)
        states = [s['state'] for s in samples if s['run'] == label]
        if len(states) < 2:
            raise ValueError('missing scheduler evidence ' + label)
        for state in states:
            for group in ('freezer:/', 'cpuset:/top-app', 'cpu:/top-app'):
                if not any(line.endswith(':' + group) for line in state):
                    raise ValueError('repeat pair after scheduling change ' + label)
        fields = dict(line.strip().split(': ', 1) for line in states[0] if ': ' in line)
        starts.append((fields['Thermal Status'], int(fields['temperature'])))

    deltas = []
    for a, b in ((0, 1), (3, 2)):
        if starts[a][0] != starts[b][0] or abs(starts[a][1] - starts[b][1]) > 10:
            raise ValueError('repeat thermally unmatched pair ' + ORDER[a])
        deltas.append({k: 100 * (runs[b][k] / runs[a][k] - 1) for k in METRICS})
    advance = all(d['tps'] > 0 and d['elapsed'] < 0 for d in deltas)
    return dict(decision='full_pair' if advance else 'keep_opt_in',
                starts=starts, runs=runs, percent_on_vs_off=deltas)


if __name__ == '__main__':
    try:
        report = evaluate(Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip())
    except (OSError, KeyError, IndexError, ValueError, TypeError, ZeroDivisionError) as error:
        print(json.dumps(dict(decision='invalid', reason=str(error))))
        sys.exit(2)
    print(json.dumps(report))
    sys.exit(int(report['decision'] != 'full_pair'))
