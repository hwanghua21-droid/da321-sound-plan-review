"""Build the dashboard page (index.html) from the result files.

Usage:
    python code/build_dashboard.py data/DATA_AudioCaps_Moving_test.jsonl data/DATA_AudioCaps_Moving_val.jsonl \
        results/analysis.json results/audio_summary.json results/audio_endpoints.csv results/audio_tracks.json \
        data/recorded_results.json dashboard/template.html index.html

The page is one self-contained HTML file (no network needed). Its data sit in <script id="payload">;
this script rebuilds that block and leaves the page code (template.html) unchanged.
Stops unless the rule reproduces 57 of 653 (test) and 24 of 356 (validation).
"""
import csv, json, math, re, sys, datetime
sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
from da321_rules import read_split, code_side, angle_side, ang_diff, expected_delay, mics, NOMINAL, PATH


def num(x, t=float):
    return None if x in ('', None) else t(x)


def row_type(r):
    ts = []
    for e in (0, 1):
        if r['sv'][e] is not True:
            continue
        ls, cs = code_side(r['label'][e]), code_side(r['codes'][e])
        ts.append('label_front' if ls == 'C' else ('label_opposite' if ls != cs else 'label_same_angle_crossed'))
    if not ts:
        return None
    return 'label_opposite' if 'label_opposite' in ts else ('label_front' if 'label_front' in ts else 'label_same_angle_crossed')


def main(test_p, val_p, analysis_p, audio_p, meas_p, tracks_p, recorded_p, template_p, out_p):
    A = json.load(open(analysis_p)); AU = json.load(open(audio_p)); REC = json.load(open(recorded_p))
    tracks = json.load(open(tracks_p))
    meas = {(m['split'], int(m['row'])): m for m in csv.DictReader(open(meas_p, encoding='utf-8'))}
    for s, (k, n) in {'test': (57, 653), 'val': (24, 356)}.items():
        f = A['results'][s]['funnel']
        if (f['conflict_rows'], f['eligible_rows']) != (k, n):
            sys.exit(f'STOP: {s} does not reproduce {k} of {n}')
    rows = []
    for p, s in ((test_p, 'test'), (val_p, 'val')):
        for r in read_split(p, s):
            if not r['eligible']:
                continue
            m = meas[(s, r['i'])]
            sp = PATH.search(r['caption']).span()
            p0, p1 = r['start'], r['end']
            m1, m2 = mics(r['micro_pos'])
            cls = AU['row_class'].get(f"{s}:{r['i']}")
            row = {'s': s, 'i': r['i'], 'clip': r['clip'], 'an': r['audio_name'], 'cap': r['caption'], 'sp': list(sp),
                   'cc': list(r['codes']), 'lc': r['label'], 'cs': [code_side(c) for c in r['codes']],
                   'ang': [round(a, 1) for a in r['angles']], 'sv': [1 if v is True else 0 for v in r['sv']],
                   'cf': int(r['conflict']), 'rt': row_type(r),
                   'cl': int(r['conflict'] and all(angle_side(r['angles'][e]) != 'C' for e in (0, 1) if r['sv'][e] is True)),
                   'g': r['group'],
                   'be': round(sum(ang_diff(NOMINAL[c], a) for c, a in zip(r['codes'], r['angles'])) / 2, 2),
                   'ex': [round(1e3 * expected_delay(q, r['micro_pos']), 4) for q in (p0, p1)],
                   'd': round(math.dist(m1, m2), 4), 'spd': r['speed'],
                   'tm': [num(m['start_delay_ms']), num(m['end_delay_ms'])],
                   'ts': [m['start_side'], m['end_side']], 'fr': [num(m['start_frames'], int), num(m['end_frames'], int)]}
            if cls is not None:
                row['ac'] = cls
            row['tk'] = tracks[f'{s}:{r["i"]}']
            row['ps'] = A['predict'][s]['scores_m1'][str(r['i'])]
            rows.append(row)
    predict = {'train': A['predict']['train']}
    for s in ('test', 'val'):
        P = {k: v for k, v in A['predict'][s].items() if k != 'scores_m1'}
        P['models'] = dict(P['models'])
        P['models']['M2 words'] = REC['predict'][s]['M2 words']
        predict[s] = P
    audio = {k: v for k, v in AU.items() if k != 'row_class'}
    audio['posthoc_measured_vs_expected_delay_ms'] = REC['audio_posthoc_delay']
    payload = {'story': REC['story'], 'predict': predict,
               'meta': {'generated': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), **A['meta']},
               'results': A['results'], 'audio': audio, 'rows': rows}
    html = open(template_p, encoding='utf-8').read()
    blob = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    new, k = re.subn(r'(<script id="payload" type="application/json">).*?(</script>)',
                     lambda mm: mm.group(1) + blob + mm.group(2), html, count=1, flags=re.S)
    if k != 1:
        sys.exit('STOP: payload block not found in template')
    open(out_p, 'w', encoding='utf-8').write(new)
    print(f'wrote {out_p}: {len(rows)} rows, {len(new):,} bytes')


if __name__ == '__main__':
    main(*sys.argv[1:10])
