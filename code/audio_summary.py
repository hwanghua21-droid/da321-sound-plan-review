"""Summarise the audio measurement: which side is the released sound on, at the start and the end?

Input: results/audio_endpoints.csv, one line per checked row with the side measured by code/alc1_itd.py
(GCC-PHAT time difference between the two channels, first / last 1.0 s of the released file;
'R'/'L' if |delay| >= 0.06 ms, 'C' if smaller, 'U' if fewer than three audible frames).

The rules below were fixed before any BEWO audio was measured (prereg: alc1/audit_sampling_plan.md):
  G2  the method may be used only if, on unflagged rows, the measured side agrees with caption and path
      at >= 90% of judged endpoints (orientation of the channels decided on these rows only);
  band  "audio follows the position data" if p >= 0.8 and the 95% Clopper-Pearson lower bound >= 0.6.

Usage: python code/audio_summary.py data/DATA_AudioCaps_Moving_test.jsonl data/DATA_AudioCaps_Moving_val.jsonl \
           results/audio_endpoints.csv results/audio_summary.json
"""
import csv, json, sys
from collections import Counter
sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
from da321_rules import read_split, code_side, angle_side
from scipy.stats import beta

FLIP = {'L': 'R', 'R': 'L', 'C': 'C', 'U': 'U', '': ''}
G2_PASS, BAND_P, BAND_LO = 0.90, 0.80, 0.60


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return [round(float(lo), 4), round(float(hi), 4)]


def classify(r, meas):
    """Use only the endpoints where caption and path disagree."""
    E = [e for e in (0, 1) if r['sv'][e] is True]
    hs = [meas[e] for e in E]
    if any(h in ('', None) for h in hs):
        return 'missing'
    cs = [angle_side(a) for a in r['angles']]
    if all(h == cs[e] for h, e in zip(hs, E)) and all(cs[e] in 'LR' for e in E):
        return 'follows_coords'
    if all(h == code_side(r['codes'][e]) for h, e in zip(hs, E)):
        return 'follows_caption'
    return 'undetermined'


def tally(classes):
    c = Counter(classes); n = len(classes)
    return {'n': n, **{x: {'k': c[x], 'p': round(c[x] / n, 4) if n else None, 'ci95': cp(c[x], n)}
                       for x in ('follows_coords', 'follows_caption', 'undetermined')}}


if __name__ == '__main__':
    test_p, val_p, meas_p, out_p = sys.argv[1:5]
    rows = {(r['split'], r['i']): r for p, s in ((test_p, 'test'), (val_p, 'val')) for r in read_split(p, s) if r['eligible']}
    meas = {}
    for m in csv.DictReader(open(meas_p, encoding='utf-8')):
        meas[(m['split'], int(m['row']))] = [m['start_side'], m['end_side']]

    def control(flip):
        hit = tot = ctr = opp = nj = 0
        for k, r in rows.items():
            if r['conflict']:
                continue
            for e in (0, 1):
                cs = code_side(r['codes'][e])
                if cs == 'C' or angle_side(r['angles'][e]) != cs:
                    continue
                s = meas.get(k, ['', ''])[e]
                s = FLIP[s] if flip else s
                if s in ('U', ''):
                    nj += 1; continue
                tot += 1; hit += s == cs; ctr += s == 'C'; opp += s not in (cs, 'C')
        return hit, tot, ctr, opp, nj

    d, f = control(False), control(True)
    flip = f[0] > d[0]
    hit, tot, ctr, opp, nj = f if flip else d
    oriented = {k: [FLIP[s] for s in v] if flip else v for k, v in meas.items()}
    cls = {k: classify(r, oriented.get(k, ['', ''])) for k, r in rows.items() if r['conflict']}
    clear = {k for k, r in rows.items() if r['conflict'] and
             all(angle_side(r['angles'][e]) != 'C' for e in (0, 1) if r['sv'][e] is True)}
    clips = {}
    for k in sorted(clear):
        clips.setdefault(rows[k]['clip'], cls[k])     # first row of each source clip
    out = {
        'stage': 'full', 'estimator': 'code/audio/alc1_itd.py (GCC-PHAT, first/last 1.0 s, unmodified)',
        'itd_rows_read': {'ok': sum(1 for k in rows if k in meas)},
        'control_rows_with_estimate': sum(1 for k, r in rows.items() if not r['conflict'] and k in meas),
        'orientation': 'flipped' if flip else 'documented',
        'orientation_hits_documented_vs_flipped': [d[0], f[0]],
        'G2': {'agree': hit, 'endpoints': tot, 'rate': round(hit / tot, 4), 'ci95': cp(hit, tot), 'estimated_centre': ctr,
               'opposite_side': opp, 'not_judged_U_or_missing': nj, 'threshold': G2_PASS, 'pass': hit / tot >= G2_PASS},
        'bands': f'p >= {BAND_P} and 95% Clopper-Pearson lower >= {BAND_LO}, at row and clip level',
        'conflict_clear_rows': tally([cls[k] for k in clear]),
        'conflict_clear_clips': tally(list(clips.values())),
        'conflict_boundary_rows': tally([c for k, c in cls.items() if k not in clear]),
        'conflict_all_rows': tally(list(cls.values())),
        'by_split_clear_rows': {s: tally([cls[k] for k in clear if k[0] == s]) for s in ('test', 'val')},
        'row_class': {f'{k[0]}:{k[1]}': c for k, c in cls.items()}}
    t = out['conflict_clear_rows']['follows_coords']; tc = out['conflict_clear_clips']['follows_coords']
    out['verdict'] = ('A_AUDIO_FOLLOWS_COORDINATES' if out['G2']['pass'] and t['p'] >= BAND_P and t['ci95'][0] >= BAND_LO
                      and tc['p'] >= BAND_P and tc['ci95'][0] >= BAND_LO else 'C_MIXED_OR_INCONCLUSIVE')
    json.dump(out, open(out_p, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('orientation', 'G2', 'verdict')}, indent=1))
    print('clear rows', {x: out['conflict_clear_rows'][x]['k'] for x in ('follows_coords', 'follows_caption', 'undetermined')})
