"""Recompute every number in the dashboard that comes from the annotation files.

Usage:
    python code/sp_analysis.py data/DATA_AudioCaps_Moving_test.jsonl data/DATA_AudioCaps_Moving_val.jsonl \
        data/train_path_table.json results/analysis.json

Stops unless the rule reproduces 57 of 653 flagged rows (test) and 24 of 356 (validation).
Bootstrap intervals resample source clips (several rows share one recording).
"""
import json, math, random, sys, hashlib
from collections import Counter, defaultdict
sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
from da321_rules import (read_split, code_side, angle_side, ang_diff, azimuth, expected_delay, side_violation,
                         NOMINAL, LO)

B, SEED = 10000, 20261112
EXPECTED = {'test': (57, 653), 'val': (24, 356)}


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def pct(k, n, d=4):
    return round(100 * k / n, d) if n else None


def clip_boot(rows, stat, seed=SEED, b=B):
    """Percentile interval of stat(rows) when source clips are resampled with replacement."""
    by = defaultdict(list)
    for r in rows:
        by[r['clip']].append(r)
    clips = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        s = [r for _ in clips for r in by[clips[rng.randrange(len(clips))]]]
        v = stat(s)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def baseline_error(r):
    """Caption-following rule: output the nominal angle of the caption word."""
    return sum(ang_diff(NOMINAL[c], a) for c, a in zip(r['codes'], r['angles'])) / 2


def analyse(all_rows):
    E = [r for r in all_rows if r['eligible']]
    C = [r for r in E if r['conflict']]
    N = [r for r in E if not r['conflict']]
    res = {}
    res['funnel'] = {
        'rows': len(all_rows), 'clips': len({r['clip'] for r in all_rows}),
        'eligible_rows': len(E), 'eligible_clips': len({r['clip'] for r in E}),
        'excluded_rows_by_reason': dict(Counter(r['reason'] for r in all_rows if not r['eligible'])),
        'conflict_rows': len(C), 'conflict_clips': len({r['clip'] for r in C}),
        'conflict_rate_pct': pct(len(C), len(E)),
        'conflict_rate_ci95_pct': [round(100 * x, 2) for x in clip_boot(E, lambda s: sum(r['conflict'] for r in s) / len(s))],
        'non_conflict_rows': len(N), 'non_conflict_clips': len({r['clip'] for r in N})}

    # what kind of disagreement: is the stored direction label itself on the other side, or only the angle?
    def etype(r, e):
        if r['sv'][e] is not True:
            return None
        ls, cs = code_side(r['label'][e]), code_side(r['codes'][e])
        if ls == 'C':
            return 'label_front'
        return 'label_opposite' if ls != cs else 'label_same_angle_crossed'
    rt = Counter()
    for r in C:
        ts = [etype(r, e) for e in (0, 1)]
        rt['label_opposite' if 'label_opposite' in ts else ('label_front' if 'label_front' in ts else 'label_same_angle_crossed')] += 1
    eps = Counter(etype(r, e) for r in C for e in (0, 1))
    res['conflict_types'] = {
        'rows_label_opposite': rt['label_opposite'], 'rows_label_front': rt['label_front'],
        'rows_label_same_angle_crossed': rt['label_same_angle_crossed'],
        'rows_clear_margin_15deg': sum(1 for r in C if all(angle_side(r['angles'][e]) != 'C' for e in (0, 1) if r['sv'][e] is True)),
        'rows_both_endpoints': sum(1 for r in C if r['sv'][0] is True and r['sv'][1] is True),
        'endpoints_label_opposite': eps['label_opposite'], 'endpoints_label_front': eps['label_front']}

    res['by_caption_group'] = {}
    for g in ('LO', 'MR', 'REST'):
        G = [r for r in E if r['group'] == g]
        k = sum(r['conflict'] for r in G)
        res['by_caption_group'][g] = {'rows': len(G), 'conflict_rows': k, 'rate_pct': pct(k, len(G))}
    res['category_mismatch_rows'] = sum(1 for r in E if tuple(r['label']) != tuple(r['codes']))

    # the reference itself: are the released angles consistent with the simulator inputs?
    ends = [(r, e) for r in all_rows for e in (0, 1)]
    def pos(r, e):
        return r['start'] if e == 0 else r['end']
    clear = [(r, e) for r, e in ends if angle_side(r['angles'][e]) != 'C']
    cc = [(r, e) for r, e in clear if r['eligible'] and r['sv'][e] is True]
    def geo_side(r, e):
        return 'R' if expected_delay(pos(r, e), r['micro_pos']) > 0 else 'L'
    res['simulator_inputs'] = {
        'endpoints': len(ends),
        'recomputed_angle_within_0.5deg': sum(ang_diff(azimuth(pos(r, e), r['micro_pos']), r['angles'][e]) <= 0.5 for r, e in ends),
        'angle_nearest_to_stored_label_centre': sum(
            min(NOMINAL, key=lambda c: ang_diff(NOMINAL[c], r['angles'][e])) == r['label'][e] for r, e in ends),
        'clear_endpoints': len(clear),
        'clear_endpoints_expected_arrival_matches_angle_side': sum(geo_side(r, e) == angle_side(r['angles'][e]) for r, e in clear),
        'clear_conflict_endpoints': len(cc),
        'clear_conflict_endpoints_geometry_on_path_side': sum(geo_side(r, e) == angle_side(r['angles'][e]) for r, e in cc),
        'clear_conflict_endpoints_geometry_on_caption_side': sum(geo_side(r, e) == code_side(r['codes'][e]) for r, e in cc),
        'released_angle_range_deg': [round(min(a for r in all_rows for a in r['angles']), 1),
                                     round(max(a for r in all_rows for a in r['angles']), 1)]}

    # asymmetry: in which direction does the disagreement run? (label = stored direction label)
    def tab(e):
        t = {f'label_{s}': {f'caption_{c}': 0 for c in 'LCR'} for s in 'LCR'}
        for r in E:
            t[f"label_{code_side(r['label'][e])}"][f"caption_{code_side(r['codes'][e])}"] += 1
        return t
    ts, te = tab(0), tab(1)
    tot = lambda d: sum(d.values())
    lr = lambda a, b: code_side(a) == 'L' and code_side(b) == 'R'
    res['asymmetry'] = {
        'label_starts_right_caption_says_left': [ts['label_R']['caption_L'], tot(ts['label_R'])],
        'label_starts_left_caption_says_right': [ts['label_L']['caption_R'], tot(ts['label_L'])],
        'label_ends_left_caption_says_right': [te['label_L']['caption_R'], tot(te['label_L'])],
        'label_ends_right_caption_says_left': [te['label_R']['caption_L'], tot(te['label_R'])],
        'rows_left_to_right': {'label': sum(lr(*r['label']) for r in E), 'caption': sum(lr(*r['codes']) for r in E)},
        'rows_right_to_left': {'label': sum(lr(*r['label'][::-1]) for r in E), 'caption': sum(lr(*r['codes'][::-1]) for r in E)},
        'side_table_start': ts, 'side_table_end': te}

    err = {id(r): baseline_error(r) for r in E}
    share = lambda s: (sum(err[id(r)] for r in s if r['conflict']) / sum(err[id(r)] for r in s)) if s else None
    res['baseline'] = {
        'definition': 'outputs the nominal angle of the caption word (left 180, front left 135, front 90, front right 45, right 0); '
                      'row error = mean over start and end of the smallest angle difference',
        'mae_all_deg': round(sum(err.values()) / len(E), 2),
        'mae_without_conflict_deg': round(sum(err[id(r)] for r in N) / len(N), 2),
        'mae_conflict_only_deg': round(sum(err[id(r)] for r in C) / len(C), 2),
        'conflict_share_of_error_pct': round(100 * share(E), 2),
        'conflict_share_of_error_ci95_pct': [round(100 * x, 1) for x in clip_boot(E, share)]}

    L = [r for r in E if r['group'] == 'LO']
    k = sum(r['conflict'] for r in L)
    res['left_start'] = {'rows': len(L), 'share_of_eligible_pct': pct(len(L), len(E)),
                         'conflict_rows': k, 'share_of_conflicts_pct': pct(k, len(C)),
                         'conflict_rate_inside_pct': pct(k, len(L)),
                         'conflict_rate_outside_pct': pct(len(C) - k, len(E) - len(L))}
    res['review_order_first_k'] = {'k': len(L), 'random_expected': round(len(L) * len(C) / len(E), 1),
                                   'left_start_first': k, 'caption_vs_path_check_first': min(len(L), len(C))}

    res['front_margin_sensitivity'] = {}
    for m in (0, 5, 10, 15, 20, 30):
        F = [r for r in C if any(r['sv'][e] is True and abs(math.cos(math.radians(r['angles'][e]))) >= math.sin(math.radians(m)) - 1e-12
                                 for e in (0, 1))]
        res['front_margin_sensitivity'][str(m)] = {'flagged_rows': len(F), 'flagged_clips': len({r['clip'] for r in F}),
                                                   'left_start_share_pct': pct(sum(r['group'] == 'LO' for r in F), len(F))}
    return res


# ---------------- prediction: which rows will be flagged, judging from the caption alone ----------------
def rank_metrics(E, score, flagged_key='conflict'):
    order = sorted(E, key=lambda r: (-score(r), r['i']))
    y = [1 if r[flagged_key] else 0 for r in order]
    P = sum(y)
    curve, found = [], 0
    for v in y:
        found += v; curve.append(found)
    # average precision with tied scores taken as one threshold (same definition as sklearn.metrics.average_precision_score)
    ap, prev_rec, seen, hits = 0.0, 0.0, 0, 0
    sc = sorted(((score(r), 1 if r[flagged_key] else 0) for r in E), key=lambda t: -t[0])
    j = 0
    while j < len(sc):
        t = sc[j][0]
        while j < len(sc) and sc[j][0] == t:
            seen += 1; hits += sc[j][1]; j += 1
        rec = hits / P
        ap += (rec - prev_rec) * (hits / seen); prev_rec = rec
    # ROC AUC with ties counted as one half
    s = [score(r) for r in E]; yy = [1 if r[flagged_key] else 0 for r in E]
    pos = [a for a, b in zip(s, yy) if b]; neg = [a for a, b in zip(s, yy) if not b]
    auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    half = next(i + 1 for i, c in enumerate(curve) if c >= P / 2)
    return {'f60': curve[59], 'f122': curve[121], 'ap': round(ap, 4), 'auc': round(auc, 4), 'half': half, 'curve': curve}


def first60_interval(E, score, seed=SEED, b=B):
    """95% interval of the share of flagged rows found in the first 60, resampling source clips.
    Inside a resample, tied scores keep the resample's (random) order."""
    by = defaultdict(list)
    for r in E:
        by[r['clip']].append(r)
    clips = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        s = [r for _ in clips for r in by[clips[rng.randrange(len(clips))]]]
        tot = sum(r['conflict'] for r in s)
        if tot:
            o = sorted(s, key=lambda r: -score(r))
            vals.append(sum(r['conflict'] for r in o[:60]) / tot)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def predict(E, train_table):
    """M0: left-start captions first (rule written on Nov 3, before these sets were scored).
    M1: path table, the training-set flag rate of each caption path (start word, end word), Laplace smoothed."""
    rate = {tuple(p['pair']): (p['conflicts'] + 1) / (p['n'] + 2) for p in train_table['by_pair']}
    prior = (train_table['conflicts'] + 1) / (train_table['evaluable_rows'] + 2)
    models = {'M0 rule written in advance': lambda r: 1.0 if r['group'] == 'LO' else 0.0,
              'M1 path table': lambda r: rate.get(tuple(r['codes']), prior)}
    out = {}
    for name, f in models.items():
        out[name] = rank_metrics(E, f)
        out[name]['ci60'] = [round(x, 4) for x in first60_interval(E, f)]
    P = sum(r['conflict'] for r in E)
    return {'questions': len(E), 'flagged': P, 'chance60': round(60 * P / len(E), 2), 'models': out,
            'scores_m1': {r['i']: round(models['M1 path table'](r), 4) for r in E}}


if __name__ == '__main__':
    test_p, val_p, table_p, out_p = sys.argv[1:5]
    splits = {'test': read_split(test_p, 'test'), 'val': read_split(val_p, 'val')}
    check = {s: (sum(r['eligible'] and r['conflict'] for r in rs), sum(r['eligible'] for r in rs)) for s, rs in splits.items()}
    print('pipeline check', check)
    if check != EXPECTED:
        sys.exit('STOP: the rule does not reproduce 57/653 and 24/356')
    table = json.load(open(table_p))
    out = {'meta': {'rule': 'v5.5 parser and side rule (copied from h1_test.py), no front margin',
                    'inputs': {'test': {'file': test_p.rsplit('/', 1)[-1], 'sha256': sha256(test_p)},
                               'val': {'file': val_p.rsplit('/', 1)[-1], 'sha256': sha256(val_p)}},
                    'bootstrap': {'unit': 'source clip', 'resamples': B, 'seed': SEED}},
           'results': {s: analyse(rs) for s, rs in splits.items()},
           'predict': {'train': {'questions': table['evaluable_rows'], 'flagged': table['conflicts']},
                       **{s: predict([r for r in rs if r['eligible']], table) for s, rs in splits.items()}}}
    json.dump(out, open(out_p, 'w'), indent=1, ensure_ascii=False)
    print('wrote', out_p)
