"""H1 confirmatory test. Rules copied verbatim from v5.5 analyze.py (parser, warnings, side rule).
Usage: python -I h1_test.py TEST.jsonl VAL.jsonl TRAIN.jsonl OUT.json [--validate-only]

Run on Nov 3, 2026 with DATA_AudioCaps_Moving_train.jsonl (36,957 rows, BEWO-1M training split, not in this repository).
Its output for the training split is data/train_path_table.json.
"""
import json, math, re, sys, random
from collections import Counter, defaultdict

CODE = {'left': 1, 'front left': 2, 'directly in front': 3, 'front right': 4, 'right': 5}
PATH = re.compile(r'\bfrom\s+(?:the\s+)?(directly\s+in\s+front|front\s+right|front\s+left|right|left)\s+to\s+(?:the\s+)?(directly\s+in\s+front|front\s+left|front\s+right|right|left)\b', re.I)
NUMERIC = re.compile(r'\b(?:degrees?|azimuth|clockwise|counterclockwise|o[\s\x27-]?clock)\b|°', re.I)
FRAME = re.compile(r'\b(?:screen|camera|viewer|listener|his|her|their|my|your)\b\s*(?:[-\w ]{0,18})\b(?:left|right|front)\b', re.I)
CONTRAST = re.compile(r"\b(?:not|never|instead|rather than|doesn['’]t|isn['’]t)\b", re.I)
assert FRAME.search('hissing from left to right') is None
assert FRAME.search('from his left to right') is not None

LO = {(1, 5), (1, 4)}
MR = {(5, 1), (5, 2)}


def side_violation(a, c):
    if c == 3:
        return None
    x = math.cos(math.radians(a))
    return bool(x >= -1e-10 if c < 3 else x <= 1e-10)


def evaluate(path):
    out = []
    for i, line in enumerate(open(path)):
        if not line.strip():
            continue
        r = json.loads(line)
        cap = r['caption']
        matches = list(PATH.finditer(cap))
        m = matches[0] if matches else None
        codes = [CODE[re.sub(r'\s+', ' ', m.group(j).lower())] for j in [1, 2]] if m else None
        warn = len(matches) > 1 or bool(NUMERIC.search(cap)) or bool(FRAME.search(cap)) or bool(CONTRAST.search(cap))
        eligible = bool(codes is not None and not warn and any(c != 3 for c in codes))
        if not eligible:
            continue
        gt = [float(r['start_angle'][0]), float(r['end_angle'][0])]
        sv = [side_violation(a, c) for a, c in zip(gt, codes)]
        out.append({'row': i, 'clip': r['meta'], 'text_codes': tuple(codes),
                    'source_codes': (r['raw_start'][0], r['raw_end'][0]),
                    'sv': sv, 'conflict': any(v is True for v in sv), 'caption': cap})
    return out


def group(tc):
    return 'LO' if tc in LO else ('MR' if tc in MR else 'REST')


def rates(rows):
    n = Counter(); k = Counter()
    for r in rows:
        g = group(r['text_codes']); n[g] += 1; k[g] += r['conflict']
    return n, k


def cluster_boot(rows, a, b, B=2000, seed=20261103):
    byclip = defaultdict(list)
    for r in rows:
        byclip[r['clip']].append((group(r['text_codes']), r['conflict']))
    clips = list(byclip)
    rng = random.Random(seed)
    rds = []
    for _ in range(B):
        n = Counter(); k = Counter()
        for _ in range(len(clips)):
            for g, c in byclip[clips[rng.randrange(len(clips))]]:
                n[g] += 1; k[g] += c
        if n[a] and n[b]:
            rds.append(k[a] / n[a] - k[b] / n[b])
    rds.sort()
    return rds[int(0.025 * len(rds))], rds[int(0.975 * len(rds)) - 1], len(rds)


def summarize(rows):
    n, k = rates(rows)
    res = {'evaluable_rows': len(rows), 'clips': len({r['clip'] for r in rows}),
           'conflicts': sum(r['conflict'] for r in rows),
           'groups': {g: {'n': n[g], 'conflicts': k[g], 'rate': (k[g] / n[g]) if n[g] else None} for g in ['LO', 'MR', 'REST']}}
    for a, b, name in [('LO', 'MR', 'H1'), ('LO', 'REST', 'H2')]:
        ra, rb = res['groups'][a]['rate'], res['groups'][b]['rate']
        lo, hi, nb = cluster_boot(rows, a, b)
        rd = ra - rb
        verdict = 'CONFIRMED' if lo > 0 and rd >= 0.10 else ('PARTIAL' if lo > 0 else 'NOT_CONFIRMED')
        res[name] = {'rd': rd, 'ci95': [lo, hi], 'valid_boot': nb, 'risk_ratio': (ra / rb) if rb else None, 'verdict': verdict}
    pair = defaultdict(lambda: [0, 0])
    for r in rows:
        pair[r['text_codes']][0] += 1; pair[r['text_codes']][1] += r['conflict']
    res['by_pair'] = sorted([{'pair': list(p), 'n': v[0], 'conflicts': v[1]} for p, v in pair.items()], key=lambda x: -x['n'])
    cf = [r for r in rows if r['conflict']]
    res['endpoint_pattern'] = dict(Counter(str(tuple(r['sv'])) for r in cf))
    res['exact_reversal'] = sum(1 for r in cf if tuple(r['source_codes']) == tuple(reversed(r['text_codes'])))
    return res


if __name__ == '__main__':
    test, val, train, outp = sys.argv[1:5]
    t, v = evaluate(test), evaluate(val)
    chk = {'test': [sum(r['conflict'] for r in t), len(t)], 'val': [sum(r['conflict'] for r in v), len(v)]}
    print('pipeline check', chk)
    if chk != {'test': [57, 653], 'val': [24, 356]}:
        sys.exit('STOP: pipeline does not reproduce v5.5; train not opened')
    if '--validate-only' in sys.argv:
        sys.exit(0)
    tr = evaluate(train)
    out = {'pipeline_check': chk, 'train': summarize(tr), 'test_val_posthoc': summarize(t + v)}
    json.dump(out, open(outp, 'w'), indent=2, ensure_ascii=False)
    print(json.dumps({k: out['train'][k] for k in ['evaluable_rows', 'clips', 'conflicts', 'groups', 'H1', 'H2']}, indent=1))
