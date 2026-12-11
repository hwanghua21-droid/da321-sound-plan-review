"""ALC-1 shared definitions.

The caption parser, warning rules and side rule are copied verbatim from
DA321/prereg/h1_test.py (itself copied from v5.5 analyze.py). Do not edit them:
the pipeline check (test 57/653, val 24/356) depends on them.

New in ALC-1 (not part of v5.5): coordinate "clear margin", endpoint sides,
conflict-type decomposition, and two-mic geometry for the expected ITD.
"""
import json, math, re

# ---------------- verbatim from h1_test.py ----------------
CODE = {'left': 1, 'front left': 2, 'directly in front': 3, 'front right': 4, 'right': 5}
PATH = re.compile(r'\bfrom\s+(?:the\s+)?(directly\s+in\s+front|front\s+right|front\s+left|right|left)\s+to\s+(?:the\s+)?(directly\s+in\s+front|front\s+left|front\s+right|right|left)\b', re.I)
NUMERIC = re.compile(r'\b(?:degrees?|azimuth|clockwise|counterclockwise|o[\s\x27-]?clock)\b|°', re.I)
FRAME = re.compile(r'\b(?:screen|camera|viewer|listener|his|her|their|my|your)\b\s*(?:[-\w ]{0,18})\b(?:left|right|front)\b', re.I)
CONTRAST = re.compile(r"\b(?:not|never|instead|rather than|doesn['’]t|isn['’]t)\b", re.I)
LO = {(1, 5), (1, 4)}
MR = {(5, 1), (5, 2)}


def side_violation(a, c):
    if c == 3:
        return None
    x = math.cos(math.radians(a))
    return bool(x >= -1e-10 if c < 3 else x <= 1e-10)
# -----------------------------------------------------------

CLEAR_COS = math.sin(math.radians(15))   # endpoint is "clear" if >= 15 deg away from straight ahead
SPEED_OF_SOUND = 343.0


def code_side(c):
    return 'L' if c in (1, 2) else ('R' if c in (4, 5) else 'C')


def angle_side(a, clear=CLEAR_COS):
    x = math.cos(math.radians(a))
    if abs(x) < clear:
        return 'C'
    return 'R' if x > 0 else 'L'


def group(tc):
    return 'LO' if tc in LO else ('MR' if tc in MR else 'REST')


def first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def clip_id(meta):
    if isinstance(meta, (list, tuple)):
        return '|'.join(map(str, meta))
    return str(meta)


def parse(cap):
    matches = list(PATH.finditer(cap))
    m = matches[0] if matches else None
    codes = [CODE[re.sub(r'\s+', ' ', m.group(j).lower())] for j in [1, 2]] if m else None
    warn = len(matches) > 1 or bool(NUMERIC.search(cap)) or bool(FRAME.search(cap)) or bool(CONTRAST.search(cap))
    eligible = bool(codes is not None and not warn and any(c != 3 for c in codes))
    return codes, warn, eligible, (m.span() if m else None)


def mic_positions(micro_pos):
    """micro_pos = [[x1,x2],[y1,y2],[z1,z2]] -> (mic1, mic2) as 3-tuples."""
    (x1, x2), (y1, y2), (z1, z2) = micro_pos
    return (x1, y1, z1), (x2, y2, z2)


def geometry_angle(src, micro_pos):
    """Azimuth of src relative to the mic axis, 0 = along mic1->mic2 ("right"), 90 = front.
    Used only as a sanity check against start_angle/end_angle."""
    m1, m2 = mic_positions(micro_pos)
    u = [b - a for a, b in zip(m1, m2)]
    c = [(a + b) / 2 for a, b in zip(m1, m2)]
    v = [s - cc for s, cc in zip(src[:3], c)]
    nu = math.sqrt(sum(t * t for t in u)); nv = math.sqrt(sum(t * t for t in v))
    cosang = sum(a * b for a, b in zip(u, v)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def expected_itd(src, micro_pos, c=SPEED_OF_SOUND):
    """(dist to mic1 - dist to mic2)/c in seconds. Positive = arrives at mic2 first.
    Under the documented convention (0 deg = right, mic2 on the +axis side) positive = right."""
    m1, m2 = mic_positions(micro_pos)
    d1 = math.dist(src[:3], m1); d2 = math.dist(src[:3], m2)
    return (d1 - d2) / c


def load_rows(path, split):
    """Return every eligible row (v5.5 rules) with the extra ALC-1 fields."""
    out = []
    for i, line in enumerate(open(path, encoding='utf-8')):
        if not line.strip():
            continue
        r = json.loads(line)
        codes, warn, eligible, span = parse(r['caption'])
        if not eligible:
            continue
        ang = [float(first(r['start_angle'])), float(first(r['end_angle']))]
        sv = [side_violation(a, c) for a, c in zip(ang, codes)]
        raw = [first(r.get('raw_start')), first(r.get('raw_end'))]
        row = {
            'split': split, 'row_id': i, 'clip': clip_id(r['meta']), 'audio_name': r.get('audio_name'),
            'caption': r['caption'], 'caption_span': span, 'text_codes': codes, 'group': group(tuple(codes)),
            'source_codes': raw, 'angles': ang, 'sv': sv, 'conflict': any(v is True for v in sv),
            'caption_sides': [code_side(c) for c in codes],
            'coord_sides': [angle_side(a) for a in ang],
            'label_sides': [code_side(c) if c is not None else None for c in raw],
            'raw_speed': first(r.get('raw_speed')),
        }
        # conflict-type decomposition (descriptive, ALC-1)
        types = []
        for e in (0, 1):
            if sv[e] is not True:
                types.append(None)
            elif row['label_sides'][e] == 'C':
                types.append('label_front')        # label says front (code 3); angle fell on the other side of 90
            elif row['label_sides'][e] is not None and row['label_sides'][e] != row['caption_sides'][e]:
                types.append('label_opposite')     # label code itself is on the other side
            else:
                types.append('label_same_angle_crossed')
        row['conflict_types'] = types
        row['conflict_clear'] = row['conflict'] and all(
            row['coord_sides'][e] != 'C' for e in (0, 1) if sv[e] is True)
        # geometry (for ITD and sanity check)
        try:
            s0, s1 = r['start'], r['end']          # flat [x, y, z, t] in the released files (fixed 2026-12-11)
            if isinstance(s0[0], (list, tuple)):
                s0, s1 = s0[0], s1[0]
            mp = r['micro_pos']
            row['geom'] = {'start': s0[:3], 'end': s1[:3], 'micro_pos': mp,
                           'itd_expected': [expected_itd(s0, mp), expected_itd(s1, mp)],
                           'angle_recomputed': [geometry_angle(s0, mp), geometry_angle(s1, mp)]}
        except Exception as ex:  # keep going; ITD comparison will be skipped for this row
            row['geom'] = {'error': repr(ex)}
        out.append(row)
    return out
