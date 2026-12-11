"""DA321 shared definitions: caption parser, eligibility warnings and side rule.

The parser, the warning rules and the side rule are copied verbatim from the v5.5
analysis (prereg/h1_test.py, Nov 3, 2026). Do not edit them: every build checks that
they still reproduce 57 of 653 flagged rows (test) and 24 of 356 (validation).

Angle convention (BEWO-1M documentation): 0 deg = right, 90 deg = front, 180 deg = left.
Caption / label codes: 1 left, 2 front left, 3 directly in front, 4 front right, 5 right.
"""
import json, math, re

# ---------------- verbatim from h1_test.py (v5.5) ----------------
CODE = {'left': 1, 'front left': 2, 'directly in front': 3, 'front right': 4, 'right': 5}
PATH = re.compile(r'\bfrom\s+(?:the\s+)?(directly\s+in\s+front|front\s+right|front\s+left|right|left)\s+to\s+(?:the\s+)?(directly\s+in\s+front|front\s+left|front\s+right|right|left)\b', re.I)
NUMERIC = re.compile(r'\b(?:degrees?|azimuth|clockwise|counterclockwise|o[\s\x27-]?clock)\b|°', re.I)
FRAME = re.compile(r'\b(?:screen|camera|viewer|listener|his|her|their|my|your)\b\s*(?:[-\w ]{0,18})\b(?:left|right|front)\b', re.I)
CONTRAST = re.compile(r"\b(?:not|never|instead|rather than|doesn['’]t|isn['’]t)\b", re.I)
LO = {(1, 5), (1, 4)}   # caption starts on the left and ends on the right ("left-start")
MR = {(5, 1), (5, 2)}   # mirror image


def side_violation(a, c):
    """True if reference angle a is on the other side of straight ahead (90 deg) from caption code c."""
    if c == 3:
        return None
    x = math.cos(math.radians(a))
    return bool(x >= -1e-10 if c < 3 else x <= 1e-10)
# ------------------------------------------------------------------

NOMINAL = {1: 180.0, 2: 135.0, 3: 90.0, 4: 45.0, 5: 0.0}   # centre angle of each word / label
SPEED_OF_SOUND = 343.0


def first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def group(tc):
    tc = tuple(tc)
    return 'LO' if tc in LO else ('MR' if tc in MR else 'REST')


def code_side(c):
    return 'L' if c in (1, 2) else ('R' if c in (4, 5) else 'C')


def angle_side(a, margin_deg=15.0):
    """'L' / 'R' if at least margin_deg away from straight ahead, else 'C'."""
    x = math.cos(math.radians(a))
    if abs(x) < math.sin(math.radians(margin_deg)):
        return 'C'
    return 'R' if x > 0 else 'L'


def parse(cap):
    """Return (codes, reason). codes is (start, end) when the row is eligible, else None."""
    matches = list(PATH.finditer(cap))
    if not matches:
        return None, 'no "from X to Y" direction phrase'
    if len(matches) > 1:
        return None, 'more than one direction phrase'
    if NUMERIC.search(cap):
        return None, 'numeric angle or clock word'
    if FRAME.search(cap):
        return None, 'other reference frame (screen, listener, his/her ...)'
    if CONTRAST.search(cap):
        return None, 'negation or contrast'
    m = matches[0]
    codes = tuple(CODE[re.sub(r'\s+', ' ', m.group(j).lower())] for j in (1, 2))
    if all(c == 3 for c in codes):
        return None, 'front to front only'
    return codes, None


def ang_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def mics(micro_pos):
    (x1, x2), (y1, y2), (z1, z2) = micro_pos
    return (x1, y1, z1), (x2, y2, z2)


def azimuth(src, micro_pos):
    """Azimuth of a source position seen from the microphone pair: 0 = towards mic2 (right), 90 = front."""
    m1, m2 = mics(micro_pos)
    c = [(a + b) / 2 for a, b in zip(m1, m2)]
    return math.degrees(math.atan2(src[1] - c[1], src[0] - c[0]))


def expected_delay(src, micro_pos, c=SPEED_OF_SOUND):
    """(distance to mic1 - distance to mic2) / c, seconds. Positive = reaches mic2 (right) first."""
    m1, m2 = mics(micro_pos)
    return (math.dist(src[:3], m1) - math.dist(src[:3], m2)) / c


def read_split(path, split):
    """Read one annotation file. Returns all rows (with eligibility) in file order."""
    out = []
    for i, line in enumerate(open(path, encoding='utf-8')):
        if not line.strip():
            continue
        r = json.loads(line)
        codes, reason = parse(r['caption'])
        ang = [float(first(r['start_angle'])), float(first(r['end_angle']))]
        lab = [int(first(r['raw_start'])), int(first(r['raw_end']))]
        row = {'split': split, 'i': i, 'clip': r['meta'], 'audio_name': r['audio_name'], 'caption': r['caption'],
               'eligible': codes is not None, 'reason': reason, 'codes': codes, 'label': lab, 'angles': ang,
               'start': r['start'][:3], 'end': r['end'][:3], 'micro_pos': r['micro_pos'],
               'speed': first(r.get('raw_speed'))}
        if codes is not None:
            sv = [side_violation(a, c) for a, c in zip(ang, codes)]
            row.update({'sv': sv, 'conflict': any(v is True for v in sv), 'group': group(codes)})
        out.append(row)
    return out
