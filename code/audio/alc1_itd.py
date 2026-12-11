"""ALC-1 automatic check: which side does the released two-channel audio put the sound at the start and end?

Classical signal processing only (GCC-PHAT time-delay estimation, the same family as BEWO's own GCC metric).
No model is trained or loaded.

Usage:
  python -I alc1_itd.py TEST.jsonl VAL.jsonl AUDIO_DIR OUT.csv [--rows needed_audio.txt] [--tracks OUT_tracks.json]

Conventions (fixed before any BEWO audio is analysed):
  * channel 0 is assumed to be mic1 and channel 1 mic2 of micro_pos (documented angle: 0 = right = mic2 side).
    The score step checks this on control rows and may flip it globally; this script never flips.
  * tau > 0  <=> channel 0 lags channel 1 <=> sound reaches mic2 first <=> "R" under the assumed orientation.
  * start window = first 1.0 s, end window = last 1.0 s; widened to 2.0 s if fewer than 3 frames carry energy.
  * frame 100 ms, hop 50 ms; a frame counts if its RMS (mean of channels) is within 30 dB of the loudest frame.
  * side = 'R'/'L' if |tau| >= 0.06 ms, 'C' if smaller, 'U' (undetermined) if too few frames.
"""
import csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FRAME_S, HOP_S, MAX_TAU, MIN_TAU, REL_DB, MIN_FRAMES, UPS = 0.100, 0.050, 0.0007, 0.00006, -30.0, 3, 32


def read_audio(path):
    try:
        import soundfile as sf
        x, sr = sf.read(path, always_2d=True, dtype='float64')
    except Exception:
        from scipy.io import wavfile
        sr, x = wavfile.read(path)
        x = x.astype('float64')
        if x.ndim == 1:
            x = x[:, None]
    if x.shape[1] != 2:
        raise ValueError(f'expected 2 channels, got {x.shape[1]}')
    return x, sr


def frames(x, sr):
    n, h = int(round(FRAME_S * sr)), int(round(HOP_S * sr))
    starts = np.arange(0, max(1, x.shape[0] - n + 1), h)
    rms = np.array([np.sqrt(np.mean(x[s:s + n] ** 2)) for s in starts])
    return starts, n, rms


def gcc_phat(x, sr, starts, n, keep):
    """Sum PHAT-weighted cross spectra over the kept frames; return (tau_seconds, peak_strength)."""
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    win = np.hanning(n)
    G = np.zeros(nfft // 2 + 1, dtype=complex)
    for s in starts[keep]:
        a = np.fft.rfft(x[s:s + n, 0] * win, nfft)
        b = np.fft.rfft(x[s:s + n, 1] * win, nfft)
        cr = a * np.conj(b)
        G += cr / (np.abs(cr) + 1e-12)
    G /= max(1, keep.sum())
    cc = np.fft.irfft(G, nfft * UPS)          # upsampled cross-correlation, cc[k] = sum a[m+k] b[m]
    max_shift = int(round(MAX_TAU * sr * UPS))
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    k = int(np.argmax(cc)) - max_shift
    return k / (sr * UPS), float(cc.max() * UPS)


def window_estimate(x, sr, which, starts, n, rms):
    dur = x.shape[0] / sr
    ref = rms.max() if rms.size and rms.max() > 0 else 0
    loud = rms >= ref * 10 ** (REL_DB / 20) if ref > 0 else np.zeros_like(rms, dtype=bool)
    for w in (1.0, 2.0):
        t0, t1 = (0.0, w) if which == 'start' else (dur - w, dur)
        mid = (starts + n / 2) / sr
        keep = loud & (mid >= t0) & (mid <= t1)
        if keep.sum() >= MIN_FRAMES:
            tau, strength = gcc_phat(x, sr, starts, n, keep)
            side = 'C' if abs(tau) < MIN_TAU else ('R' if tau > 0 else 'L')
            return {'tau_ms': tau * 1e3, 'strength': strength, 'frames': int(keep.sum()), 'window_s': w, 'side': side}
    return {'tau_ms': None, 'strength': None, 'frames': int(keep.sum()), 'window_s': 2.0, 'side': 'U'}


def track(x, sr, starts, n, rms):
    """Per-frame tau for the dashboard's evidence plot (frames below the energy gate are None)."""
    ref = rms.max() if rms.size else 0
    out = []
    for i, s in enumerate(starts):
        if ref > 0 and rms[i] >= ref * 10 ** (REL_DB / 20):
            keep = np.zeros(len(starts), dtype=bool); keep[i] = True
            tau, _ = gcc_phat(x, sr, starts, n, keep)
            out.append(round(tau * 1e3, 4))
        else:
            out.append(None)
    return {'t': [round(float((s + n / 2) / sr), 3) for s in starts], 'tau_ms': out}


def find_audio(audio_dir, name, index):
    if name in index:
        return index[name]
    return None


def analyse_file(path):
    x, sr = read_audio(path)
    starts, n, rms = frames(x, sr)
    return x, sr, starts, n, rms


if __name__ == '__main__':
    from alc1_common import load_rows
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    test_p, val_p, audio_dir, out_csv = args[:4]
    wanted = None
    if '--rows' in sys.argv:
        wanted = set(open(sys.argv[sys.argv.index('--rows') + 1]).read().split())
    tracks_p = sys.argv[sys.argv.index('--tracks') + 1] if '--tracks' in sys.argv else None
    index = {}
    for root, _, files in os.walk(audio_dir):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in ('.wav', '.flac'):
                index.setdefault(stem, os.path.join(root, f))
    rows = load_rows(test_p, 'test') + load_rows(val_p, 'val')
    if wanted is not None:
        rows = [r for r in rows if r['audio_name'] in wanted]
    tracks, missing = {}, 0
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'row_id', 'audio_name', 'sr', 'duration_s',
                    'start_tau_ms', 'start_strength', 'start_frames', 'start_window_s', 'start_side_ch0left',
                    'end_tau_ms', 'end_strength', 'end_frames', 'end_window_s', 'end_side_ch0left',
                    'expected_start_tau_ms', 'expected_end_tau_ms', 'error'])
        for r in rows:
            p = find_audio(audio_dir, r['audio_name'], index)
            exp = r['geom'].get('itd_expected') or [None, None]
            exp = [None if e is None else round(e * 1e3, 4) for e in exp]
            if p is None:
                missing += 1
                w.writerow([r['split'], r['row_id'], r['audio_name']] + [''] * 12 + exp + ['missing_audio'])
                continue
            try:
                x, sr, starts, n, rms = analyse_file(p)
                es = [window_estimate(x, sr, wh, starts, n, rms) for wh in ('start', 'end')]
                w.writerow([r['split'], r['row_id'], r['audio_name'], sr, round(x.shape[0] / sr, 3)] +
                           [v for e in es for v in (None if e['tau_ms'] is None else round(e['tau_ms'], 4),
                                                    None if e['strength'] is None else round(e['strength'], 3),
                                                    e['frames'], e['window_s'], e['side'])] + exp + [''])
                if tracks_p:
                    tracks[r['audio_name']] = track(x, sr, starts, n, rms)
            except Exception as ex:
                w.writerow([r['split'], r['row_id'], r['audio_name']] + [''] * 12 + exp + [repr(ex)])
    if tracks_p:
        json.dump(tracks, open(tracks_p, 'w'))
    print(f'rows {len(rows)}, missing audio {missing}, wrote {out_csv}')
