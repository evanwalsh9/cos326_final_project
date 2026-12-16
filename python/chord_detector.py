from collections import Counter
import numpy as np
from config import (WINDOW, NOTES, CHORD_SHAPES, SAMPLE_RATE,
                                    SILENCE_THRESHOLD, MIN_MATCH, CHORD_ALIASES,
                                    CHORD_SUFFIX_ALIASES, ALL_CHORD_SHAPES)


# --- Stark & Plumbley (ICMC 2009), sections 2.1 and 2.2 -------------------
F_C3 = 130.81                 # lowest note analysed (C3, Hz)
NUM_OCTAVES = 2               # phi: octaves searched (C3-B3 and C4-B4)
NUM_HARMONICS = 2             # h: partials per note
SEARCH_RADIUS = 2             # r: bins either side of a partial, at the paper's
PAPER_BIN_HZ = 11025 / 8192   # resolution (fs = 11025 Hz, frame = 8192 samples)

_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def normalize_chord_name(name):
    """Normalize enharmonic roots and configured suffix aliases."""
    if name is None:
        return None
    value = str(name).strip()
    if not value or value.upper() in {"N", "NONE", "-", "X"}:
        return None
    value = value.split("/")[0].strip()
    value = CHORD_ALIASES.get(value, value)
    if value[0].upper() not in _NOTE_PC:
        return value
    root = value[0].upper()
    i = 1
    accidental = 0
    while i < len(value) and value[i] in "#b♯♭":
        accidental += 1 if value[i] in "#♯" else -1
        i += 1
    root = NOTES[(_NOTE_PC[root] + accidental) % 12]
    suffix = value[i:].lstrip(":")
    suffix = CHORD_SUFFIX_ALIASES.get(suffix, suffix)
    normalized = root + suffix
    return CHORD_ALIASES.get(normalized, normalized)


def chord_pitch_classes(name):
    """Return the pitch-class set implied by a chord label, or empty if unknown."""
    normalized = normalize_chord_name(name)
    if normalized is None:
        return frozenset()
    root_name = next((note for note in sorted(NOTES, key=len, reverse=True)
                      if normalized.startswith(note)), None)
    if root_name is None:
        return frozenset()
    suffix = normalized[len(root_name):]
    root = NOTES.index(root_name)
    shape = CHORD_SHAPES.get(suffix, ALL_CHORD_SHAPES.get(suffix))
    if shape is None:
        return frozenset()
    return frozenset((root + interval) % 12 for interval in shape)


def chords_sound_equivalent(a, b):
    """True when two labels describe exactly the same pitch-class content."""
    a_notes, b_notes = chord_pitch_classes(a), chord_pitch_classes(b)
    return bool(a_notes) and a_notes == b_notes


class ChordDetector:
    def __init__(self, sample_rate=SAMPLE_RATE, window=WINDOW, tuning=0.0):
    
        self.window = window
        self.tuning = tuning
        self.silence_threshold = SILENCE_THRESHOLD
        self.min_match = MIN_MATCH
        self.last_match = 0.0                 # 0..1 score of the latest chord, for tuning

        self.buffer = np.zeros(window, dtype=np.float32)
        self.hamming = np.hamming(window)

        # 2.1: for each of the 12 notes, which spectrum bins to search for
        # a peak, and how much that partial counts (1/h).
        # The paper's r = 2 bins is 2.7 Hz at its resolution, so the search
        # radius is kept at that many Hz here (at least 1 bin).
        bin_hz = sample_rate / window
        self.peak_ranges = []                 # per note: [(lo, hi, weight), ...]
        for n in range(12):
            ranges = []
            for octave in range(1, NUM_OCTAVES + 1):
                for harmonic in range(1, NUM_HARMONICS + 1):
                    freq = F_C3 * 2 ** ((n + tuning) / 12) * octave * harmonic
                    centre = int(round(freq / bin_hz))
                    radius = max(1, int(round(SEARCH_RADIUS * harmonic * PAPER_BIN_HZ / bin_hz)))
                    lo = max(centre - radius, 0)
                    hi = min(centre + radius, window // 2)
                    ranges.append((lo, hi + 1, 1.0 / harmonic))
            self.peak_ranges.append(ranges)

        # 2.2: a template for every root x chord type (1 = note in chord).
        # Templates are scaled to unit length so chords with more notes are
        # comparable to triads when scored by cosine similarity.
        self.names, masks = [], []
        for root in range(12):
            for suffix, shape in CHORD_SHAPES.items():
                mask = np.zeros(12)
                mask[[(root + s) % 12 for s in shape]] = 1
                masks.append(mask)
                self.names.append(NOTES[root] + suffix)
        masks = np.array(masks)
        self.templates = masks / np.linalg.norm(masks, axis=1, keepdims=True)
        # Cosine similarity a featureless (flat) chroma would get, per chord.
        self.flat = np.sqrt(masks.sum(axis=1) / 12)

    @staticmethod
    def normalize_name(name):
        return normalize_chord_name(name)

    @staticmethod
    def pitch_classes(name):
        return chord_pitch_classes(name)

    @staticmethod
    def same_sound(a, b):
        return chords_sound_equivalent(a, b)

    def chromagram(self, frame):
        X = np.sqrt(np.abs(np.fft.rfft(frame * self.hamming)))   # sqrt of magnitude
        chroma = np.array([sum(w * X[lo:hi].max() for lo, hi, w in ranges)
                           for ranges in self.peak_ranges])
        # Picking the max in a range always returns *something* (noise included),
        # which lifts every pitch class by a similar amount. Strip that floor so
        # real peaks stand out.
        chroma = chroma - 0.3 * np.roll(chroma, 7)      # discount ghost notes
        chroma = np.maximum(chroma - np.median(chroma), 0.0)
        return chroma / (np.linalg.norm(chroma) + 1e-9)

    def match(self, chroma):
        s = self.templates @ chroma
        return (s - self.flat) / (1 - self.flat)

    def detect(self, block):
        # Slide the new block into the rolling buffer
        self.buffer = np.roll(self.buffer, -len(block))
        self.buffer[-len(block):] = block

        if np.sqrt(np.mean(block ** 2)) < self.silence_threshold:
            self.last_match = 0.0
            return None

        chroma = self.chromagram(self.buffer)
        m = self.match(chroma)
        best = int(np.argmax(m))
        self.last_match = float(np.clip(m[best], 0.0, 1.0))
        return self.names[best] if self.last_match >= self.min_match else None


def detect_chords(y, sr, hop_seconds=0.05, smooth_frames=5, min_seconds=0.15,
                  min_match=None, window=WINDOW):
    det = ChordDetector(sample_rate=sr, window=window)
    if min_match is not None:
        det.min_match = min_match
    hop = max(1, int(hop_seconds * sr))
    duration = len(y) / sr

    # 1. One label per hop, timed at the centre of the audio it describes
    labels, centers = [], []
    for i in range(0, len(y) - hop + 1, hop):
        labels.append(det.detect(y[i:i + hop]) or "N")
        centers.append((i + hop - det.window / 2) / sr)
    if not labels:
        return [(0.0, duration, "N")]

    # 2. Majority-vote smoothing
    half = smooth_frames // 2
    smooth = [Counter(labels[max(0, k - half):k + half + 1]).most_common(1)[0][0]
              for k in range(len(labels))]

    # 3. Merge equal neighbours into [start, end, name]
    chords = []
    for k, name in enumerate(smooth):
        if chords and chords[-1][2] == name:
            continue
        start = 0.0 if not chords else max(0.0, centers[k] - hop_seconds / 2)
        if chords:
            chords[-1][1] = start
        chords.append([start, 0.0, name])
    chords[-1][1] = duration

    # 4. Absorb blips shorter than min_seconds into the previous chord
    cleaned = []
    for a, b, n in chords:
        if b <= a:
            continue
        if cleaned and (b - a < min_seconds or cleaned[-1][2] == n):
            cleaned[-1][1] = b
        else:
            cleaned.append([a, b, n])
    if len(cleaned) > 1 and cleaned[0][1] - cleaned[0][0] < min_seconds:
        cleaned[1][0] = 0.0                      # blip at the very start
        cleaned.pop(0)
    return [(a, b, n) for a, b, n in cleaned]


# ----------------------------------------------------------------------
# Offline, beat-synchronous detection
# ----------------------------------------------------------------------

def _viterbi(emis, stay):
    """Most likely state path. emis: (T, K) log-scale scores.

    Every state has the same probability `stay` of holding and shares the rest
    equally between all other states, so each step is O(K) rather than O(K^2).
    """
    T, K = emis.shape
    log_stay = np.log(stay)
    log_move = np.log((1.0 - stay) / (K - 1))
    delta = emis[0].copy()
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        move = delta.max() + log_move
        keep = (delta + log_stay) >= move
        back[t] = np.where(keep, np.arange(K), delta.argmax())
        delta = np.where(keep, delta + log_stay, move) + emis[t]
    path = [int(delta.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return path[::-1]


def detect_chords_beat_sync(y, sr, beats, window=16384, hop_seconds=0.1,
                            stay=0.7, beta=10.0, min_match=0.1, tuning=None,
                            harmonic_only=True, prior_weight=1.0):
    """Offline chord labelling: one chord per beat, smoothed with Viterbi.

    Returns [(start_s, end_s, name), ...] covering the track; "N" = no chord.
      beats          beat times in seconds (e.g. from Beat This!)
      window         analysis window in samples. 16384 at 22050 Hz gives the
                     paper's 1.35 Hz bins; offline there is no latency cost
      hop_seconds    spacing of the chroma frames that get averaged per beat
      stay           prior probability of keeping the same chord on the next
                     beat. Higher = fewer chord changes
      beta           how strongly the match scores outweigh that prior.
                     Lower = fewer chord changes
      min_match      beats whose chosen chord scores below this become "N"
      tuning         semitone offset from A440; None = estimate from the audio
      harmonic_only  run harmonic/percussive separation first, so drums don't
                     smear the chroma (skip if you already feed in a stem)
      prior_weight   weight of the second pass that favours chords which show
                     up often in the first pass. 1.0 = original behaviour; lower
                     it (0.3, or 0 to switch it off) so a chord that appears
                     for only a beat or two can survive
    """
    import librosa                      # kept local so live use doesn't need it

    y = np.asarray(y, dtype=np.float32)
    duration = len(y) / sr
    if tuning is None:
        tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    det = ChordDetector(sample_rate=sr, window=window, tuning=tuning)

    yh = librosa.effects.harmonic(y, margin=4) if harmonic_only else y
    if len(yh) < window:
        yh = np.pad(yh, (0, window - len(yh)))

    # Chroma every hop, each frame timed at the centre of its window
    hop = max(1, int(hop_seconds * sr))
    starts = np.arange(0, len(yh) - window + 1, hop)
    chroma = np.stack([det.chromagram(yh[i:i + window]) for i in starts])
    times = (starts + window / 2) / sr

    # Beat intervals (np.unique sorts and drops zero-length intervals)
    edges = np.unique(np.clip(
        np.concatenate([[0.0], np.asarray(beats, dtype=float), [duration]]),
        0.0, duration))
    if len(edges) < 2:
        return [(0.0, duration, "N")]

    # Average the chroma inside each beat, then score every chord
    scores = []
    for a, b in zip(edges[:-1], edges[1:]):
        inside = (times >= a) & (times < b)
        if inside.any():
            c = chroma[inside].mean(axis=0)
        else:                                    # beat shorter than a hop
            c = chroma[np.argmin(np.abs(times - (a + b) / 2))]
        scores.append(det.match(c / (np.linalg.norm(c) + 1e-9)))
    scores = np.array(scores)                    # (n_beats, n_chords)

    # Sticky path through the chords, then merge equal neighbours
    path = _viterbi(beta * scores, stay)
    share = np.bincount(path, minlength=scores.shape[1]) / len(path)
    path = _viterbi(beta * scores + prior_weight * np.log(share + 0.01), stay) # run a second pass weighted on the chords that actually show up a lot
    out = []
    for k, ci in enumerate(path):
        name = det.names[ci] if scores[k, ci] >= min_match else "N"
        if out and out[-1][2] == name:
            out[-1][1] = float(edges[k + 1])
        else:
            out.append([float(edges[k]), float(edges[k + 1]), name])
    return [(a, b, n) for a, b, n in out]
