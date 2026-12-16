"""
Chord-detector configuration (realtime/chords/config.py).

Everything the live detector reads lives here. The values are checked when
this module is imported, so a bad setting fails immediately with a readable
message instead of quietly producing wrong chords later.

The offline path (detect_chords_beat_sync) takes its own sample rate, window
and min_match as arguments and does not read WINDOW or MIN_MATCH from here.
"""

import warnings

# ----------------------------------------------------------------------
# Audio input
# ----------------------------------------------------------------------

DEVICE = None          # input device index or name; None = system default
SAMPLE_RATE = 44100    # samples per second
BLOCK_SIZE = 1024      # samples handed to your code per callback
CHANNELS = 1           # 1 = mono, 2 = stereo

# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

WINDOW = 16384          # samples per analysis frame (frequency resolution is
                       # SAMPLE_RATE / WINDOW; latency is WINDOW / SAMPLE_RATE)
SILENCE_THRESHOLD = 0.001   # block RMS below this counts as "no music"
                            # (0.001 is about -60 dBFS)
MIN_MATCH = 0.5        # confidence threshold (0 = flat chroma, 1 = perfect
                       # match); retune by printing det.last_match

# ----------------------------------------------------------------------
# Chords
# ----------------------------------------------------------------------

NOTES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Every shape the detector knows how to build, in semitones above the root.
# Left out on purpose because their note sets repeat at several roots, so
# the detector could not tell them apart: aug, dim7, and 6 (same notes as m7).
ALL_CHORD_SHAPES = {
    "":     [0, 4, 7],
    "m":    [0, 3, 7],
    "5":    [0, 7],              # power chord, for distorted guitar
    "7":    [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "m7":   [0, 3, 7, 10],
    "sus2": [0, 2, 7],           # Csus2 has the same notes as Fsus4 ...
    "sus4": [0, 5, 7],           # ... so enable at most one of the two
    "dim":  [0, 3, 6],
}

# The ones actually in use. Add a suffix here to turn it on, e.g.
# ("", "m", "7"). Order only matters for tie-breaking.
ENABLED_CHORDS = ("", "m", "5", "7", "maj7", "m7")

# Full chord-label aliases. The target must describe the same pitch classes.
# These are useful when a reference uses a name the live detector cannot
# distinguish (for example, C6 and Am7 contain the same four pitch classes).
CHORD_ALIASES = {
    "C6": "Am7", "D6": "Bm7", "E6": "C#m7", "F6": "Dm7",
    "G6": "Em7", "A6": "F#m7", "B6": "G#m7",
    "Bb6": "Gm7", "Eb6": "Cm7", "Ab6": "Fm7",
    "Db6": "Bbm7", "Gb6": "Ebm7",
}

# Alternate suffix spellings (major/minor labels).
CHORD_SUFFIX_ALIASES = {
    "maj": "", "M": "", "major": "",
    "min": "m", "minor": "m",
}

CHORD_SHAPES = {s: ALL_CHORD_SHAPES[s] for s in ENABLED_CHORDS
                if s in ALL_CHORD_SHAPES}      # unknown names are reported below

# ----------------------------------------------------------------------
# Derived values (read-only; change the settings above instead)
# ----------------------------------------------------------------------

BIN_HZ = SAMPLE_RATE / WINDOW          # FFT bin spacing
LATENCY_S = WINDOW / SAMPLE_RATE       # audio a frame needs before it is full
_LOWEST_NOTE_HZ = 130.81               # C3; keep equal to F_C3 in chord_detector.py


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

def _validate() -> None:
    errors: list[str] = []

    def is_int(x):
        return isinstance(x, int) and not isinstance(x, bool)

    if not (is_int(SAMPLE_RATE) and SAMPLE_RATE > 0):
        errors.append(f"SAMPLE_RATE must be a positive integer, got {SAMPLE_RATE!r}")
    if not (is_int(WINDOW) and WINDOW > 0):
        errors.append(f"WINDOW must be a positive integer, got {WINDOW!r}")
    if not (is_int(BLOCK_SIZE) and BLOCK_SIZE > 0):
        errors.append(f"BLOCK_SIZE must be a positive integer, got {BLOCK_SIZE!r}")
    elif is_int(WINDOW) and BLOCK_SIZE > WINDOW:
        errors.append(f"BLOCK_SIZE ({BLOCK_SIZE}) must not exceed WINDOW ({WINDOW})")
    if CHANNELS not in (1, 2):
        errors.append(f"CHANNELS must be 1 or 2, got {CHANNELS!r}")
    if not (0 <= SILENCE_THRESHOLD < 1):
        errors.append(f"SILENCE_THRESHOLD must be in [0, 1), got {SILENCE_THRESHOLD!r}")
    if not (0 <= MIN_MATCH <= 1):
        errors.append(f"MIN_MATCH must be in [0, 1], got {MIN_MATCH!r}")

    if len(NOTES) != 12 or len(set(NOTES)) != 12:
        errors.append("NOTES must hold 12 distinct names, C first")

    if not ENABLED_CHORDS:
        errors.append("ENABLED_CHORDS is empty; enable at least one chord type")
    for s in ENABLED_CHORDS:
        if s not in ALL_CHORD_SHAPES:
            errors.append(f"ENABLED_CHORDS has {s!r}, which is not in ALL_CHORD_SHAPES "
                          f"(known: {', '.join(repr(k) for k in ALL_CHORD_SHAPES)})")

    for alias, target in CHORD_ALIASES.items():
        if not isinstance(alias, str) or not alias or not isinstance(target, str) or not target:
            errors.append(f"CHORD_ALIASES has invalid mapping {alias!r}: {target!r}")
    for alias, target in CHORD_SUFFIX_ALIASES.items():
        if not isinstance(alias, str) or not alias or target not in ALL_CHORD_SHAPES:
            errors.append(f"CHORD_SUFFIX_ALIASES has invalid mapping {alias!r}: {target!r}")

    for suffix, shape in ALL_CHORD_SHAPES.items():
        ok = (len(shape) >= 2 and shape[0] == 0
              and all(is_int(n) and 0 <= n < 12 for n in shape)
              and all(a < b for a, b in zip(shape, shape[1:])))
        if not ok:
            errors.append(f"shape {suffix!r} = {shape}: must be 2+ strictly "
                          f"increasing semitones in 0..11, starting at 0")

    # Two enabled chords with identical notes are indistinguishable.
    seen: dict[frozenset, tuple[str, str]] = {}      # notes -> (name, suffix)
    reported: set[frozenset] = set()
    for suffix, shape in CHORD_SHAPES.items():
        if not all(is_int(n) for n in shape):
            continue                                  # bad shape, already reported
        for root in range(12):
            pcs = frozenset((root + n) % 12 for n in shape)
            name = NOTES[root] + suffix
            if pcs not in seen:
                seen[pcs] = (name, suffix)
                continue
            other, other_suffix = seen[pcs]
            pair = frozenset((suffix, other_suffix))
            if pair not in reported:
                reported.add(pair)
                errors.append(f"{other} and {name} are made of the same notes, so the "
                              f"detector cannot tell them apart; disable one of "
                              f"those two chord types")

    if errors:
        raise ValueError("config.py has problems:\n  - " + "\n  - ".join(errors))

    # Soft check: peaks closer than the Hamming main lobe (about 2 bins) smear.
    semitone_gap = _LOWEST_NOTE_HZ * (2 ** (1 / 12) - 1)
    if BIN_HZ > semitone_gap / 2:
        warnings.warn(
            f"WINDOW={WINDOW} at {SAMPLE_RATE} Hz gives {BIN_HZ:.1f} Hz bins; the "
            f"lowest semitone gap is {semitone_gap:.1f} Hz, so neighbouring notes "
            f"may smear. A window of {_suggest_window()} samples fixes that "
            f"(latency {_suggest_window() / SAMPLE_RATE * 1000:.0f} ms).",
            stacklevel=2,
        )


def _suggest_window() -> int:
    """Smallest power of two whose bins are at most half a semitone at C3."""
    gap = _LOWEST_NOTE_HZ * (2 ** (1 / 12) - 1)
    w = 1024
    while SAMPLE_RATE / w > gap / 2:
        w *= 2
    return w


def check_audio() -> None:
    """Optional: confirm the sound card will open with these settings.
    Call it once before starting a stream (needs sounddevice)."""
    import sounddevice as sd
    try:
        sd.check_input_settings(device=DEVICE, channels=CHANNELS,
                                samplerate=SAMPLE_RATE)
    except Exception as e:
        info = sd.query_devices(DEVICE, "input")
        raise RuntimeError(
            f"cannot open input {info['name']!r} with {CHANNELS} channel(s) at "
            f"{SAMPLE_RATE} Hz ({e}). It offers {info['max_input_channels']} "
            f"input channel(s) and a default rate of "
            f"{info['default_samplerate']:.0f} Hz."
        ) from e


_validate()
