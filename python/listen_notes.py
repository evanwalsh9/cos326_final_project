import argparse
import sys
import sounddevice as sd
import librosa
import queue
from chord_detector import ChordDetector
from collections import Counter
import re
import numpy as np

FMIN, FMAX = 70.0, 1600.0       # guitar frequency range

audio_queue = queue.Queue()

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY = {  # suffix -> semitone offsets from the root
    "": [0, 4, 7], "m": [0, 3, 7], "min": [0, 3, 7],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "dim": [0, 3, 6], "aug": [0, 4, 8],
    "sus2": [0, 2, 7], "sus4": [0, 5, 7], "5": [0, 7],
}

def chord_to_pcs(name):
    m = re.match(r"^([A-G])([#b]?)(.*)$", name or "")
    if not m:
        return []
    root = NOTE_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    q = m.group(3)
    offsets = QUALITY.get(q) or ([0, 3, 7] if q.startswith("m") and not q.startswith("maj")
                                 else [0, 4, 7])
    return sorted((root + o) % 12 for o in offsets)

def is_chord(x, SR, thresh=0.25, harm_tol=0.03, n_peaks=10):
    n = len(x)
    S = np.abs(np.fft.rfft(x * np.hanning(n), n=8 * n)) ** 2   
    f = np.fft.rfftfreq(8 * n, 1 / SR)
    band = (f >= FMIN) & (f <= FMAX)
    S, f = S[band], f[band]
    pk = np.where((S[1:-1] > S[:-2]) & (S[1:-1] >= S[2:]))[0] + 1
    if len(pk) < 3:
        return False
    pk = pk[np.argsort(S[pk])[::-1][:n_peaks]]
    f0, e0 = f[pk[0]], S[pk[0]]
    pc = lambda hz: int(round(69 + 12 * np.log2(hz / 440.0))) % 12
    seen, strong = {pc(f0)}, 0
    for i in pk[1:]:
        r = f[i] / f0
        h = round(r)
        if h >= 1 and abs(r - h) / h < harm_tol:   
            continue
        if S[i] < thresh * e0 or pc(f[i]) in seen:
            continue
        seen.add(pc(f[i]))
        strong += 1
    return strong >= 2


# Detects the strongest peak and returns the correstponding pitch class for it
# If there are secondary and tertiary frequencies that are above a certain 
# chord threshold, then the monophonic input stream is disabled, and the chord 
# detector (borrowed from synesthesia_project) takes over as the primary input
# stream to the SMT solver
def pitch_classes(x, SR, rel=None, max_cents=40, noise_gate=0.01, clarity=0.8,
                  chord=None, chord_thresh=0.25):
    x = x - np.mean(x)
    if np.sqrt(np.mean(x ** 2)) < noise_gate:
        return []
    if chord and chord != "N" and is_chord(x, SR, chord_thresh):
        pcs = ChordDetector.pitch_classes(chord)      
        if pcs:
            return sorted(pcs)
    n = len(x)
    F = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(F * np.conj(F))[:n]
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])
    tau = np.arange(n)
    m = cs[n - tau] + (cs[n] - cs[tau])
    nsdf = 2 * acf / np.maximum(m, 1e-12)          

    tmin = max(2, int(SR / FMAX))
    tmax = min(int(SR / FMIN), n - 2)
    neg = np.where(nsdf[:tmax + 1] < 0)[0]
    if len(neg) == 0:
        return []
    start = max(int(neg[0]), tmin)
    seg = nsdf[start:tmax + 1]
    if len(seg) < 3:
        return []
    mid = seg[1:-1]
    idx = np.where((mid > seg[:-2]) & (mid >= seg[2:]) & (mid > 0))[0] + 1
    if len(idx) == 0:
        return []
    vals = seg[idx]
    best = vals.max()

    # return early if there is no clear note peak
    if best < clarity:                        
        return []

    i = idx[np.argmax(vals >= 0.9 * best)]          
    a, b, c = seg[i - 1], seg[i], seg[i + 1]
    d = a - 2 * b + c
    delta = 0.5 * (a - c) / d if d != 0 else 0.0
    f0 = SR / (start + i + delta)

    # use MIDI standard values to place into a pitch class 0-11
    midi = 69 + 12 * np.log2(f0 / 440.0)
    r = round(midi)
    if abs(100 * (midi - r)) > max_cents:
        return []
    return [int(r) % 12]

def detect_chords(x, SR, hop_seconds=0.05, smooth_frames=5, min_seconds=0.15,
                  min_match=None, window=8192):
    det = ChordDetector(sample_rate=SR, window=window)
    if min_match is not None:
        det.min_match = min_match
    hop = max(1, int(hop_seconds * SR))
    duration = len(x) / SR

    labels, centers = [], []
    for i in range(0, len(x) - hop + 1, hop):
        labels.append(det.detect(x[i:i + hop]) or "N")
        centers.append((i + hop - det.window / 2) / SR)
    if not labels:
        return [(0.0, duration, "N")]


    half = smooth_frames // 2
    smooth = [Counter(labels[max(0, k - half):k + half + 1]).most_common(1)[0][0]
              for k in range(len(labels))]
    chords = []
    for k, name in enumerate(smooth):
        if chords and chords[-1][2] == name:
            continue
        start = 0.0 if not chords else max(0.0, centers[k] - hop_seconds / 2)
        if chords:
            chords[-1][1] = start
        chords.append([start, 0.0, name])
    chords[-1][1] = duration

    cleaned = []
    for a, b, n in chords:
        if b <= a:
            continue
        if cleaned and (b - a < min_seconds or cleaned[-1][2] == n):
            cleaned[-1][1] = b
        else:
            cleaned.append([a, b, n])
    if len(cleaned) > 1 and cleaned[0][1] - cleaned[0][0] < min_seconds:
        cleaned[1][0] = 0.0                      
        cleaned.pop(0)
    return [(a, b, n) for a, b, n in cleaned]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("device")
    ap.add_argument("--rate", type=int, default=44100)
    ap.add_argument("--block", type=int, default=1024)    # samples per callback
    ap.add_argument("--window", type=int, default=1680)   # samples analysed each time
    ap.add_argument("--rel", type=float, default=0.3)
    ap.add_argument("--noise-gate", dest="noise_gate", type=float, default=0.01)
    ap.add_argument("--chord-thresh", dest="chord_thresh", type=float, default=0.25)
    a = ap.parse_args()
    device = a.device
    if device is None:
        print(sd.query_devices(), file=sys.stderr)      
        device = input("select an audio device: ")
    if (str(device).isdigit()):
        device = int(device) 
    else:
        device = device 

    buf = np.zeros(a.window)
    count = 0
    hold = 0
    det = ChordDetector(sample_rate=a.rate, window=8192)
    chord = "N"
    def callback(indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        audio_queue.put(indata[:,0].copy())
        

    with sd.InputStream(device=device, channels=1, samplerate=a.rate,
                        blocksize=a.block, callback=callback):
        print("streaming guitar USB input...", file=sys.stderr)
        while True:
            chunk = audio_queue.get()
            buf = np.concatenate([buf, chunk])[-a.window:]
            label = det.detect(chunk)                 
            if label:
                chord, hold = label, 6                
            elif hold > 0:
                hold -= 1
            else:
                chord = "N"

            t = count * a.block / a.rate
            count += 1
            pcs = pitch_classes(buf, a.rate, a.rel, noise_gate=a.noise_gate,
                                chord=chord, chord_thresh=a.chord_thresh)
            if pcs:
                line = f"{t:.3f} " + " ".join(map(str, pcs))
                if len(pcs) > 1:              
                    line += f" {chord}"
                sys.stdout.write(line + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
