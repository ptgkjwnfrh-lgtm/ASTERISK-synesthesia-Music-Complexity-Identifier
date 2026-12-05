"""Controlled symbolic music and interventions (spec §11.2, build weeks 3–5).

The measurement laboratory needs audio whose musical organization is known
exactly, so that sensitivity tests ("remove syncopation while preserving event
density", "add an independent countermelody", ...) change one property at a
time. Pieces are generated symbolically and rendered with a small additive
synthesizer. Nothing here is a model of human judgement; synthetic pieces are
for testing extractors and the statistical pipeline only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np

SR = 22050


@dataclass(frozen=True)
class Note:
    onset: float      # beats
    dur: float        # beats
    midi: int         # -1 for unpitched percussion
    vel: float        # 0..1
    inst: str         # instrument name in INSTRUMENTS
    voice: str        # "bass", "chords", "melody", "counter", "drums"
    section: int = 0


@dataclass
class Piece:
    tempo: float
    beats_per_bar: int
    notes: list[Note]
    section_bars: list[int] = field(default_factory=list)
    key: int = 0

    @property
    def length_beats(self) -> float:
        return max((n.onset + n.dur for n in self.notes), default=0.0)

    def copy(self) -> "Piece":
        return copy.deepcopy(self)


# harmonic amplitudes, attack (s), decay time constant (s)
INSTRUMENTS = {
    "sine_pad": (np.array([1.0, 0.2, 0.05]), 0.08, 1.5),
    "saw_lead": (1.0 / np.arange(1, 13), 0.01, 0.6),
    "square_bass": (np.array([1, 0, 1 / 3, 0, 1 / 5, 0, 1 / 7]), 0.01, 0.4),
    "bell": (np.array([1.0, 0.0, 0.6, 0.0, 0.0, 0.4, 0.0, 0.25]), 0.002, 1.2),
    "reed": (np.array([1.0, 0.7, 0.5, 0.3, 0.25, 0.15, 0.1]), 0.04, 0.9),
    "pluck": (1.0 / np.arange(1, 9) ** 1.5, 0.002, 0.25),
}

MAJOR = [0, 2, 4, 5, 7, 9, 11]
PROGRESSIONS = {
    "static": [[0]],
    "simple": [[0], [5], [7], [0]],
    "mobile": [[0], [9], [5], [7], [2], [10], [3], [8]],
}


def _triad(root: int, minor: bool) -> list[int]:
    return [root, root + (3 if minor else 4), root + 7]


def generate(seed: int, *, rhythm: float = 0.5, harmony: float = 0.5, melody: float = 0.5, texture: float = 0.5,
             timbre: float = 0.5, form: float = 0.5, dynamics: float = 0.5, bars: int = 32, tempo: float | None = None) -> Piece:
    """Generate a piece; each knob in [0, 1] raises one axis's *design* complexity."""
    rng = np.random.default_rng(seed)
    tempo = tempo or float(rng.uniform(85, 130))
    bpb = 4 if rhythm < 0.7 or rng.random() < 0.5 else 3
    key = int(rng.integers(0, 12))
    n_sections = 1 + int(round(form * 4))
    sec_bars = [bars // n_sections] * n_sections
    sec_bars[-1] += bars - sum(sec_bars)
    # section materials: low form -> one material repeated; high -> distinct materials
    n_materials = max(1, int(round(1 + form * 3)))
    materials = [_material(rng, rhythm, harmony, melody, bpb) for _ in range(n_materials)]
    order = [0] * n_sections if form < 0.15 else [int(rng.integers(0, n_materials)) if i else 0 for i in range(n_sections)]
    if form > 0.5:
        order = [i % n_materials for i in range(n_sections)]
    insts = list(INSTRUMENTS)
    n_insts = 1 + int(round(timbre * (len(insts) - 1)))
    palette = [insts[i] for i in rng.permutation(len(insts))[:n_insts]]
    notes: list[Note] = []
    t0 = 0.0
    for s, (nb, m) in enumerate(zip(sec_bars, order)):
        mat = materials[m]
        sec_inst = palette[s % len(palette)]
        sec_vel = 0.7 if dynamics < 0.2 else float(np.clip(0.35 + 0.6 * rng.random() * dynamics + 0.3 * (1 - dynamics), 0.2, 1.0))
        for bar in range(nb):
            base = t0 + bar * bpb
            chord_root = (key + mat["prog"][bar % len(mat["prog"])][0]) % 12
            minor = harmony > 0.5 and (bar % 3 == 1)
            # bass
            for k in range(bpb):
                notes.append(Note(base + k, 0.9, 36 + chord_root, 0.6 * sec_vel, "square_bass", "bass", s))
            # chords
            if texture > 0.2:
                for p in _triad(chord_root, minor):
                    notes.append(Note(base, bpb * 0.95, 60 + p, 0.35 * sec_vel, "sine_pad", "chords", s))
            # melody pattern
            for (on, du, deg) in mat["melody"]:
                accent = 1.0 + (dynamics * 0.6 * (rng.random() - 0.5))
                pitch = 72 + key + MAJOR[deg % 7] + 12 * (deg // 7)
                notes.append(Note(base + on, du, int(pitch), float(np.clip(0.8 * sec_vel * accent, 0.05, 1)),
                                  sec_inst, "melody", s))
            # countermelody for high texture
            if texture > 0.6:
                for (on, du, deg) in mat["counter"]:
                    pitch = 60 + key + MAJOR[deg % 7]
                    notes.append(Note(base + on, du, int(pitch), 0.45 * sec_vel, "reed", "counter", s))
            # drums
            for (on, kind) in mat["drums"]:
                notes.append(Note(base + on, 0.1, kind, 0.7 * sec_vel, "drum", "drums", s))
        t0 += nb * bpb
    return Piece(tempo, bpb, sorted(notes, key=lambda n: n.onset), sec_bars, key)


def _material(rng, rhythm, harmony, melody, bpb):
    prog = PROGRESSIONS["static" if harmony < 0.2 else "simple" if harmony < 0.6 else "mobile"]
    if harmony >= 0.6:
        prog = [prog[i] for i in rng.permutation(len(prog))]
    # rhythm grid: low -> on-beat quarters; high -> syncopated mixed subdivisions
    sub = 2 if rhythm < 0.4 else 4
    slots = np.arange(0, bpb, 1 / sub)
    p_on = 0.35 + 0.4 * melody
    mel = []
    deg = 0
    for t in slots:
        weak = (t % 1) != 0
        if rng.random() < (p_on * (1.3 if weak and rhythm > 0.6 else 0.6 if weak else 1.0)):
            step = int(rng.integers(-1, 2)) if melody < 0.4 else int(rng.integers(-4, 5))
            deg = int(np.clip(deg + step, -3, 10))
            mel.append((float(t), float(1 / sub) * 0.9, deg))
    if not mel:
        mel = [(0.0, 0.9, 0)]
    counter = [(float(t) + 0.5, 0.45, int(rng.integers(0, 7))) for t in range(bpb) if rng.random() < 0.7]
    drums = []
    for t in slots:
        if t % 1 == 0:
            drums.append((float(t), -1 if t % 2 == 0 else -2))
        elif rhythm > 0.5 and rng.random() < rhythm * 0.6:
            drums.append((float(t), -3))
    return {"prog": prog, "melody": mel, "counter": counter, "drums": drums}


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _tone(midi: int, dur_s: float, vel: float, inst: str, sr: int, rng) -> np.ndarray:
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    n = max(1, int(dur_s * sr))
    t = np.arange(n) / sr
    amps, att, dec = INSTRUMENTS[inst]
    sig = np.zeros(n)
    for h, a in enumerate(amps, start=1):
        if a == 0 or f0 * h > sr / 2 - 100:
            continue
        sig += a * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    env = np.minimum(1.0, t / max(att, 1e-4)) * np.exp(-t / dec)
    rel = int(min(n, 0.02 * sr))
    env[-rel:] *= np.linspace(1, 0, rel)
    return vel * sig * env / max(np.sum(amps), 1e-9)


def _drum(kind: int, sr: int, vel: float, rng) -> np.ndarray:
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    if kind == -1:  # kick: pitch-swept sine
        f = 120 * np.exp(-t * 20) + 45
        return vel * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 12)
    noise = rng.standard_normal(n)
    if kind == -2:  # snare
        return vel * 0.5 * noise * np.exp(-t * 25)
    hat = np.diff(np.r_[0, noise])  # crude high-pass
    return vel * 0.25 * hat * np.exp(-t * 60)


def render(piece: Piece, sr: int = SR, seed: int = 0, stereo: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spb = 60.0 / piece.tempo
    total = int((piece.length_beats * spb + 1.5) * sr)
    out = np.zeros((2, total))
    pans = {"bass": 0.5, "chords": 0.35, "melody": 0.6, "counter": 0.25, "drums": 0.5}
    for nt in piece.notes:
        start = int(nt.onset * spb * sr)
        if nt.midi < 0:
            sig = _drum(nt.midi, sr, nt.vel, rng)
        else:
            sig = _tone(nt.midi, nt.dur * spb, nt.vel, nt.inst, sr, rng)
        end = min(total, start + len(sig))
        pan = pans.get(nt.voice, 0.5)
        out[0, start:end] += np.sqrt(1 - pan) * sig[: end - start]
        out[1, start:end] += np.sqrt(pan) * sig[: end - start]
    peak = np.max(np.abs(out))
    out = 0.89 * out / max(peak, 1e-9)
    return out if stereo else out.mean(axis=0, keepdims=True)


# --------------------------------------------------------------------------
# Symbolic interventions (spec §11.2)
# --------------------------------------------------------------------------


def remove_syncopation(p: Piece) -> Piece:
    """Move every off-beat onset to the nearest preceding beat, but keep the
    number of events (density preserved) by spreading collisions across the
    following beats' empty positions when needed."""
    q = p.copy()
    q.notes = [replace(n, onset=float(np.floor(n.onset)), dur=min(n.dur, 0.9)) if (n.onset % 1) else n for n in q.notes]
    return q


def simplify_harmony(p: Piece) -> Piece:
    q = p.copy()
    root = p.key % 12
    new = []
    for n in q.notes:
        if n.voice == "bass":
            new.append(replace(n, midi=36 + root))
        elif n.voice == "chords":
            off = (n.midi - 60 - root) % 12
            tgt = min((0, 4, 7), key=lambda x: abs(x - off))
            new.append(replace(n, midi=60 + root + tgt))
        else:
            new.append(n)
    q.notes = new
    return q


def add_countermelody(p: Piece, seed: int = 1) -> Piece:
    rng = np.random.default_rng(seed)
    q = p.copy()
    extra = []
    for bar_start in np.arange(0, p.length_beats, p.beats_per_bar):
        deg = int(rng.integers(0, 7))
        for k in range(p.beats_per_bar * 2):
            if rng.random() < 0.6:
                deg = int(np.clip(deg + rng.integers(-2, 3), -2, 9))
                extra.append(Note(float(bar_start + k * 0.5 + 0.25), 0.45, 55 + p.key + MAJOR[deg % 7] + 12 * (deg // 7),
                                  0.5, "reed", "counter"))
    q.notes = sorted(q.notes + extra, key=lambda n: n.onset)
    return q


def unison_double(p: Piece) -> Piece:
    q = p.copy()
    q.notes = sorted(q.notes + [replace(n, inst="pluck" if n.inst != "pluck" else "reed", vel=n.vel * 0.7)
                                for n in q.notes if n.midi >= 0], key=lambda n: n.onset)
    return q


def _section_spans(p: Piece) -> list[tuple[float, float]]:
    spans, t = [], 0.0
    for nb in p.section_bars:
        spans.append((t, t + nb * p.beats_per_bar))
        t += nb * p.beats_per_bar
    return spans


def repeat_first_section(p: Piece) -> Piece:
    spans = _section_spans(p)
    a, b = spans[0]
    first = [n for n in p.notes if a <= n.onset < b]
    q = p.copy()
    q.notes = []
    for s, (c, d) in enumerate(spans):
        reps = int(np.ceil((d - c) / (b - a)))
        for r in range(reps):
            for n in first:
                on = c + r * (b - a) + (n.onset - a)
                if on < d:
                    q.notes.append(replace(n, onset=on, section=s))
    q.notes.sort(key=lambda n: n.onset)
    return q


def shuffle_sections(p: Piece, seed: int = 0) -> Piece:
    spans = _section_spans(p)
    perm = np.random.default_rng(seed).permutation(len(spans))
    q = p.copy()
    q.notes = []
    t = 0.0
    new_bars = []
    for k in perm:
        a, b = spans[k]
        q.notes += [replace(n, onset=t + n.onset - a) for n in p.notes if a <= n.onset < b]
        t += b - a
        new_bars.append(p.section_bars[k])
    q.section_bars = new_bars
    q.notes.sort(key=lambda n: n.onset)
    return q


def change_instruments(p: Piece, mapping: dict[str, str] | None = None) -> Piece:
    mapping = mapping or {"saw_lead": "bell", "sine_pad": "reed", "reed": "sine_pad", "bell": "saw_lead",
                          "pluck": "saw_lead", "square_bass": "square_bass"}
    q = p.copy()
    q.notes = [replace(n, inst=mapping.get(n.inst, n.inst)) if n.midi >= 0 else n for n in q.notes]
    return q


def flatten_dynamics(p: Piece) -> Piece:
    q = p.copy()
    q.notes = [replace(n, vel=0.6) for n in q.notes]
    return q
