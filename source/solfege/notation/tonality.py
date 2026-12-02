"""Explicit tonic/mode semantics; pentatonic labels are not inferred from note sets."""
from functools import lru_cache
import re

TONICS = ("C","C#","Db","D","D#","Eb","E","F","F#","Gb","G","G#","Ab","A","A#","Bb","B","Cb")
MODES = {
    "major": ("大调 / 伊奥尼亚", (0,2,4,5,7,9,11), (0,1,2,3,4,5,6)),
    "natural_minor": ("自然小调 / 爱奥尼亚", (0,2,3,5,7,8,10), (0,1,2,3,4,5,6)),
    "harmonic_minor": ("和声小调", (0,2,3,5,7,8,11), (0,1,2,3,4,5,6)),
    "melodic_minor": ("传统旋律小调", (0,2,3,5,7,9,11), (0,1,2,3,4,5,6)),
    "dorian": ("多利亚", (0,2,3,5,7,9,10), (0,1,2,3,4,5,6)),
    "phrygian": ("弗里几亚", (0,1,3,5,7,8,10), (0,1,2,3,4,5,6)),
    "lydian": ("利底亚", (0,2,4,6,7,9,11), (0,1,2,3,4,5,6)),
    "mixolydian": ("混合利底亚", (0,2,4,5,7,9,10), (0,1,2,3,4,5,6)),
    "locrian": ("洛克里亚", (0,1,3,5,6,8,10), (0,1,2,3,4,5,6)),
    "gong": ("宫五声", (0,2,4,7,9), (0,1,2,4,5)),
    "shang": ("商五声", (0,2,5,7,10), (0,1,3,4,6)),
    "jue": ("角五声", (0,3,5,8,10), (0,2,3,5,6)),
    "zhi": ("徵五声", (0,2,5,7,9), (0,1,3,4,5)),
    "yu": ("羽五声", (0,3,5,7,10), (0,2,3,4,6)),
}
ALIASES = {"ionian":"major","aeolian":"natural_minor","minor":"natural_minor",
           "maj":"major","min":"natural_minor","m":"natural_minor",
           "dor":"dorian","phr":"phrygian","lyd":"lydian","mix":"mixolydian","loc":"locrian"}
ABC_SUFFIX = {"major":"", "natural_minor":"m", "harmonic_minor":"m", "melodic_minor":"m",
              "dorian":"Dor","phrygian":"Phr","lydian":"Lyd","mixolydian":"Mix","locrian":"Loc"}


def resolve(key, mode=None):
    match = re.fullmatch(r"([A-G](?:#|b)?)(?:\s*([A-Za-z_]+))?", key.strip())
    if not match or match[1] not in TONICS:
        raise ValueError(f"Unsupported tonic/key: {key}")
    root, suffix = match.groups()
    implied = ALIASES.get((suffix or "major").lower(), (suffix or "major").lower())
    chosen = ALIASES.get(mode.lower(), mode.lower()) if mode else implied
    if implied not in MODES or chosen not in MODES:
        raise ValueError(f"Unsupported mode: {mode or suffix}")
    if suffix and mode and chosen != implied and not (implied == "natural_minor" and chosen in ("harmonic_minor","melodic_minor")):
        raise ValueError("ABC key suffix conflicts with mode metadata")
    return root, chosen


@lru_cache(maxsize=256)
def info(root, mode):
    from music21 import pitch, key
    root, mode = resolve(root, mode)
    tonic = pitch.Pitch(root.replace("b","-"))
    pc = int(tonic.pitchClass)
    offsets = MODES[mode][1]
    allowed = frozenset((pc+i)%12 for i in offsets)
    if mode == "melodic_minor":
        allowed |= frozenset((pc+i)%12 for i in MODES["natural_minor"][1])
    base = mode if mode in ("dorian","phrygian","lydian","mixolydian","locrian") else (
        "minor" if mode.endswith("minor") or mode in ("jue","yu") else "major")
    sig = key.Key(root.replace("b","-"), base)
    return pc, allowed, {p.step:int(p.accidental.alter) for p in sig.alteredPitches}, sig.sharps < 0


def allowed_note(root, mode, pitch, previous=None):
    tonic, allowed, _, _ = info(root, mode)
    if mode != "melodic_minor" or previous is None or pitch == previous:
        return pitch % 12 in allowed
    offsets = MODES["melodic_minor" if pitch > previous else "natural_minor"][1]
    return (pitch-tonic)%12 in offsets


def violations(root, mode, events):
    """Strict adjacent-note teaching policy. Repeats retain pitch; rests start a new phrase."""
    events = list(events)
    previous, bad = None, 0
    for index, event in enumerate(events):
        if event.pitch is None:
            previous = None
            continue
        reference = previous
        if mode == "melodic_minor" and reference is None:
            following = next((e.pitch for e in events[index+1:] if e.pitch is None or e.pitch != event.pitch), None)
            # First note uses the first non-repeated outgoing motion, if any.
            if following is not None:
                reference = event.pitch-(1 if following > event.pitch else -1)
        bad += not allowed_note(root, mode, event.pitch, reference)
        previous = event.pitch
    return bad


@lru_cache(maxsize=256)
def spellings(root, mode):
    from music21 import pitch
    tonic = pitch.Pitch(root.replace("b","-"))
    letters, naturals = "CDEFGAB", {"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
    result = {}
    variants = [mode,"natural_minor"] if mode == "melodic_minor" else [mode]
    for variant in variants:
        for offset, degree in zip(MODES[variant][1],MODES[variant][2]):
            pc = (int(tonic.pitchClass)+offset)%12
            letter = letters[(letters.index(tonic.step)+degree)%7]
            alter = (pc-naturals[letter]+6)%12-6
            result[pc] = (letter,alter)
    return result


def abc_key(root, mode):
    return root+ABC_SUFFIX.get(mode, "")
