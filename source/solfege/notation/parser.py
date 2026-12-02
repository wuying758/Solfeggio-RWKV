"""Exact-rational, single-voice musical interpretation of ABC notation events.

This deliberately does not claim full ABC 2.1 conformance. Unsupported sounding
constructs fail explicitly rather than silently losing notes. Original notation
is returned unchanged; timing is an additional view, not a replacement score.
"""
from fractions import Fraction
import re

from solfege.notation.events import lex_abc
from solfege.notation.tonality import ALIASES, MODES, allowed_note


def ordinary_clef(text):
    """Non-transposing display clefs only; do not guess sounding parameters."""
    return re.fullmatch(r"(?:clef=)?(?:treble|bass|alto|tenor|perc|none)[1-5]?", text) is not None


def fraction(text):
    if len(text) > 64:
        raise ValueError("Numeric ABC value is too long")
    try:
        value = Fraction(text)
    except (ValueError,ZeroDivisionError) as exc:
        raise ValueError(f"Invalid fraction: {text}") from exc
    if value <= 0:
        raise ValueError("ABC duration must be positive")
    return value


def length_multiplier(text):
    if not text:
        return Fraction(1)
    if "/" not in text:
        return fraction(text)
    numerator,denominator = text.split("/",1)
    if denominator and not denominator.startswith("/"):
        return fraction(f"{numerator or '1'}/{denominator}")
    if denominator.strip("/") or text.count("/") > 16:
        raise ValueError(f"Unsupported short fraction: {text}")
    return fraction(f"{numerator or '1'}/{2**text.count('/')}")


def meter_capacity(text):
    text = text.strip()
    if text == "none":
        return None
    text = {"C":"4/4","C|":"2/2"}.get(text,text)
    match = re.fullmatch(r"\(?([0-9]+(?:\+[0-9]+)*)\)?/([0-9]+)",text)
    if not match or len(text)>64:
        raise ValueError(f"Unsupported meter: {text}")
    numerator = sum(int(n) for n in match[1].split("+"))
    if numerator > 128:
        raise ValueError("Meter numerator exceeds supported safety limit")
    return fraction(f"{numerator}/{match[2]}")*4  # quarter-note units


def key_signature(text,mode_metadata=None):
    from music21 import key
    text = text.strip()
    if text in ("none",""):
        if mode_metadata:
            raise ValueError("A mode tag requires a tonal key")
        return None,None,{}
    match = re.match(r"([A-G](?:#|b)?)(?:\s*(major|minor|ionian|aeolian|mixolydian|dorian|phrygian|lydian|locrian|maj|min|mix|dor|phr|lyd|loc|m))?(?=\s|$)",text,re.I)
    if not match:
        raise ValueError(f"Unsupported ABC key: {text}")
    root,suffix = match.groups()
    root = root[0].upper()+root[1:]
    implied = ALIASES.get((suffix or "major").lower(),(suffix or "major").lower())
    mode = ALIASES.get(mode_metadata,mode_metadata) if mode_metadata else implied
    if mode not in MODES:
        raise ValueError(f"Unsupported mode metadata: {mode}")
    if suffix and mode_metadata and mode != implied and not (implied == "natural_minor" and mode in ("harmonic_minor","melodic_minor")):
        raise ValueError("Key suffix conflicts with mode metadata")
    base_mode = "minor" if implied == "natural_minor" else implied
    signature = {p.step:int(p.accidental.alter) for p in key.Key(root.replace("b","-"),base_mode).alteredPitches}
    tail = text[match.end():].strip()
    if tail.startswith("exp"):
        signature = {}
        tail = tail[3:].strip()
    for item in tail.split():
        accidental = re.fullmatch(r"(\^{1,2}|_{1,2}|=)([A-Ga-g])",item)
        if accidental:
            signature[accidental[2].upper()] = accidental[1].count("^")-accidental[1].count("_")
        elif ordinary_clef(item):
            pass
        else:
            raise ValueError(f"Unsupported key/clef parameter: {item}")
    return root,mode,signature


def analyze_abc(text):
    events = lex_abc(text)
    meter,unit = "none",None
    root,mode,signature = None,None,{}
    mode_metadata = None
    bars,current,accidentals,notes = [],[],{},[]
    bar_meter,capacity = meter,None
    initial_root,initial_mode = None,None
    voices,tunes = set(),0
    tuplet,pending_acc,broken,tied = None,None,None,None
    slurs,grace = 0,False
    warnings = set()
    initial_meter = None
    saw_key = False

    def field(event):
        nonlocal meter,unit,root,mode,signature,bar_meter,capacity,tunes,saw_key,initial_root,initial_mode,initial_meter
        inline = event.kind.startswith("INLINE_")
        value = event.value[1:-1] if inline else event.value.rstrip("\r\n")
        name,value = value.split(":",1)
        value = value.strip()
        if name == "X":
            tunes += 1
            if tunes > 1:
                raise ValueError("Analyze one ABC tune at a time, not a tune book")
        elif name == "M":
            if any(not n["grace"] for n in current):
                raise ValueError("Meter changes must occur at bar boundaries")
            meter = value
            capacity = meter_capacity(meter)
            bar_meter = meter
            if initial_meter is None:
                initial_meter = meter
        elif name == "L":
            unit = fraction(value)*4
        elif name == "K":
            if value != "none" and ordinary_clef(value):
                # A display-only change is not a key change or accidental reset.
                if not saw_key:
                    root,mode,signature = key_signature("C",mode_metadata)
            else:
                root,mode,signature = key_signature(value,mode_metadata)
                accidentals.clear()
            saw_key = True
            if initial_root is None:
                initial_root,initial_mode = root,mode
        elif name == "V":
            voice = value.split()[0] if value else ""
            if not voice:
                raise ValueError("Voice ID is missing")
            voices.add(voice)
            if len(voices) > 1:
                raise ValueError("Multiple voices are outside single-melody validation")
            if any(p.startswith(("transpose=","octave=")) or (p.startswith("clef=") and ("-8" in p or "+8" in p)) for p in value.split()[1:]):
                raise ValueError("Voice transposition is not yet interpreted")
        elif name == "I":
            if any(s in value for s in ("propagate-accidentals","transpose","octave","abc-include")):
                raise ValueError("Unsupported sounding ABC instruction")
        elif name in ("m","U"):
            raise ValueError("User-defined ABC macros are not yet interpreted")

    def close_bar(boundary):
        nonlocal current,bar_meter,broken
        if broken is not None:
            raise ValueError("Broken-rhythm marker has no following note/rest")
        if current:
            bars.append({"notes":current,"meter":bar_meter,"capacity":capacity,"boundary":boundary})
            current = []
        elif bars and boundary:
            # Preserve a separate start-repeat/double bar after a normal barline.
            bars[-1]["boundary"] += boundary
        accidentals.clear()
        bar_meter = meter

    index = 0
    while index < len(events):
        event = events[index]
        kind,value = event.kind,event.value
        if kind == "COMMENT":
            if value.startswith("% solfege-mode:"):
                if notes or mode_metadata is not None:
                    raise ValueError("Repeated or late mode metadata")
                mode_metadata = value.split(":",1)[1].strip()
                if saw_key:
                    raise ValueError("Place mode metadata before K:")
            elif value.startswith("%%") and any(s in value for s in ("propagate-accidentals","transpose","octave")):
                raise ValueError("Unsupported sounding ABC directive")
        elif kind.startswith(("FIELD_","INLINE_")):
            field(event)
        elif kind == "ACCIDENTAL":
            if pending_acc is not None or "/" in value:
                raise ValueError("Invalid accidental or unsupported microtonal pitch")
            pending_acc = value
        elif kind in ("NOTE","REST"):
            if not saw_key:
                raise ValueError("ABC requires K: before music")
            if unit is None:
                unit = Fraction(1,4) if capacity is not None and capacity < 3 else Fraction(1,2)
            octave_marks,length = "",""
            start = event.start
            if index+1 < len(events) and events[index+1].kind == "OCTAVE":
                index += 1
                octave_marks = events[index].value
            if index+1 < len(events) and events[index+1].kind == "LENGTH":
                index += 1
                length = events[index].value
            if value in "ZX":
                if current or capacity is None or any((pending_acc,octave_marks,tuplet,broken,tied,grace)):
                    raise ValueError("Measure rests require a metered bar boundary without note modifiers")
                if length and (not re.fullmatch(r"[0-9]{1,3}",length) or not 1 <= int(length) <= 128):
                    raise ValueError("Measure rest count must be an integer in 1..128")
                count = int(length or "1")
                for measure in range(count):
                    n = {"pitch":None,"spelling":value+length,"letter":value,"octave":None,
                         "written":capacity,"duration":capacity,"grace":False,"tuplet":None,
                         "tie_to_next":False,"tied_from_previous":False,"offset":start,
                         "measure_rest_count":count,"measure_rest_index":measure+1}
                    notes.append(n)
                    current.append(n)
                    if measure < count-1:
                        close_bar("|")
                index += 1
                continue
            if kind == "REST":
                if pending_acc is not None or octave_marks:
                    raise ValueError("A rest cannot carry pitch accidentals/octave marks")
                pitch = None
                spelling = value
            else:
                if "," in octave_marks and "'" in octave_marks:
                    raise ValueError("Mixed octave marks")
                octave = (5 if value.islower() else 4)+octave_marks.count("'")-octave_marks.count(",")
                state_key = (value.upper(),octave)
                if pending_acc is not None:
                    accidentals[state_key] = pending_acc.count("^")-pending_acc.count("_")
                alter = accidentals.get(state_key,signature.get(value.upper(),0))
                natural = (octave+1)*12+{"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}[value.upper()]
                pitch = natural+alter
                if tied is not None and pending_acc is None and tied["letter"] == value.upper() and tied["octave"] == octave:
                    pitch = tied["pitch"]  # An implicit continuation retains the tied pitch across barlines.
                if not 0 <= pitch <= 127:
                    raise ValueError("Pitch is outside supported MIDI range 0..127")
                spelling = (pending_acc or "")+value+octave_marks
                if mode_metadata in ("gong","shang","jue","zhi","yu") and not allowed_note(root,mode,pitch):
                    raise ValueError("Note violates the explicitly requested pure pentatonic mode")
            written = unit*length_multiplier(length)
            factor = Fraction(tuplet["q"],tuplet["p"]) if tuplet is not None and not grace else Fraction(1)
            if written > 256:
                raise ValueError("Note duration exceeds the supported safety limit")
            n = {"pitch":pitch,"spelling":spelling,"letter":value.upper(),"octave":octave if pitch is not None else None,
                 "written":written,"duration":Fraction(0) if grace else written*factor,"grace":grace,
                 "tuplet":dict(tuplet) if tuplet is not None and not grace else None,
                 "tie_to_next":False,"tied_from_previous":False,"offset":start}
            if broken is not None:
                marker,left = broken
                power = 2**len(marker)
                long,short = Fraction(2*power-1,power),Fraction(1,power)
                a,b = (long,short) if marker[0] == ">" else (short,long)
                left["written"] *= a
                left["duration"] *= a
                n["written"] *= b
                n["duration"] *= b
                broken = None
            if tied is not None:
                if grace or pitch is None or pitch != tied["pitch"]:
                    raise ValueError("Tie must continue to the same sounding pitch")
                n["tied_from_previous"] = True
                tied = None
            notes.append(n)
            current.append(n)
            pending_acc = None
            if tuplet is not None and not grace:
                tuplet["remaining"] -= 1
                if not tuplet["remaining"]:
                    tuplet = None
        elif kind == "TUPLET":
            if tuplet is not None or grace:
                raise ValueError("Nested/grace tuplets are not supported")
            parts = value[1:].split(":")
            p = int(parts[0])
            if not 2 <= p <= 64:
                raise ValueError("Tuplet count must be 2..64")
            meter_match = re.fullmatch(r"(\d+)/(\d+)",meter)
            compound = meter_match is not None and int(meter_match[1]) > 3 and int(meter_match[1]) % 3 == 0
            default_q = 3 if p in (2,4,8) else 2 if p in (3,6) else 3 if compound else 2
            q = int(parts[1]) if len(parts)>1 and parts[1] else default_q
            r = int(parts[2]) if len(parts)>2 and parts[2] else p
            if not 1 <= q <= 64 or not 1 <= r <= 64:
                raise ValueError("Tuplet ratio/count exceeds supported safety limits")
            tuplet = {"p":p,"q":q,"r":r,"remaining":r}
        elif kind == "TIE":
            if not notes or notes[-1]["pitch"] is None or notes[-1]["grace"] or tied is not None:
                raise ValueError("Tie has no valid starting note")
            notes[-1]["tie_to_next"] = True
            tied = notes[-1]
        elif kind == "BROKEN_RHYTHM":
            if not current or grace or broken is not None or len(value)>8 or current[-1].get("measure_rest_count"):
                raise ValueError("Invalid broken-rhythm marker")
            broken = (value,current[-1])
        elif kind == "BAR":
            close_bar(value)
            if ":" in value:
                warnings.add("Playback follows written order; repeats/endings are preserved but not expanded.")
        elif kind == "ENDING":
            warnings.add("Playback follows written order; repeats/endings are preserved but not expanded.")
        elif kind == "SLUR_START":
            slurs += 1
        elif kind == "SLUR_END":
            slurs -= 1
            if slurs < 0:
                raise ValueError("Slur has no opening parenthesis")
        elif kind == "GRACE_START":
            if grace:
                raise ValueError("Nested grace groups are invalid")
            grace = True
            warnings.add("Grace notes are preserved, but simple playback does not synthesize them.")
        elif kind == "GRACE_END":
            if not grace:
                raise ValueError("Grace group has no opening brace")
            grace = False
        elif kind in ("CHORD_START","CHORD_END","OVERLAY"):
            raise ValueError("Chords/voice overlays are outside single-melody validation")
        elif kind in ("OCTAVE","LENGTH","RAW"):
            raise ValueError(f"Unsupported or misplaced ABC construct at character {event.start}: {value}")
        index += 1
    if tuplet is not None or tied is not None or pending_acc is not None or slurs or grace:
        raise ValueError("Unfinished tuplet, tie, accidental, slur or grace group")
    close_bar("")
    sounding = [n for n in notes if n["pitch"] is not None and not n["grace"]]
    if not sounding:
        raise ValueError("ABC contains no sounding melody notes")
    totals = [sum((n["duration"] for n in bar["notes"]),Fraction(0)) for bar in bars]
    section_pickups = []
    start = 0
    for end,bar in enumerate(bars):
        # An anacrusis immediately before a start-repeat belongs to the
        # following section, not to an isolated one-bar section of its own.
        cap = bar["capacity"]
        if end == start and end < len(bars)-1 and cap is not None and 0 < totals[end] < cap and bar["boundary"].endswith("|:") and ":|" not in bar["boundary"]:
            continue
        # No inferred sections at ordinary barlines, line breaks or annotations.
        if end != len(bars)-1 and not any(b in bar["boundary"] for b in ("||",":|","|:","::","|]","[|")):
            continue
        first = bars[start]
        cap = first["capacity"]
        pickup = end > start and cap is not None and 0 < totals[start] < cap
        if pickup:
            section_pickups.append(start+1)
        for index in range(start,end+1):
            cap = bars[index]["capacity"]
            total = totals[index]
            if cap is None or total == cap or (index == start and pickup):
                continue
            if index == end and pickup and bars[index]["meter"] == first["meter"] and total+totals[start] == cap:
                continue
            raise ValueError(f"Bar {index+1}: incorrect duration {total} quarters (expected {cap})")
        start = end+1
    playback,onset = [],Fraction(0)
    for n in notes:
        if n["grace"]:
            continue
        if n["pitch"] is not None:
            if n["tied_from_previous"]:
                playback[-1]["duration_quarters"] += float(n["duration"])
            else:
                playback.append({"pitch":n["pitch"],"onset_quarters":float(onset),"duration_quarters":float(n["duration"])})
        onset += n["duration"]
    pitches = [n["pitch"] for n in sounding]
    notation_notes = [{**{k:v for k,v in n.items() if k not in ("written","duration")},
                       "written_quarters":str(n["written"]),"duration_quarters":str(n["duration"])} for n in notes]
    return {"abc":text,"features":{"bars":len(bars),"notes":len(sounding),"min_pitch":min(pitches),"max_pitch":max(pitches),
            "max_leap":max((abs(a-b) for a,b in zip(pitches,pitches[1:])),default=0),"mode":initial_mode,
            "pickup":bool(section_pickups),"tuplets":sum(e.kind=="TUPLET" for e in events),
            "ties":sum(e.kind=="TIE" for e in events),"broken_rhythm":sum(e.kind=="BROKEN_RHYTHM" for e in events)},
            "melody":{"key":initial_root,"mode":initial_mode,"meter":initial_meter or "none",
                "bars":[[{"pitch":n["pitch"],"ticks":float(n["duration"]*4)} for n in b["notes"] if not n["grace"]] for b in bars]},
            "notation_notes":notation_notes,"bar_durations_quarters":[str(t) for t in totals],
            "section_pickups":section_pickups,"playback":playback,"warnings":sorted(warnings)}
