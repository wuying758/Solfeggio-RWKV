"""Lossless ABC notation-event tokenizer with a fixed, corpus-independent vocabulary.

Musical event kinds are explicit. Variable payloads use UTF-8 bytes, avoiding
an unbounded pitch/length/header vocabulary or unknown-token substitution.
Semantic single-voice validation lives in abc_state; tokenization is not validation.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

KINDS = (
    "FIELD_KEY",
    "FIELD_METER",
    "FIELD_UNIT",
    "FIELD_TEMPO",
    "FIELD_VOICE",
    "FIELD_OTHER",
    "INLINE_KEY",
    "INLINE_METER",
    "INLINE_UNIT",
    "INLINE_TEMPO",
    "INLINE_VOICE",
    "INLINE_OTHER",
    "ACCIDENTAL",
    "NOTE",
    "REST",
    "OCTAVE",
    "LENGTH",
    "TUPLET",
    "TIE",
    "SLUR_START",
    "SLUR_END",
    "BROKEN_RHYTHM",
    "BAR",
    "ENDING",
    "DECORATION",
    "ANNOTATION",
    "GRACE_START",
    "GRACE_END",
    "CHORD_START",
    "CHORD_END",
    "OVERLAY",
    "COMMENT",
    "SPACE",
    "LINE_CONTINUATION",
    "RAW",
)
FIELD_NAMES = {"K": "KEY", "M": "METER", "L": "UNIT", "Q": "TEMPO", "V": "VOICE"}


@dataclass(frozen=True)
class ABCEvent:
    kind: str
    value: str
    start: int = 0
    end: int = 0


def lex_abc(text):
    """Keep every source character, including spaces, comments and CRLF line endings."""
    events, pos = ([], 0)

    def emit(kind, value):
        nonlocal pos
        events.append(ABCEvent(kind, value, pos, pos + len(value)))
        pos += len(value)

    while pos < len(text):
        tail, char = (text[pos:], text[pos])
        if pos == 0 or text[pos - 1] in "\r\n":
            match = re.match("([A-Za-z]):[^\\r\\n]*(?:\\r\\n|\\r|\\n|$)", tail)
            if match:
                emit("FIELD_" + FIELD_NAMES.get(match[1], "OTHER"), match[0])
                continue
        if char == "%":
            emit("COMMENT", re.match("[^\\r\\n]*(?:\\r\\n|\\r|\\n|$)", tail)[0])
            continue
        if char.isspace():
            match = re.match("[ \\t]+|\\r\\n|\\r|\\n|\\s", tail)
            emit("SPACE", match[0])
            continue
        if char == "[":
            match = re.match("\\[([A-Za-z]):[^\\]\\r\\n]*\\]", tail)
            if match:
                emit("INLINE_" + FIELD_NAMES.get(match[1], "OTHER"), match[0])
                continue
            match = re.match("\\[\\d+(?:[,-]\\d+)*\\]?", tail)
            if match:
                emit("ENDING", match[0])
                continue
        match = re.match(
            "(?::\\|:|:\\|\\|:|\\|:|:\\||::|\\|\\]|\\[\\||\\|\\||\\|)(?:\\d+(?:[,-]\\d+)*)?", tail
        )
        if match:
            emit("BAR", match[0])
            continue
        match = re.match("\\(\\d+(?::\\d*){0,2}", tail)
        if match:
            emit("TUPLET", match[0])
            continue
        if char in '"!+':
            pattern = (
                '"(?:\\\\.|[^"\\\\\\r\\n])*"'
                if char == '"'
                else re.escape(char) + "[^" + re.escape(char) + "\\r\\n]*" + re.escape(char)
            )
            match = re.match(pattern, tail)
            if not match:
                raise ValueError(f"Unclosed annotation/decoration at character {pos}")
            emit("ANNOTATION" if char == '"' else "DECORATION", match[0])
            continue
        match = re.match(
            "(?P<acc>\\^{1,2}(?:\\d*/\\d*)?|_{1,2}(?:\\d*/\\d*)?|=)?(?P<note>[A-Ga-gzxZX])(?P<oct>[,']*)(?P<len>\\d+(?:/+\\d*)?|/+\\d*)?",
            tail,
        )
        if match:
            for group, kind in [
                ("acc", "ACCIDENTAL"),
                ("note", "REST" if match["note"] in "zxZX" else "NOTE"),
                ("oct", "OCTAVE"),
                ("len", "LENGTH"),
            ]:
                if match[group]:
                    emit(kind, match[group])
            continue
        if char in "><":
            emit("BROKEN_RHYTHM", re.match(re.escape(char) + "+", tail)[0])
            continue
        symbols = {
            "-": "TIE",
            "(": "SLUR_START",
            ")": "SLUR_END",
            "}": "GRACE_END",
            "[": "CHORD_START",
            "]": "CHORD_END",
            "&": "OVERLAY",
            "\\": "LINE_CONTINUATION",
        }
        if char == "{":
            emit("GRACE_START", "{/" if tail.startswith("{/") else "{")
        elif char in symbols:
            emit(symbols[char], char)
        elif char in ".~HLMOPSTuv":
            emit("DECORATION", char)
        else:
            emit("RAW", char)
    return events


class ABCEventTokenizer:
    version = "abc-events-v1"

    def __init__(self):
        self.tokens = ["<PAD>", "<BOS>", "<EOS>", "<END_EVENT>"]
        self.tokens += [f"<{kind}>" for kind in KINDS]
        self.byte_offset = len(self.tokens)
        self.tokens += [f"<BYTE:{b:02X}>" for b in range(256)]
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode_events(self, events):
        ids = [self.ids["<BOS>"]]
        for event in events:
            if event.kind not in KINDS or not event.value:
                raise ValueError("Invalid or empty ABC event")
            ids.append(self.ids[f"<{event.kind}>"])
            ids.extend((self.byte_offset + byte for byte in event.value.encode("utf-8")))
            ids.append(self.ids["<END_EVENT>"])
        return ids + [self.ids["<EOS>"]]

    def encode(self, text):
        return self.encode_events(lex_abc(text))

    def decode_events(self, ids):
        if len(ids) < 2 or ids[0] != 1 or ids[-1] != 2:
            raise ValueError("Token sequence requires BOS and EOS")
        events, offset, index = ([], 0, 1)
        while index < len(ids) - 1:
            token = ids[index]
            if not isinstance(token, int) or not 4 <= token < self.byte_offset:
                raise ValueError(f"Expected event kind at token {index}")
            kind = KINDS[token - 4]
            index += 1
            payload = []
            while index < len(ids) - 1 and ids[index] != 3:
                byte = ids[index]
                if not isinstance(byte, int) or not self.byte_offset <= byte < len(self):
                    raise ValueError(f"Expected payload byte at token {index}")
                payload.append(byte - self.byte_offset)
                index += 1
            if index >= len(ids) - 1 or not payload:
                raise ValueError("Empty or unfinished event payload")
            try:
                value = bytes(payload).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("Invalid UTF-8 event payload") from exc
            events.append(ABCEvent(kind, value, offset, offset + len(value)))
            offset += len(value)
            index += 1
        return events

    def decode(self, ids, check_kinds=True):
        events = self.decode_events(ids)
        text = "".join((event.value for event in events))
        if check_kinds and [(e.kind, e.value) for e in lex_abc(text)] != [
            (e.kind, e.value) for e in events
        ]:
            raise ValueError("Event kinds do not match the reconstructed ABC syntax")
        return text

    def allowed_structure_ids(self, ids):
        """Outer token framing only; NOT a musical/legal-payload sampling mask."""
        if not ids:
            return [1]
        if ids[-1] == 2:
            return []
        if ids[-1] in (1, 3):
            return list(range(4, self.byte_offset)) + [2]
        if 4 <= ids[-1] < self.byte_offset:
            return list(range(self.byte_offset, len(self)))
        return list(range(self.byte_offset, len(self))) + [3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["encode", "decode", "check"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tokenizer = ABCEventTokenizer()
    if args.action == "decode":
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if data["format"] != tokenizer.version:
            raise ValueError("Tokenizer format/vocabulary mismatch")
        output = tokenizer.decode(data["token_ids"])
    else:
        with args.input.open(encoding="utf-8", newline="") as file:
            source = file.read()
        if args.action == "check":
            from solfege.notation.parser import analyze_abc

            output = json.dumps(analyze_abc(source), ensure_ascii=False, indent=2)
        else:
            output = json.dumps(
                {"format": tokenizer.version, "token_ids": tokenizer.encode(source)},
                ensure_ascii=False,
                indent=2,
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as file:
            file.write(output)
    else:
        print(output)


if __name__ == "__main__":
    main()
