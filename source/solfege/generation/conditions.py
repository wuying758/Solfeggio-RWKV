"""Explicit v2 condition semantics; never a training-release admission authority."""

import json
import re
from solfege.notation.events import ABCEventTokenizer, lex_abc
from solfege.notation.parser import analyze_abc, meter_capacity
from solfege.training.pretrain.corpus import canonical
from solfege.rules.score import _meter_groups, parse_tempo, label_score, _pitch, software_identity
from solfege.training.core.data import validate_row
from solfege.notation.tonality import TONICS, MODES, info


class ContractError(ValueError):

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class CandidateDeferred(ValueError):

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


FACT_MODES = frozenset(
    ("gong", "shang", "jue", "zhi", "yu", "dorian", "phrygian", "lydian", "mixolydian")
)
REQUEST_KEYS = frozenset(
    ("v", "task", "key_evidence", "P", "R", "tonic", "mode", "scale", "B", "M", "Q")
)


def validate_request(request: dict) -> dict:
    if type(request) is not dict:
        raise ContractError("request_not_object")
    task = request.get("task")
    if task not in ("declared", "scale_last_pitch"):
        raise ContractError("unknown_task")
    keys = REQUEST_KEYS | ({"ending_pitch"} if task == "scale_last_pitch" else set())
    if set(request) != keys:
        raise ContractError("request_keys")
    if type(request["v"]) is not int or request["v"] != 2:
        raise ContractError("unknown_version")
    evidence = "declared" if task == "declared" else "scale_compatibility"
    if request["key_evidence"] != evidence or request["scale"] is not True:
        raise ContractError("conflicting_evidence")
    for key, ceiling in [("P", 5), ("R", 5), ("B", 32)]:
        if type(request[key]) is not int or not 1 <= request[key] <= ceiling:
            raise ContractError("invalid_" + key)
    if type(request["tonic"]) is not str or request["tonic"] not in TONICS:
        raise ContractError("invalid_tonic")
    modes = set(MODES) - {"locrian"} if task == "declared" else FACT_MODES
    if type(request["mode"]) is not str or request["mode"] not in modes:
        raise ContractError("invalid_mode")
    meter = request["M"]
    if (
        type(meter) is not str
        or len(meter) > 128
        or _meter_groups(meter) is None
        or (meter_capacity(meter) is None)
    ):
        raise ContractError("invalid_M")
    q = request["Q"]
    if type(q) is not str:
        raise ContractError("invalid_Q")
    if q != "*":
        tempo = parse_tempo(q)
        if tempo["status"] != "numeric" or q != f"{tempo['beat_unit']}={tempo['bpm']}":
            raise ContractError("invalid_Q")
    if task == "scale_last_pitch":
        ending = request["ending_pitch"]
        if (
            type(ending) is not str
            or ending not in TONICS
            or info(ending, "major")[0] != info(request["tonic"], request["mode"])[0]
        ):
            raise ContractError("invalid_ending_pitch")
    return json.loads(canonical(request))


def condition_prefix(request: dict) -> str:
    return "% cond:" + canonical(validate_request(request)) + "\n"


MUSIC = frozenset(
    (
        "ACCIDENTAL",
        "NOTE",
        "REST",
        "BAR",
        "ENDING",
        "TUPLET",
        "SLUR_START",
        "SLUR_END",
        "GRACE_START",
        "GRACE_END",
        "DECORATION",
        "ANNOTATION",
        "CHORD_START",
        "OVERLAY",
    )
)


def _json_copy(value):
    try:
        return json.loads(canonical(value))
    except (ValueError, TypeError) as exc:
        raise ContractError("not_finite_json") from exc


def _nonempty(value):
    return type(value) is str and bool(value.strip())


def _evidence(abc, task, sample_id, target):
    if type(abc) is not str or not _nonempty(sample_id):
        raise ContractError("invalid_source_identity")
    if task not in ("declared", "scale_last_pitch"):
        raise ContractError("unknown_task")
    if task == "declared" and target is not None:
        raise ContractError("declared_target_forbidden")
    if task == "scale_last_pitch":
        if type(target) is not dict or set(target) != {"tonic", "mode", "ending_pitch"}:
            raise ContractError("target_keys")
        validate_request(
            dict(
                v=2,
                task=task,
                key_evidence="scale_compatibility",
                P=1,
                R=1,
                B=1,
                M="4/4",
                Q="*",
                scale=True,
                **target,
            )
        )
    source = label_score(abc)
    if source["status"] != "classified":
        raise CandidateDeferred("source_" + source["status"])
    if source["holds"]:
        raise CandidateDeferred("source_holds")
    events = lex_abc(abc)
    for event in events:
        if event.kind == "COMMENT" and (
            re.match("%\\s*(?:cond:|solfege-task:|solfege-target-)", event.value)
            or (
                re.match("%\\s*\\d+[.)\\s:]", event.value)
                and re.search("[A-Ga-gzxZX].*\\|", event.value)
            )
        ):
            raise CandidateDeferred("source_condition_or_hidden_music")
    body = next((e.start for e in events if e.kind in MUSIC), None)
    if body is None:
        raise CandidateDeferred("no_music_body")
    bars = source["length"]["target_bars"]
    if type(bars) is not int or not 1 <= bars <= 32:
        raise CandidateDeferred("source_bar_range")
    if len(source["meter"]["sequence"]) != 1 or _meter_groups(source["meter"]["initial"]) is None:
        raise CandidateDeferred("source_meter_uncovered")
    parsed = analyze_abc(abc)
    task_label = _json_copy(source)
    if task == "declared":
        tonal = source["tonality"]
        if tonal["mode"] == "locrian":
            raise CandidateDeferred("source_mode_uncovered")
        if tonal["scale_compatible"] is not True:
            raise CandidateDeferred("source_scale_mismatch")
        check = tonal["melodic_minor_check"]
        if check is not None and check["status"] != "compatible_with_policy":
            raise CandidateDeferred("melodic_minor_policy")
    else:
        view = {
            **parsed,
            "melody": {**parsed["melody"], "key": target["tonic"], "mode": target["mode"]},
        }
        p, evidence, tonal, chromatic, holds = _pitch(view)
        if holds or p is None:
            raise CandidateDeferred("target_pitch_uncovered")
        if tonal["scale_compatible"] is not True:
            raise CandidateDeferred("target_scale_mismatch")
        last = next(
            (
                n
                for n in reversed(parsed["notation_notes"])
                if not n["grace"] and n["pitch"] is not None
            ),
            None,
        )
        if last is None or last["pitch"] % 12 != info(target["tonic"], target["mode"])[0]:
            raise CandidateDeferred("target_ending_mismatch")
        tonal["source"] = "compatibility_target"
        task_label.update(
            pitch=p,
            pitch_peak=next((e["peak"] for e in evidence if e["skill"] == "interval_profile"), p),
            level=max(p, source["rhythm"]),
            tonality=tonal,
            chromatic=chromatic,
            evidence=evidence + [e for e in source["evidence"] if e["axis"] == "rhythm"],
            semantics="rule_grade_under_compatibility_target_not_confirmed_mode",
            joint_condition_semantics="scale_compatibility_and_observed_last_pitch_only",
            joint_condition_candidate=False,
        )
    tonal = task_label["tonality"]
    tempo = source["tempo"]
    q = (
        f"{tempo['beat_unit']}={tempo['bpm']}"
        if tempo["status"] == "numeric" and sum(sample_id.encode("utf-8")) % 2 == 0
        else "*"
    )
    request = dict(
        v=2,
        task=task,
        key_evidence="declared" if task == "declared" else "scale_compatibility",
        P=task_label["pitch"],
        R=source["rhythm"],
        tonic=tonal["tonic"],
        mode=tonal["mode"],
        B=bars,
        M=source["meter"]["initial"],
        Q=q,
        scale=True,
    )
    if target is not None:
        request["ending_pitch"] = target["ending_pitch"]
    return (validate_request(request), source, task_label, body)


def training_request(abc: str, *, task: str, sample_id: str, target: dict | None = None) -> dict:
    return _evidence(abc, task, sample_id, target)[0]


def _identity():
    return dict(software_identity(), conditions="joint-v2")


def encode_example(
    abc: str,
    *,
    request: dict,
    provenance: dict,
    context: int = 1024,
    focus_evidence: dict | None = None,
) -> dict:
    if type(context) is not int or not 2 <= context <= 1024:
        raise ContractError("invalid_context")
    request = validate_request(request)
    if type(abc) is not str:
        raise ContractError("source_abc_must_be_text")
    if (
        type(provenance) is not dict
        or not all((_nonempty(provenance.get(k)) for k in ("sample_id", "group_id")))
        or provenance.get("split") not in ("train", "validation", "test")
        or (type(provenance.get("source_ref")) is not dict)
    ):
        raise ContractError("invalid_provenance")
    provenance = _json_copy(provenance)
    if focus_evidence is not None and type(focus_evidence) is not dict:
        raise ContractError("invalid_focus_evidence")
    target = (
        {k: request[k] for k in ("tonic", "mode", "ending_pitch")}
        if request["task"] == "scale_last_pitch"
        else None
    )
    actual, source, task_label, body = _evidence(
        abc, request["task"], provenance["sample_id"], target
    )
    if canonical(actual) != canonical(request):
        raise ContractError("request_evidence_mismatch")
    prefix = condition_prefix(request)
    text = prefix + abc
    tok = ABCEventTokenizer()
    ids = tok.encode(text)
    if len(ids) > context:
        error = CandidateDeferred("context_overflow")
        error.token_length = len(ids)
        raise error
    boundary = len(prefix) + (body if request["task"] == "scale_last_pitch" else 0)
    mask = [0]
    for event in lex_abc(text):
        mask.extend([int(event.start >= boundary)] * (len(event.value.encode("utf8")) + 2))
    mask.append(1)
    row = dict(
        format="rwkv-joint-condition-example-v2",
        source_abc=abc,
        source_label=source,
        task_label=task_label,
        conditions=request,
        prefix=prefix,
        training_abc=text,
        token_ids=ids,
        loss_mask=mask,
        is_original_end=True,
        provenance=provenance,
        software=_identity(),
        tokenizer=dict(format=tok.version, vocab_size=len(tok)),
        focus_evidence=(
            dict(status="publisher_recheck_required", evidence=_json_copy(focus_evidence))
            if focus_evidence is not None
            else None
        ),
        training_admitted=False,
        confirmed_mode=False,
        phrase_quality="unknown",
        natural_cadence="unknown",
    )
    row["segment_id"] = provenance["sample_id"] + ":" + canonical(request)
    validate_row(row, context)
    if tok.decode(ids) != text:
        raise ContractError("token_roundtrip")
    return row


def validate_example(row: dict, *, context: int = 1024) -> None:
    validate_row(row, context)
    request = validate_request(row["conditions"])
    prefix = condition_prefix(request)
    score = (
        row["target_abc"]
        if row.get("representation") == "tonal-full-target-v1"
        else row["source_abc"]
    )
    if row["prefix"] != prefix or row["training_abc"] != prefix + score:
        raise ContractError("training_text_condition_mismatch")
    provenance = row["provenance"]
    if not all(_nonempty(provenance.get(k)) for k in ("sample_id", "group_id")) or provenance.get(
        "split"
    ) not in ("train", "validation", "test"):
        raise ContractError("invalid_provenance")
    if ABCEventTokenizer().decode(row["token_ids"]) != row["training_abc"]:
        raise ContractError("token_roundtrip")
