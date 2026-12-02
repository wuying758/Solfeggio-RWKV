"""Review-only R5 arrangements from independent training groups."""
from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random

from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc, key_signature
from solfege.notation.tonality import info
from solfege.rules.score import STANDARD, label_score
from solfege.generation.conditions import CandidateDeferred, encode_example, training_request
from solfege.training.io import canonical, need, read, write
from solfege.training.joint_data.release import verify_release

NATURAL = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def number(value):
    value = F(value)
    return '' if value == 1 else str(value.numerator) if value.denominator == 1 else f'{value.numerator}/{value.denominator}'


def key_text(tonic, mode):
    assert mode in ('major', 'natural_minor')
    return tonic + ('m' if mode == 'natural_minor' else '')


def encode(bars, tonic, mode, title):
    key = key_text(tonic, mode)
    _, _, signature = key_signature(key)
    lines = [f'X:1\nT:{title}\nM:4/4\nL:1/16\nQ:1/4=80\nK:{key}\n']
    for bar_index, notes in enumerate(bars):
        state = {}
        parts = []
        in_grace = False
        for note in notes:
            if note['grace'] and not in_grace:
                parts.append('{')
                in_grace = True
            if not note['grace'] and in_grace:
                parts.append('}')
                in_grace = False
            tuplet = note['tuplet']
            if tuplet and tuplet['remaining'] == tuplet['r']:
                parts.append('(3' if (tuplet['p'], tuplet['q'], tuplet['r']) == (3, 2, 3)
                             else f"({tuplet['p']}:{tuplet['q']}:{tuplet['r']}")
            if note['pitch'] is None:
                spelling = 'z'
            else:
                letter, octave = note['letter'], note['octave']
                alter = note['pitch'] - ((octave+1)*12 + NATURAL[letter])
                assert -2 <= alter <= 2
                accidental = ''
                if alter != state.get((letter, octave), signature.get(letter, 0)):
                    accidental = '^'*alter if alter > 0 else '_'*(-alter) if alter < 0 else '='
                    state[letter, octave] = alter
                spelling = accidental + (letter.lower() if octave >= 5 else letter)
                spelling += "'"*max(0, octave-5) + ','*max(0, 4-octave)
            parts.append(spelling + number(F(note['written_quarters'])*4) + ('-' if note['tie_to_next'] else ''))
        if in_grace:
            parts.append('}')
        lines.append(' '.join(parts) + (' |]\n' if bar_index == len(bars)-1 else ' |\n'))
    return ''.join(lines)


def split_bars(abc, parsed):
    if any(n.get('measure_rest_count') for n in parsed['notation_notes']):
        return None
    boundaries = [e.start for e in lex_abc(abc) if e.kind == 'BAR']
    result, current, boundary = [], [], 0
    for note in parsed['notation_notes']:
        while boundary < len(boundaries) and boundaries[boundary] < note['offset']:
            if current:
                result.append(current)
                current = []
            boundary += 1
        current.append(note)
    if current:
        result.append(current)
    assert len(result) == len(parsed['bar_durations_quarters'])
    return result


def signature(notes):
    return [(n['pitch'], n['written_quarters'], n['duration_quarters'], n['grace'],
             n['tied_from_previous'], n['tie_to_next'],
             None if n['tuplet'] is None else tuple(n['tuplet'][k] for k in ('p','q','r','remaining')))
            for n in notes]


def qualifies(abc, r, pure_peak=False):
    label = label_score(abc)
    if label['status'] != 'classified' or label['holds'] or not label['tonality']['scale_compatible']:
        return None
    if label['rhythm'] != r or label['pitch'] not in (1, 2):
        return None
    if pure_peak and label['rhythm_peak'] != r:
        return None
    if label['meter']['sequence'] != ['4/4'] or label['length']['target_bars'] != 8:
        return None
    parsed = analyze_abc(abc)
    if any(F(x) != 4 for x in parsed['bar_durations_quarters']):
        return None
    notes = [n for n in parsed['notation_notes'] if n['pitch'] is not None and not n['grace']]
    tonic = info(label['tonality']['tonic'], label['tonality']['mode'])[0]
    if notes[-1]['pitch'] % 12 != tonic or F(notes[-1]['duration_quarters']) < 2:
        return None
    if min(n['pitch'] for n in notes) < 57 or max(n['pitch'] for n in notes) > 84:
        return None
    return label



def music_signature(abc):
    """Ignore titles and spelling, retain performed pitch, rests, timing and ties."""
    return [(n['pitch'], n['duration_quarters'], n['grace'],
             n['tied_from_previous'], n['tie_to_next'])
            for n in analyze_abc(abc)['notation_notes']]


def arrange(abc, *, variant=0, max_pitch_peak=3):
    """Split two untied eighth-note pairs; retain pitch order apart from reattacks.

    Each chosen quarter beat has triplet sixteenths on one half and ordinary
    sixteenths on the other. Four variants alternate order and trigger count.
    """
    parsed = analyze_abc(abc)
    bars = split_bars(abc, parsed)
    # Use the classifier's canonical tonic/mode, not parser-internal key fields.
    tonal = label_score(abc)['tonality']
    tonic, mode = tonal['tonic'], tonal['mode']
    if bars is None or mode not in ('major', 'natural_minor'):
        return
    for start in range(len(bars)-8, -1, -1):
        selected = deepcopy(bars[start:start+8])
        if any(sum((F(n['duration_quarters']) for n in b if not n['grace']), F()) != 4
               for b in selected):
            continue
        flat = [n for b in selected for n in b]
        if any(n['grace'] for n in flat) or flat[0]['tied_from_previous'] or flat[-1]['tie_to_next']:
            continue
        if flat[0]['tuplet'] and flat[0]['tuplet']['remaining'] != flat[0]['tuplet']['r']:
            continue
        if flat[-1]['tuplet'] and flat[-1]['tuplet']['remaining'] != 1:
            continue
        original = encode(selected, tonic, mode, 'normalized source')
        need(signature(flat) == signature(analyze_abc(original)['notation_notes']), 'normalization_changed_events')
        positions = []
        for bi, bar in enumerate(selected[:7]):
            onset = F()
            for ni, n in enumerate(bar[:-1]):
                pair = bar[ni:ni+2]
                if onset.denominator == 1 and all(
                    F(x['duration_quarters']) == F(1,2) and x['pitch'] is not None
                    and not x['tuplet'] and not x['tie_to_next'] and not x['tied_from_previous'] for x in pair):
                    positions.append((bi, ni, int(onset)))
                onset += F(n['duration_quarters'])
        # Space the triggers across measures to avoid concentrating all difficulty.
        by_bar = {}
        for pos in positions:
            by_bar.setdefault(pos[0], []).append(pos)
        count = 2 + (variant // 2) % 2
        if len(by_bar) < count:
            continue
        keys = sorted(by_bar)
        chosen_bars = [keys[round(i*(len(keys)-1)/(count-1))] for i in range(count)]
        edits = []
        for ix, bi in enumerate(chosen_bars):
            _, ni, beat = by_bar[bi][(variant+ix) % len(by_bar[bi])]
            pair = selected[bi][ni:ni+2]
            triplet_first = (variant+ix) % 2 == 0
            replacement = []
            for pi, n in enumerate(pair):
                triplet = (pi == 0) == triplet_first
                repetitions = 3 if triplet else 2
                for ri in range(repetitions):
                    replacement.append(dict(n, written_quarters='1/4',
                        duration_quarters='1/6' if triplet else '1/4',
                        tuplet=dict(p=3,q=2,r=3,remaining=3-ri) if triplet else None))
            selected[bi][ni:ni+2] = replacement
            edits.append(dict(bar=bi+1, beat=beat+1, note_index=ni,
                pattern='triplet_then_binary' if triplet_first else 'binary_then_triplet',
                original_pitches=[n['pitch'] for n in pair],
                operation='split each eighth into repeated attacks; preserve pitch order and total duration'))
        # Keep a source cadence if it already meets the review target.
        text = encode(selected, tonic, mode, 'R5 candidate')
        label = qualifies(text, 5, pure_peak=True)
        if label and label['pitch_peak'] > max_pitch_peak:
            label = None
        rewritten = False
        if label is None:
            if selected[-2][-1]['tie_to_next']:
                continue
            root_pitch = 60 + NATURAL[tonic[0]] + tonic.count('#') - tonic.count('b')
            previous_pitch = next(n['pitch'] for b in reversed(selected[:-1]) for n in reversed(b) if n['pitch'] is not None)
            shift = min((k for k in (-1,0,1) if 57 <= root_pitch+12*k <= 84),
                        key=lambda k: (abs(root_pitch+12*k-previous_pitch), abs(k)))
            root = dict(pitch=root_pitch+12*shift, letter=tonic[0], octave=4+shift, written_quarters='4',
                        duration_quarters='4', grace=False, tuplet=None,
                        tied_from_previous=False, tie_to_next=False, offset=0)
            selected[-1] = [root]
            text = encode(selected, tonic, mode, 'R5 candidate')
            label = qualifies(text, 5, pure_peak=True)
            rewritten = True
        if label and label['pitch_peak'] <= max_pitch_peak:
            yield text, label, dict(kind='arranged_excerpt',
                source_written_bar_segments=[start+1, start+8],
                source_total_written_segments=len(bars), reaches_source_end=start+8==len(bars),
                cadence_rewritten=rewritten, rhythm_edits=edits,
                rhythm_family='eighth_pair_reattack', rhythm_variant=variant % 4,
                event_sequence_preserved=False, pitch_order_preserved_except_cadence=True,
                notation_normalization='written order; explicit durations; omit slurs/decorations/repeat marks; do not expand repeats')


def candidate_example(entry, text):
    sid = 'r5-review:' + entry['sha256'][:20]
    provenance = dict(sample_id=sid, group_id=entry['group_id'], split='train',
                      source_ref=entry['provenance'])
    ex = encode_example(text, request=training_request(text, task="declared", sample_id=sid), provenance=provenance)
    ex['is_original_end'] = entry['is_original_end']
    ex['loss_mask'][-1] = int(entry['is_original_end'])
    return ex


def build_candidates(source, out, *, count=40, seed=20261104, max_pitch_peak=3):
    need(1 <= max_pitch_peak <= 5, 'invalid_pitch_peak_limit')
    need(count >= 2 and count % 2 == 0, 'count_must_be_positive_and_even')
    source, out = Path(source).resolve(), Path(out).resolve()
    upstream = verify_release(source)
    need(upstream.get('standard') == STANDARD, 'relabel_source_first')
    need(not out.is_relative_to(source) and not source.is_relative_to(out), 'output_overlaps_source')
    index = read(source / 'index.json')
    splits = {}
    for e in index:
        splits.setdefault(e['ref']['group_id'], set()).add(e['ref']['split'])
    pool = [e for e in index if e['pool'] == 'replay' and e['task'] == 'declared'
            and e['ref']['split'] == 'train' and splits[e['ref']['group_id']] == {'train'}
            and e['P'] in (1,2) and e['R'] <= 3 and e['mode'] in ('major','natural_minor')]
    random.Random(seed).shuffle(pool)
    saved, used, seen_music = [], set(), set()
    grades, checked, deferred = Counter(), 0, Counter()
    out.mkdir(parents=True, exist_ok=False)
    with (source / 'examples.jsonl').open('rb') as stream:
        for e in pool:
            ref = e['ref']
            if ref['group_id'] in used:
                continue
            stream.seek(ref['byte_offset'])
            row = json.loads(stream.read(ref['byte_length']))
            need(all(row[k] == ref[k] for k in ('segment_id','sample_id','group_id','split')), 'source_index_mismatch')
            old = row['example']
            if old['conditions']['M'] != '4/4' or old['conditions']['B'] < 8:
                continue
            checked += 1
            for text, label, provenance in arrange(old['source_abc'], variant=len(saved)%4, max_pitch_peak=max_pitch_peak):
                if grades[label['pitch']] >= count//2:
                    continue
                sig = canonical(music_signature(text))
                if sig in seen_music:
                    continue
                sid = f'R5-{len(saved)+1:02d}'
                text = text.replace('T:R5 candidate', f'T:{sid} - P{label["pitch"]} review candidate')
                provenance.update(parent_segment_id=ref['segment_id'], parent_sample_id=ref['sample_id'],
                    parent_group_id=ref['group_id'], source_split='train', source_release=upstream['release_id'],
                    parent_sha256=hashlib.sha256(old['source_abc'].encode()).hexdigest(),
                    parent_source_ref=old['provenance']['source_ref'])
                entry = dict(id=sid, P=label['pitch'], R=5, pitch_peak=label['pitch_peak'], rhythm_peak=5, B=8, M='4/4',
                    tonic=label['tonality']['tonic'], mode=label['tonality']['mode'],
                    group_id=ref['group_id'], provenance=provenance,
                    is_original_end=bool(old['is_original_end'] and provenance['reaches_source_end']
                                         and not provenance['cadence_rewritten']),
                    sha256=hashlib.sha256(text.encode()).hexdigest(), abc=sid+'.abc', label=sid+'.label.json',
                    review_status='candidate_not_accepted', teacher_accepted=False, training_admitted=False)
                try:
                    ex = candidate_example(entry, text)
                except CandidateDeferred as error:
                    deferred[error.reason] += 1
                    continue
                entry['context_tokens'] = len(ex['token_ids'])
                (out / entry['abc']).write_text(text, encoding='utf-8')
                write(out / entry['label'], label_score(text))
                saved.append(entry)
                used.add(ref['group_id'])
                seen_music.add(sig)
                grades[entry['P']] += 1
                break
            if len(saved) == count:
                break
    (out/'candidates.jsonl').write_text(''.join(canonical(e)+'\n' for e in saved), encoding='utf-8')
    with (out/'review.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['id','sha256','P','R','pitch_peak','accepted','rhythm_rating','phrase_rating','reviewer','comments'])
        writer.writeheader()
        for e in saved:
            writer.writerow({k:e[k] for k in ('id','sha256','P','R','pitch_peak')})
    report = dict(standard=STANDARD, max_pitch_peak=max_pitch_peak, source_release=upstream['release_id'], seed=seed,
        review_only=True, training_admitted=False, count=len(saved), requested=count,
        groups=len(used), by_pitch=dict(grades), source_rows_checked=checked, deferred=dict(deferred),
        by_mode=dict(Counter(e['mode'] for e in saved)),
        pitch_peaks=dict(Counter(str(e['pitch_peak']) for e in saved)),
        rhythm_families=dict(Counter(e['provenance']['rhythm_family'] for e in saved)),
        rhythm_variants=dict(Counter(str(e['provenance']['rhythm_variant']) for e in saved)),
        complete=len(saved)==count)
    write(out/'manifest.json', report)
    need(report['complete'], f'insufficient_candidates:{len(saved)}/{count}; see manifest')
    return report
