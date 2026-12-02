"""Rebuild a pretraining release under the current scorer, keeping its music, groups and splits.

Held-out melodies whose 12-note windows (pitch interval + duration) are mostly present in the
training melodies are removed, so validation and test measure tunes the model has not seen.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fractions import Fraction
from itertools import islice
from pathlib import Path
import json
import time

from solfege.notation.parser import analyze_abc
from solfege.rules.score import STANDARD
from solfege.training.core.schema import SegmentRef
from solfege.training.io import canonical, need, read, write
from solfege.training.pretrain.corpus import make_example

FORMAT = 'deepear-abc-corpus-v2'
SPLITS = ('train', 'validation', 'test')
WINDOW = 12
DROPPABLE = ('P', 'R', 'tonic', 'mode', 'B', 'M', 'Q')


def melody_windows(abc):
    """Transposition-invariant hashes of every WINDOW-note run of (interval, duration)."""
    notes = [n for n in analyze_abc(abc)['notation_notes'] if n['pitch'] is not None and not n['grace']]
    steps = [(b['pitch'] - a['pitch'], int(Fraction(str(b['duration_quarters'])) * 96)) for a, b in zip(notes, notes[1:])]
    return [hash(tuple(steps[i:i + WINDOW])) for i in range(len(steps) - WINDOW + 1)]


def old_parents(path):
    """Yield each parent's consecutive rows; the original writer emits a parent's shifts together."""
    done, group = set(), []
    with open(path, encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            if group and row['sample_id'] != group[0]['sample_id']:
                done.add(group[0]['sample_id'])
                yield group
                group = []
            need(row['sample_id'] not in done, 'parent rows are not contiguous: ' + row['sample_id'])
            group.append(row)
    if group:
        yield group


def _rebuild(old_rows):
    """Relabel one parent's rows from their own music, keeping each row's condition dropout."""
    rows, transitions, changed = [], Counter(), Counter()
    rejected = Counter()
    abc = None
    for before in old_rows:
        text = before['training_abc'][len(before['prefix']):]
        dropped = tuple(k for k in DROPPABLE if before['conditions'][k] == '*')
        try:
            row = make_example(text, source=before['source'], source_id=before['source_id'], group=before['group_id'],
                               split=before['split'], shift=before['shift'], drop_fields=dropped)
        except ValueError as error:
            rejected[str(error).split(':')[0][:160]] += 1
            continue
        row['original_group'] = before['original_group']
        need(row['segment_id'] == before['segment_id'] and row['is_original_end'] == before['is_original_end'],
             'row identity changed: ' + before['segment_id'])
        need(row['training_abc'][len(row['prefix']):] == text, 'relabel changed music: ' + before['segment_id'])
        rows.append(row)
        if row['shift'] == 0:
            abc = text
            for key, value in row['conditions'].items():
                if before['conditions'][key] != value:
                    changed[key] += 1
                if key in ('P', 'R'):
                    transitions[f"{key}:{before['conditions'][key]}>{value}"] += 1
    windows = melody_windows(abc) if abc else None
    return old_rows[0]['sample_id'], rows, dict(rejected), len(old_rows) - len(rows), transitions, changed, windows


def rebuild_pretrain(source, out, *, workers=1, near_duplicate=0.5):
    source, out = Path(source).resolve(), Path(out).resolve()
    need(workers >= 1 and 0 < near_duplicate <= 1, 'invalid workers or near_duplicate')
    need(not (source.is_relative_to(out) or out.is_relative_to(source)), 'output overlaps source')
    manifest = read(source / 'manifest.json')
    need(manifest['format'] == FORMAT and manifest['context'] == 1024, 'unsupported source release')
    before = {s: (source / f'{s}.jsonl').stat() for s in SPLITS}
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    index, group_split = [], {}
    counts, tokens = Counter(), Counter()
    rejected, transitions, changed = Counter(), Counter(), Counter()
    lost = Counter()
    held = []
    train_windows = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in SPLITS:
            parents = old_parents(source / f'{split}.jsonl')
            with (out / f'{split}.jsonl').open('xb') as dst:
                while batch := list(islice(parents, 256)):
                    for sid, rows, failures, missing, moved, altered, windows in pool.map(_rebuild, batch, chunksize=4):
                        rejected.update(failures)
                        transitions.update(moved)
                        changed.update(altered)
                        lost[split] += missing
                        if not rows:
                            continue
                        if split == 'train':
                            train_windows.update(windows or ())
                        elif windows:
                            covered = sum(w in train_windows for w in windows) / len(windows)
                            if covered >= near_duplicate:
                                held.append(dict(sample_id=sid, split=split, group_id=rows[0]['group_id'], coverage=round(covered, 4)))
                                continue
                        for row in rows:
                            need(group_split.setdefault(row['group_id'], split) == split, 'group crosses split: ' + row['group_id'])
                            data = (canonical(row) + '\n').encode()
                            index.append(asdict(SegmentRef(row['segment_id'], row['sample_id'], row['group_id'], split,
                                                           f'{split}.jsonl', dst.tell(), len(data))))
                            dst.write(data)
                            counts[split] += 1
                            tokens[split] += sum(row['loss_mask'])
                    print(canonical(dict(stage='relabel', split=split, rows=sum(counts.values()), held=len(held))), flush=True)
    for s in SPLITS:
        after = (source / f'{s}.jsonl').stat()
        need((before[s].st_size, before[s].st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'source changed during rebuild')
    need(counts['train'] and counts['validation'], 'empty train or validation')
    write(out / 'index.json', index)
    write(out / 'held-near-duplicate.json', held)
    write(out / 'manifest.json', dict(format=FORMAT, release_id=out.name, standard=STANDARD, context=1024,
                                      tokenizer=manifest['tokenizer'], source_release=manifest['release_id'],
                                      files=[f'{s}.jsonl' for s in SPLITS] + ['index.json'],
                                      counts={f'{s}.jsonl': counts[s] for s in SPLITS}))
    report = dict(standard=STANDARD, source_counts=manifest['counts'], counts=dict(counts), supervised_tokens=dict(tokens),
                  near_duplicate_threshold=near_duplicate, window_notes=WINDOW, train_windows=len(train_windows),
                  held_near_duplicate=dict(Counter(h['split'] for h in held)), segments_not_reproduced=dict(lost),
                  rejections=dict(rejected), parent_label_transitions=dict(sorted(transitions.items())),
                  parent_condition_changes=dict(changed),
                  music_preserved=True, group_splits_preserved=True, training_started=False,
                  elapsed_seconds=round(time.monotonic() - started, 1))
    write(out / 'report.json', report)
    return report
