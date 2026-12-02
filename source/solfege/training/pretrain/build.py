"""One-pass frozen-cohort adapter, split isolation, bounded parallel augmentation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import argparse
import random
import json
from pathlib import Path
import time
from solfege.training.pretrain.corpus import normalize, fingerprint, transpose, make_example, isolate, canonical
from solfege.notation.parser import analyze_abc
from solfege.training.core.schema import SegmentRef
from solfege.rules.score import STANDARD

def _save(path, obj):
    path.write_text(canonical(obj) + '\n', encoding='utf8')

def _prepare(row):
    try:
        if row['label']['status'] in ('invalid', 'unsupported'):
            return (None, row['label']['status'])
        text = normalize(row['abc'])
        parsed = analyze_abc(text)
        record = {k: row[k] for k in ('source', 'source_id', 'group', 'split')}
        record.update(abc=text, sample_id=row['source'] + ':' + row['source_id'], fingerprint=fingerprint(parsed))
        return (record, None)
    except ValueError as e:
        return (None, 'normalize_or_parse:' + str(e).split(':')[0][:160])

def _augment(job):
    r, shifts, context = job
    rows = []
    rejected = Counter()
    for shift in shifts if r['split'] == 'train' else (0,):
        try:
            text = transpose(r['abc'], shift)
            parsed = analyze_abc(text)
            pitches = [n['pitch'] for n in parsed['notation_notes'] if n['pitch'] is not None]
            if min(pitches) < 36 or max(pitches) > 84:
                raise ValueError('range outside MIDI36..84')
            seed = random.Random(r['sample_id'] + ':' + str(shift))
            drop = tuple((k for i, k in enumerate(('P', 'R', 'tonic', 'mode', 'B', 'M', 'Q')) if r['split'] == 'train' and seed.random() < 0.15))
            example = make_example(text, source=r['source'], source_id=r['source_id'], group=r['cluster_id'], split=r['split'], shift=shift, context=context, drop_fields=drop)
            example.update(original_group=r['group'], fingerprint=r['fingerprint'])
            rows.append(example)
        except ValueError as e:
            rejected[str(e).split(':')[0][:160]] += 1
    return (r['sample_id'], rows, dict(rejected))

def build(labels, out, *, shifts=tuple(range(-6, 7)), workers=6, context=1024, limit=None):
    labels = Path(labels).resolve()
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    if workers < 1 or context < 16 or context > 1024 or context % 16:
        raise ValueError('invalid workers/context')
    if not shifts or 0 not in shifts or len(set(shifts)) != len(shifts) or any((type(s) is not int or not -6 <= s <= 6 for s in shifts)):
        raise ValueError('invalid shifts')
    before = labels.stat()
    out.mkdir(parents=True)
    started = time.monotonic()
    report = dict(status='building', format='deepear-abc-corpus-v2', input_path=str(labels), shifts=list(shifts), workers=workers, context=context, original_only_holdout=True, training_started=False, pilot_limit=limit)
    _save(out / 'report.json', report)

    def source_rows():
        selected = Counter()
        with labels.open(encoding='utf8') as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                split = row['split']
                if limit is not None and selected[split] >= limit:
                    continue
                selected[split] += 1
                yield row
    with ExitStack() as stack:
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers)) if workers > 1 else None
        mapfn = pool.map if pool else map
        records = []
        rejected = Counter()
        source_counts = Counter()
        for record, reason in mapfn(_prepare, source_rows()):
            if record:
                records.append(record)
                source_counts[record['source']] += 1
            else:
                rejected[reason] += 1
        keep, held = isolate(records)
        _save(out / 'held-cross-split.json', [{k: r[k] for k in ('sample_id', 'group', 'split', 'cluster_id', 'fingerprint')} for r in held])
        print(canonical(dict(stage='isolated', parsed=len(records), retained=len(keep), held=len(held))), flush=True)
        streams = {s: stack.enter_context((out / f'{s}.jsonl').open('xb')) for s in ('train', 'validation', 'test')}
        index = []
        counts = Counter()
        grades = Counter()
        sources = Counter()
        accepted = set()
        tokens = Counter()
        q = Counter()
        joint = Counter()
        jobs = ((r, shifts, context) for r in keep)
        for number, (sid, rows, failures) in enumerate(mapfn(_augment, jobs), 1):
            rejected.update(failures)
            for row in rows:
                split = row['split']
                encoded = (canonical(row) + '\n').encode()
                f = streams[split]
                offset = f.tell()
                f.write(encoded)
                index.append(asdict(SegmentRef(row['segment_id'], row['sample_id'], row['group_id'], split, f'{split}.jsonl', offset, len(encoded))))
                counts[split] += 1
                tokens[split] += sum(row['loss_mask'])
                sources[f"{split}/{row['source']}"] += 1
                label = row['label']
                grades[f"{split}/P{label['pitch']}/R{label['rhythm']}"] += 1
                q[f"{split}/{label['tempo']['status']}"] += 1
                joint[split] += int(label['pitch'] is not None and label['rhythm'] is not None and (not label['holds']) and (label['tonality']['scale_compatible'] is True))
                accepted.add((split, sid))
            if number % 1000 == 0:
                print(canonical(dict(stage='augmented', parents=number, total=len(keep), rows=sum(counts.values()))), flush=True)
        report.update(counts=dict(counts), rejections=dict(rejected))
        if not counts['train'] or not counts['validation']:
            raise ValueError('empty train/validation after admission')
    after = labels.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('input labels changed during build')
    _save(out / 'index.json', index)
    files = [f'{s}.jsonl' for s in streams] + ['index.json']
    identity = dict(format=report['format'], standard=STANDARD, files=files, context=context, shifts=list(shifts), limit=limit)
    release_id = out.name
    _save(out / 'manifest.json', dict(**identity, release_id=release_id))
    report.update(status='complete', release_id=release_id, counts=dict(counts), supervised_tokens=dict(tokens), parsed_parents=len(records), cross_split_held=len(held), eligible_parents=len(keep), admitted_parents=dict(Counter((split for split, sid in accepted))), source_parent_counts=dict(source_counts), source_augmented_counts=dict(sources), difficulty=dict(grades), tempo=dict(q), joint_PR_scale_no_holds=dict(joint), rejections=dict(rejected), elapsed_seconds=time.monotonic() - started)
    _save(out / 'report.json', report)
    return report
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--limit', type=int)
    p.add_argument('--shifts', default='-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6')
    a = p.parse_args()
    print(canonical(build(a.labels, a.out, workers=a.workers, limit=a.limit, shifts=tuple(map(int, a.shifts.split(','))))))
