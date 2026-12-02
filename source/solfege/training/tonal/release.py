"""Build and read tonal fine-tuning examples."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
from solfege.training.joint_data.release import verify_release, _read_bound
from solfege.training.io import safe_relative as safe, canonical, read, write
from solfege.generation.conditions import validate_example, CandidateDeferred, _identity
from solfege.training.core.schema import SegmentRef
from solfege.training.tonal.notation import rewrite_fact, REPRESENTATION

FILES = ("rows.jsonl", "index.json", "coverage.json", "deferred.json")

def software():
    return dict(codec=_identity())

def read_entry(root, entry):
    ref = SegmentRef(**entry['ref'])
    with safe(root, ref.relative_path).open('rb') as f:
        f.seek(ref.byte_offset)
        row = json.loads(f.read(ref.byte_length))
    example = row['example']
    validate_example(example)
    if example['segment_id'] != ref.segment_id or any((example['provenance'][k] != getattr(ref, k) for k in ('sample_id', 'group_id', 'split'))):
        raise ValueError('tonal row identity mismatch')
    if any((entry[k] != getattr(ref, k) for k in ('sample_id', 'group_id'))):
        raise ValueError('tonal index identity mismatch')
    return (ref, example)

def verify_tonal(root, *, pending=False):
    root = Path(root).resolve()
    manifest = read(root / 'manifest.json')
    if manifest.get('format') != 'tonal-release-v1' or manifest.get('representation') != REPRESENTATION:
        raise ValueError('tonal dataset format')
    if not {'rows.jsonl', 'index.json'} <= set(manifest['files']):
        raise ValueError('tonal dataset files')
    for name in manifest['files']:
        if not safe(root, name).is_file():
            raise FileNotFoundError(name)
    return manifest

def publish_tonal(source_release, out):
    source = Path(source_release).resolve()
    out = Path(out).resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('output overlaps source')
    if out.exists():
        raise FileExistsError(out)
    upstream = verify_release(source)
    original_index = read(source / 'index.json')
    out.mkdir(parents=True)
    entries = []
    deferred = []
    coverage = Counter()
    excluded = {e['ref']['group_id'] for e in original_index if e['role'] != 'train'}
    with (out / 'rows.jsonl').open('xb') as f:
        for e in original_index:
            if e['role'] not in ('train', 'development_declared', 'development_fact'):
                continue
            if e['role'] == 'train' and e['ref']['group_id'] in excluded:
                raise ValueError('holdout source group')
            ref, original = _read_bound(source, SegmentRef(**e['ref']), e)
            try:
                encoded = rewrite_fact(original) if e['task'] == 'scale_last_pitch' else original
            except CandidateDeferred as error:
                deferred.append(dict(segment_id=ref.segment_id, role=e['role'], reason=error.reason))
                continue
            wrapped = dict(source_entry=e, original_example=original if e['task'] == 'scale_last_pitch' else None, example=encoded)
            raw = (canonical(wrapped) + '\n').encode('utf8')
            start = f.tell()
            f.write(raw)
            newref = SegmentRef(ref.segment_id, ref.sample_id, ref.group_id, ref.split, 'rows.jsonl', start, len(raw))
            item = dict(ref=asdict(newref), group_id=ref.group_id, sample_id=ref.sample_id, role=e['role'], source_pool=e['pool'], pool='fact' if e['task'] == 'scale_last_pitch' else 'replay', mode=e['mode'])
            entries.append(item)
            coverage[e['role'] + '/' + e['mode']] += 1
    write(out / 'index.json', entries)
    write(out / 'deferred.json', deferred)
    write(out / 'coverage.json', dict(input_roles=dict(Counter((e['role'] for e in original_index))), admitted=dict(coverage), deferred=dict(Counter((e['reason'] for e in deferred)))))
    m = dict(format='tonal-release-v1', representation=REPRESENTATION, source_release_id=upstream['release_id'], software=software(), policy=dict(cycle=['fact', 'replay'], modes=sorted(__import__('solfege.generation.conditions', fromlist=['FACT_MODES']).FACT_MODES), group_cap=32, supplemental_cap=8), files=list(FILES))
    m['release_id'] = out.name
    write(out / 'manifest.json', m)
    verify_tonal(out, pending=True)
    write(out / 'complete.json', dict(status='complete', release_id=m['release_id'], training_started=False))
    return m
