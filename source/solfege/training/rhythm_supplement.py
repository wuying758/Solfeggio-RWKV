"""Publish hash-bound human-reviewed R5 arrangements into a new joint release."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from solfege.generation.conditions import validate_example
from solfege.rules.score import STANDARD
from solfege.training.core.schema import SegmentRef
from solfege.training.io import canonical, need, read, safe_relative, write
from solfege.training.joint_data.policy import build_policy
from solfege.training.joint_data.release import FORMAT, _index_entry, verify_release
from solfege.training.rhythm_candidates import arrange, candidate_example, music_signature, qualifies


def publish_reviewed(source, out, *, candidates, reviews):
    source, out = Path(source).resolve(), Path(out).resolve()
    candidates, reviews = Path(candidates).resolve(), Path(reviews).resolve()
    need(not out.exists(), 'output_already_exists')
    need(not source.is_relative_to(out) and not out.is_relative_to(source), 'output_overlaps_source')
    upstream = verify_release(source)
    need(upstream.get('standard') == STANDARD, 'relabel_source_first')
    batch = read(candidates / 'manifest.json')
    need(batch['standard'] == STANDARD, 'candidate_standard_mismatch')
    need(batch['source_release'] == upstream['release_id'], 'candidate_source_release_mismatch')
    entries = [json.loads(line) for line in (candidates/'candidates.jsonl').read_text().splitlines()]
    by_id = {e['id']: e for e in entries}
    need(len(entries) == len(by_id), 'duplicate_candidate_id')
    review_bytes = reviews.read_bytes()
    review_rows = list(csv.DictReader(io.StringIO(review_bytes.decode('utf-8-sig'))))
    need(len({r['id'] for r in review_rows}) == len(review_rows), 'duplicate_review_id')
    selected = []
    for r in review_rows:
        need(r['id'] in by_id, 'unknown_review_id')
        e = by_id[r['id']]
        need(r['sha256'] == e['sha256'], 'stale_review_hash')
        decision = r['accepted'].strip().lower()
        need(decision in ('', 'true', 'false'), 'accepted_must_be_true_false_or_blank')
        if decision != 'true':
            continue
        need(bool(r['reviewer'].strip()), 'accepted_review_requires_reviewer')
        need(r['rhythm_rating'] in ('4','5') and r['phrase_rating'] in ('4','5'),
             'accepted_review_requires_rhythm_and_phrase_ratings_at_least_4_of_5')
        need((r['P'], r['R']) == (str(e['P']), str(e['R'])), 'review_grade_mismatch')
        selected.append((e, r))
    need(bool(selected), 'no_explicitly_accepted_candidates')
    index = read(source/'index.json')
    source_ids = {e['ref']['segment_id']: e for e in index}
    need(len(source_ids) == len(index), 'duplicate_source_segment')
    splits = {}
    for e in index:
        splits.setdefault(e['ref']['group_id'], set()).add(e['ref']['split'])
    additions, used_music, used_ids = [], set(), set(source_ids)
    # Existing R5 music cannot be admitted a second time under another title/id.
    with (source/'examples.jsonl').open('rb') as f:
        for e in index:
            if e['R'] != 5:
                continue
            ref = e['ref']
            f.seek(ref['byte_offset'])
            old = json.loads(f.read(ref['byte_length']))
            used_music.add(canonical(music_signature(old['example']['source_abc'])))
        for e, review in selected:
            text = safe_relative(candidates, e['abc']).read_text(encoding='utf-8')
            need(hashlib.sha256(text.encode()).hexdigest() == e['sha256'], 'candidate_hash_mismatch')
            label = qualifies(text, 5, pure_peak=True)
            need(label is not None, 'candidate_no_longer_qualifies_as_R5')
            need(label['pitch_peak'] <= batch.get('max_pitch_peak', 3), 'candidate_pitch_peak_exceeds_batch_limit')
            need(label['pitch'] == e['P'] and e['R'] == 5, 'candidate_grade_mismatch')
            gid, provenance = e['group_id'], e['provenance']
            need(splits.get(gid) == {'train'}, 'candidate_group_not_exclusively_train')
            parent = source_ids.get(provenance['parent_segment_id'])
            need(parent is not None and parent['ref']['group_id'] == gid
                 and provenance['parent_group_id'] == gid and provenance['source_split'] == 'train'
                 and parent['ref']['sample_id'] == provenance['parent_sample_id']
                 and provenance['source_release'] == upstream['release_id'], 'candidate_parent_mismatch')
            ref = parent['ref']
            f.seek(ref['byte_offset'])
            old = json.loads(f.read(ref['byte_length']))['example']
            need(hashlib.sha256(old['source_abc'].encode()).hexdigest() == provenance['parent_sha256'],
                 'candidate_parent_hash_mismatch')
            expected_end = bool(old['is_original_end'] and provenance['reaches_source_end']
                                and not provenance['cadence_rewritten'])
            need(type(e['is_original_end']) is bool and e['is_original_end'] == expected_end,
                 'candidate_end_policy_mismatch')
            sig = canonical(music_signature(text))
            need(sig not in used_music, 'duplicate_candidate_music')
            reproduced = False
            for rebuilt, _, changes in arrange(old['source_abc'], variant=provenance['rhythm_variant'],
                                                max_pitch_peak=batch.get('max_pitch_peak', 3)):
                if canonical(music_signature(rebuilt)) == sig and all(provenance.get(k) == v for k,v in changes.items()):
                    reproduced = True
                    break
            need(reproduced, 'candidate_derivation_mismatch')
            used_music.add(sig)
            ex = candidate_example(e, text)
            ex.update(teacher_accepted=True, training_admitted=True, review=dict(review))
            validate_example(ex)
            sid = ex['segment_id']
            need(sid not in used_ids, 'duplicate_candidate_segment')
            used_ids.add(sid)
            additions.append(dict(segment_id=sid, sample_id=ex['provenance']['sample_id'],
                group_id=gid, split='train', role='train', pool='rhythm5',
                prior_exposure='known_train_seen', example=ex))
    # Validate all decisions before creating the destination. Copy old rows exactly.
    out.mkdir(parents=True)
    digest, source_digest = hashlib.sha256(), hashlib.sha256()
    roles = Counter()
    with (source/'examples.jsonl').open('rb') as src, (out/'examples.jsonl').open('wb') as dst:
        for e in index:
            ref = e['ref']
            need(ref['relative_path'] == 'examples.jsonl' and src.tell() == ref['byte_offset'], 'source_index_offset_mismatch')
            raw = src.read(ref['byte_length'])
            row = json.loads(raw)
            need(all(row[k] == ref[k] for k in ('segment_id','sample_id','group_id','split')), 'source_identity_mismatch')
            need(row['example']['source_label']['standard'] == STANDARD, 'source_row_standard_mismatch')
            need(_index_entry(SegmentRef(**ref), row) == e, 'source_index_metadata_mismatch')
            dst.write(raw)
            digest.update(raw)
            source_digest.update(raw)
            roles[row['role']] += 1
        need(not src.read(1), 'unindexed_source_bytes')
        need(source_digest.hexdigest()[:20] == upstream['release_id'], 'source_release_hash_mismatch')
        for row in additions:
            data = (canonical(row)+'\n').encode()
            ref = SegmentRef(row['segment_id'], row['sample_id'], row['group_id'], 'train',
                             'examples.jsonl', dst.tell(), len(data))
            index.append(_index_entry(ref, row))
            dst.write(data)
            digest.update(data)
            roles['train'] += 1
    write(out/'index.json', index)
    policy = build_policy(index)
    groups = {r['group_id'] for r in additions}
    report = dict(standard=STANDARD, imported=len(additions), imported_groups=len(groups),
        by_pitch=dict(Counter(r['example']['conditions']['P'] for r in additions)),
        source_rows=len(index)-len(additions), total_rows=len(index),
        review_sha256=hashlib.sha256(review_bytes).hexdigest(),
        candidate_ids=[e['id'] for e, _ in selected],
        rhythm5_draw_fraction=policy['cycle'].count('rhythm5')/len(policy['cycle']),
        new_group_draw_capacity_upper_bound=len(groups)*policy['supplemental_group_cap'],
        capacity_note='Per stream lifetime, shared non-replay group cap; existing supplemental draws may reduce capacity. No automatic reset or fallback.',
        training_started=False)
    manifest = dict(upstream, format=FORMAT, release_id=digest.hexdigest()[:20], counts=dict(roles),
        source_release=upstream['release_id'], source=str(source), sampling_policy=policy,
        reviewed_supplement=report)
    write(out/'report.json', report)
    (out/'review-snapshot.csv').write_bytes(review_bytes)
    write(out/'manifest.json', manifest)  # Published only after the copy and integrity checks complete.
    return report
