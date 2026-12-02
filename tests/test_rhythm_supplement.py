"""Review admission, source isolation and scheduled R5 sampling contracts."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from solfege.generation.conditions import encode_example, training_request
from solfege.notation.parser import analyze_abc
from solfege.rules.score import STANDARD
from solfege.training.core.schema import SegmentRef
from solfege.training.io import canonical, read, write
from solfege.training.joint_data.policy import CYCLE, build_policy
from solfege.training.joint_data.release import FORMAT, _index_entry, _read_bound
from solfege.training.joint_data.stream import JointStream, SamplingExhausted
from solfege.training.rhythm_candidates import arrange, qualifies
from solfege.training.rhythm_supplement import publish_reviewed

ABC = 'M:4/4\nL:1/16\nK:C\n' + 'C2 D2 E4 D4 C4 |\n'*7 + 'C16 |]\n'
FIELDS = ['id','sha256','P','R','accepted','rhythm_rating','phrase_rating','reviewer','comments']


def review_file(path, entries, **updates):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for entry in entries:
            row = dict(id=entry['id'], sha256=entry['sha256'], P=entry['P'], R=5,
                       accepted='true', rhythm_rating='4', phrase_rating='4', reviewer='fixture reviewer')
            row.update(updates)
            writer.writerow(row)


def fixture(root):
    source, batch = root/'source', root/'candidates'
    source.mkdir(); batch.mkdir()
    rows, index = [], []
    for i, pool in enumerate(('replay','fact','supplemental')):
        sid, gid = f'source-{i}', f'group-{i}'
        request = training_request(ABC, task='declared', sample_id=sid)
        ex = encode_example(ABC, request=request,
            provenance=dict(sample_id=sid, group_id=gid, split='train', source_ref={}))
        ex['segment_id'] = sid
        ex['is_original_end'] = False
        ex['loss_mask'][-1] = 0
        rows.append(dict(segment_id=sid, sample_id=sid, group_id=gid, split='train',
                         pool=pool, role='train', prior_exposure='known_train_seen', example=ex))
    raw = b''
    for row in rows:
        data = (canonical(row)+'\n').encode()
        ref = SegmentRef(row['segment_id'],row['sample_id'],row['group_id'],'train','examples.jsonl',len(raw),len(data))
        index.append(_index_entry(ref,row))
        raw += data
    (source/'examples.jsonl').write_bytes(raw)
    release = hashlib.sha256(raw).hexdigest()[:20]
    write(source/'index.json',index)
    write(source/'manifest.json',dict(format=FORMAT, standard=STANDARD, release_id=release))
    text, label, provenance = next(arrange(ABC))
    provenance.update(parent_segment_id='source-0', parent_sample_id='source-0', parent_group_id='group-0',
                      source_split='train', source_release=release, parent_sha256=hashlib.sha256(ABC.encode()).hexdigest())
    entry = dict(id='fixture-R5',P=label['pitch'],R=5,group_id='group-0',abc='fixture.abc',
                 sha256=hashlib.sha256(text.encode()).hexdigest(),provenance=provenance,is_original_end=False)
    (batch/'fixture.abc').write_text(text)
    (batch/'candidates.jsonl').write_text(canonical(entry)+'\n')
    write(batch/'manifest.json',dict(standard=STANDARD,source_release=release))
    reviews = batch/'review.csv'
    review_file(reviews,[entry])
    return source,batch,reviews,entry


class SupplementTests(unittest.TestCase):
    def test_arrangements_have_two_or_three_distinct_S5_beats(self):
        for variant in range(4):
            text, label, provenance = next(arrange(ABC,variant=variant))
            self.assertEqual((label['rhythm'],label['rhythm_peak']), (5,5))
            self.assertEqual(len(provenance['rhythm_edits']), 2+variant//2)
            self.assertEqual(analyze_abc(text)['bar_durations_quarters'], ['4']*8)
            self.assertFalse(provenance['cadence_rewritten'])
            self.assertIsNotNone(qualifies(text,5,pure_peak=True))

    def test_pitch_peak_limit_and_regraded_music_are_enforced(self):
        thirds = ABC.replace('E4', 'F4')
        self.assertEqual(next(arrange(thirds))[1]['pitch_peak'], 2)
        self.assertEqual(list(arrange(thirds, max_pitch_peak=1)), [])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,batch,reviews,e=fixture(root)
            # A fresh review hash must not authorize music that is no longer R5.
            (batch/e['abc']).write_text(ABC)
            e['sha256']=hashlib.sha256(ABC.encode()).hexdigest()
            (batch/'candidates.jsonl').write_text(canonical(e)+'\n')
            review_file(reviews,[e])
            with self.assertRaisesRegex(ValueError,'no_longer_qualifies_as_R5'):
                publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)

    def test_parent_hash_and_end_policy_are_checked(self):
        for field,value,reason in [('parent_sha256','bad','parent_hash_mismatch'),
                                   ('is_original_end',True,'end_policy_mismatch'),
                                   ('source_written_bar_segments',[2,9],'derivation_mismatch')]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); source,batch,reviews,e=fixture(root)
                if field=='is_original_end':e[field]=value
                else:e['provenance'][field]=value
                (batch/'candidates.jsonl').write_text(canonical(e)+'\n')
                with self.assertRaisesRegex(ValueError,reason):
                    publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)

    def test_import_preserves_source_bytes_and_end_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,batch,reviews,_=fixture(root)
            report=publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)
            self.assertEqual(report['imported'],1)
            self.assertEqual(report['new_group_draw_capacity_upper_bound'],8)
            self.assertTrue((root/'out/examples.jsonl').read_bytes().startswith((source/'examples.jsonl').read_bytes()))
            index=read(root/'out/index.json'); e=index[-1]
            _, ex=_read_bound(root/'out',SegmentRef(**e['ref']),e)
            self.assertTrue(ex['teacher_accepted'] and ex['training_admitted'])
            self.assertFalse(ex['is_original_end'])
            self.assertEqual(ex['loss_mask'][-1],0)
            self.assertEqual(ex['conditions']['R'],5)
            self.assertEqual(e['pool'],'rhythm5')

    def test_review_required_hash_bound_and_scored(self):
        for updates, reason in [({'accepted':''},'no_explicitly_accepted'),
                                ({'accepted':'yes'},'accepted_must'),
                                ({'sha256':'old'},'stale_review_hash'),
                                ({'reviewer':''},'requires_reviewer'),
                                ({'phrase_rating':'3'},'ratings_at_least')]:
            with self.subTest(updates=updates), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); source,batch,reviews,e=fixture(root)
                review_file(reviews,[e],**updates)
                with self.assertRaisesRegex(ValueError,reason):
                    publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)
                self.assertFalse((root/'out').exists())

    def test_edited_music_and_heldout_group_rejected(self):
        for change, reason in [('abc','candidate_hash_mismatch'),('split','not_exclusively_train')]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); source,batch,reviews,e=fixture(root)
                if change=='abc':
                    with (batch/e['abc']).open('a') as f:f.write('% edited\n')
                else:
                    index=read(source/'index.json')
                    index[0]['ref']['split']='test'
                    write(source/'index.json',index)
                with self.assertRaisesRegex(ValueError,reason):
                    publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)

    def test_music_duplicate_with_changed_title_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,batch,reviews,e=fixture(root)
            text=(batch/e['abc']).read_text().replace('T:R5 candidate','T:another title')
            other=dict(e,id='another',abc='another.abc',sha256=hashlib.sha256(text.encode()).hexdigest())
            (batch/'another.abc').write_text(text)
            (batch/'candidates.jsonl').write_text(canonical(e)+'\n'+canonical(other)+'\n')
            review_file(reviews,[e,other])
            with self.assertRaisesRegex(ValueError,'duplicate_candidate_music'):
                publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)

    def test_sampler_cycle_resume_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,batch,reviews,_=fixture(root)
            self.assertEqual(build_policy(read(source/'index.json'))['cycle'],list(CYCLE))
            publish_reviewed(source,root/'out',candidates=batch,reviews=reviews)
            stream=JointStream(root/'out',42)
            pools=[]
            for _ in range(20):
                stream.next_train(); pools.append(stream.last_draw['pool'])
            self.assertEqual(Counter(pools),dict(replay=13,fact=4,supplemental=2,rhythm5=1))
            resumed=JointStream(root/'out',42)
            resumed.load_state_dict(json.loads(json.dumps(stream.state_dict())))
            for _ in range(20):
                self.assertEqual(stream.next_train()[0],resumed.next_train()[0])
            self.assertEqual(stream.state_dict(),resumed.state_dict())
            # Directly reach the scheduled R5 bucket after its group cap is consumed.
            stream.draws=59
            stream.supplemental_counts['group-0']=8
            before=stream.state_dict()
            with self.assertRaises(SamplingExhausted):stream.next_train()
            self.assertEqual(stream.state_dict(),before)


if __name__=='__main__':unittest.main()
